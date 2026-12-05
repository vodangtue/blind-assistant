"""Web server + Online Gemini API Proxy for the Camera-Only Dual-Loop PWA.

- Serves static PWA files from `web/` with strict MIME types.
- Exposes `POST /api/chat` so the phone client calls Gemini API online (Vision,
  Radar tool calling, Google Search grounding) using `GEMINI_API_KEY` from `.env`,
  with zero UI/settings needed on the visually impaired user's phone.
"""

from __future__ import annotations

import argparse
import functools
import http.server
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import config


def _sanitize_for_tts(text: str) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"[*_`#~]+", "", text)
    cleaned = re.sub(r"(?m)^\s*[-•+]\s+", "", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _gemini_post(api_key: str, model: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{urllib.parse.quote(model, safe='')}:generateContent"
        f"?key={urllib.parse.quote(api_key, safe='')}"
    )
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=25) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _gemini_post_with_fallback(api_key: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    model = config.GEMINI_MODEL
    try:
        return _gemini_post(api_key, model, payload)
    except urllib.error.HTTPError as exc:
        if exc.code == 404 and model != config.GEMINI_FALLBACK_MODEL:
            return _gemini_post(api_key, config.GEMINI_FALLBACK_MODEL, payload)
        raise


def handle_chat_request(
    message: str,
    image_base64: str,
    history: List[Dict[str, str]],
) -> Tuple[str, Optional[str]]:
    """Run Gemini online with Function Calling (Vision, Radar, Google Search)."""
    api_key = os.getenv("GEMINI_API_KEY", config.GEMINI_API_KEY).strip()
    if not api_key or api_key == "your_key_here":
        # Offline/unconfigured fallback for basic Radar voice commands
        lower = message.lower()
        if re.search(r"(tắt|dừng|hủy|ngừng)\s*(radar|tìm)", lower):
            return "Đã tắt chế độ tìm đồ vật Radar.", ""
        m = re.search(r"(?:tìm|kiếm|ở đâu|đâu rồi)\s*(?:giúp tôi|cho tôi|cái|chiếc|một)?\s*(.+)", lower)
        if m:
            target = config.resolve_target_class(re.sub(r"[?!.]", "", m.group(1)).strip())
            if target:
                return f"Đã bật Radar tìm {config.coco_to_vn(target)}. Hãy xoay điện thoại chậm xung quanh.", target
        return (
            "Máy chủ chưa cấu hình khóa Gemini API trong file .env. "
            "Chế độ cảnh báo vật cản và tìm đồ vật cục bộ vẫn đang hoạt động bình thường."
        ), None

    contents: List[Dict[str, Any]] = []
    for turn in history[-(config.AGENT_MEMORY_MAX_TURNS * 2):]:
        role = turn.get("role", "user")
        text = turn.get("text", "")
        if role in {"user", "model"} and text:
            contents.append({"role": role, "parts": [{"text": text}]})
    contents.append({"role": "user", "parts": [{"text": message}]})

    tools = [
        {
            "functionDeclarations": [
                {
                    "name": "analyze_camera_view",
                    "description": "Quan sát khung hình mới nhất từ camera để mô tả phòng, đọc chữ, xem hạn sử dụng hoặc kiểm tra vật trước mặt.",
                    "parameters": {
                        "type": "OBJECT",
                        "properties": {
                            "question": {"type": "STRING", "description": "Câu hỏi cụ thể về hình ảnh."}
                        },
                        "required": ["question"],
                    },
                },
                {
                    "name": "set_edge_target",
                    "description": "Bật chế độ Radar tìm đồ vật cụ thể (ví dụ: ly nước, điện thoại, ghế, chai nước) hoặc truyền chuỗi rỗng để tắt.",
                    "parameters": {
                        "type": "OBJECT",
                        "properties": {
                            "object_name": {"type": "STRING", "description": "Tên đồ vật cần tìm hoặc rỗng để tắt."}
                        },
                        "required": ["object_name"],
                    },
                },
                {
                    "name": "google_search",
                    "description": "Tra cứu thông tin trực tuyến qua Google Search (thời tiết, tin tức, thông tin thuốc).",
                    "parameters": {
                        "type": "OBJECT",
                        "properties": {
                            "query": {"type": "STRING", "description": "Câu truy vấn tìm kiếm."}
                        },
                        "required": ["query"],
                    },
                },
            ]
        }
    ]

    data = _gemini_post_with_fallback(
        api_key,
        {
            "systemInstruction": {"parts": [{"text": config.AGENT_SYSTEM_PROMPT}]},
            "contents": contents,
            "tools": tools,
            "generationConfig": {"temperature": 0.5},
        },
    )

    parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
    fn_part = next((p for p in parts if "functionCall" in p), None)
    if not fn_part:
        reply = " ".join(p.get("text", "") for p in parts)
        return _sanitize_for_tts(reply or "Tôi đã nghe rõ, bạn có thể nói thêm để tôi hỗ trợ nhé."), None

    fn_call = fn_part["functionCall"]
    name = fn_call.get("name", "")
    args = fn_call.get("args", {}) or {}
    radar_target_update: Optional[str] = None
    tool_output = ""

    if name == "analyze_camera_view":
        if not image_base64:
            tool_output = "Camera hiện chưa có hình ảnh để quan sát."
        else:
            q = args.get("question") or message
            vis_data = _gemini_post_with_fallback(
                api_key,
                {
                    "contents": [
                        {
                            "role": "user",
                            "parts": [
                                {"inlineData": {"mimeType": "image/jpeg", "data": image_base64}},
                                {
                                    "text": (
                                        "Bạn đang mô tả hình ảnh camera cho người khiếm thị trong nhà. "
                                        "Trả lời ngắn gọn tối đa 2 đến 3 câu bằng tiếng Việt tự nhiên, "
                                        f"không Markdown hay ký hiệu đặc biệt. Câu hỏi: {q}"
                                    )
                                },
                            ],
                        }
                    ],
                    "generationConfig": {"temperature": 0.3},
                },
            )
            vparts = vis_data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
            tool_output = _sanitize_for_tts(" ".join(p.get("text", "") for p in vparts))
    elif name == "set_edge_target":
        raw = str(args.get("object_name") or "").strip()
        if not raw or raw.lower() in {"none", "null", "stop", "dừng", "tắt", "hủy"}:
            radar_target_update = ""
            tool_output = "Đã tắt chế độ Radar tìm đồ vật."
        else:
            radar_target_update = config.resolve_target_class(raw)
            vn = config.coco_to_vn(radar_target_update)
            tool_output = f"Đã bật Radar tìm {vn}. Hãy xoay điện thoại chậm xung quanh để nghe tín hiệu dẫn đường."
    elif name == "google_search":
        q = args.get("query") or message
        s_data = _gemini_post_with_fallback(
            api_key,
            {
                "contents": [
                    {
                        "role": "user",
                        "parts": [
                            {
                                "text": (
                                    "Trả lời ngắn gọn tối đa 2 đến 3 câu bằng tiếng Việt tự nhiên để đọc thành tiếng, "
                                    f"không dùng Markdown hay ký hiệu đặc biệt: {q}"
                                )
                            }
                        ],
                    }
                ],
                "tools": [{"google_search": {}}],
                "generationConfig": {"temperature": 0.3},
            },
        )
        sparts = s_data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        tool_output = _sanitize_for_tts(" ".join(p.get("text", "") for p in sparts))
    else:
        tool_output = "Không hỗ trợ công cụ này."

    # Let Gemini craft the final concise spoken response
    follow = _gemini_post_with_fallback(
        api_key,
        {
            "systemInstruction": {"parts": [{"text": config.AGENT_SYSTEM_PROMPT}]},
            "contents": [
                *contents,
                {"role": "model", "parts": [fn_part]},
                {
                    "role": "user",
                    "parts": [
                        {
                            "functionResponse": {
                                "name": name,
                                "response": {"result": tool_output},
                            }
                        }
                    ],
                },
            ],
            "generationConfig": {"temperature": 0.4},
        },
    )
    fparts = follow.get("candidates", [{}])[0].get("content", {}).get("parts", [])
    final_reply = _sanitize_for_tts(" ".join(p.get("text", "") for p in fparts) or tool_output)
    return final_reply, radar_target_update


class DualLoopWebHandler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".js": "application/javascript; charset=utf-8",
        ".mjs": "application/javascript; charset=utf-8",
        ".css": "text/css; charset=utf-8",
        ".html": "text/html; charset=utf-8",
        ".json": "application/json; charset=utf-8",
        ".webmanifest": "application/manifest+json; charset=utf-8",
        ".wasm": "application/wasm",
        ".onnx": "application/octet-stream",
        ".svg": "image/svg+xml",
    }

    def send_head(self):
        if "If-Modified-Since" in self.headers:
            del self.headers["If-Modified-Since"]
        return super().send_head()

    def end_headers(self):
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        super().end_headers()

    def do_POST(self):
        if self.path.rstrip("/") != "/api/chat":
            self.send_error(404, "Not Found")
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            payload = json.loads(raw.decode("utf-8"))
            message = str(payload.get("message") or "").strip()
            image_b64 = str(payload.get("image_base64") or "")
            history = payload.get("history") or []

            reply, radar_target = handle_chat_request(message, image_b64, history)
            resp_obj: Dict[str, Any] = {"reply": reply}
            if radar_target is not None:
                resp_obj["radar_target"] = radar_target

            body = json.dumps(resp_obj, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except Exception as exc:
            err_body = json.dumps(
                {"reply": "Xin lỗi, kết nối trợ lý trực tuyến gặp trục trặc.", "error": str(exc)},
                ensure_ascii=False,
            ).encode("utf-8")
            self.send_response(500)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(err_body)))
            self.end_headers()
            self.wfile.write(err_body)


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the Camera-Only Dual-Loop PWA + Gemini API proxy.")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--host", default="0.0.0.0")
    args = parser.parse_args()

    web_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
    handler = functools.partial(DualLoopWebHandler, directory=web_dir)

    server = http.server.ThreadingHTTPServer((args.host, args.port), handler)
    print(f"Serving camera-only PWA + /api/chat at http://localhost:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
