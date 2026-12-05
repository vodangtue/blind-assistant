"""Loop 2: Conversational AI Agent powered by Gemini API.

Capabilities:
- Native Vietnamese companionship & Q&A with sliding-window memory (8-10 turns).
- Tool 1: `analyze_camera_view(question)` -> grabs 1 frame from Loop 1 buffer -> Vision API.
- Tool 2: `set_edge_target(object_name)` -> activates/clears Radar Mode in Loop 1.
- Tool 3: `google_search(query)` -> built-in Gemini Google Search Grounding for live info.
- Graceful degradation when GEMINI_API_KEY is missing or network is offline.
"""

from __future__ import annotations

import logging
import re
import threading
from collections import deque
from typing import Callable, Deque, List, Optional

import config

logger = logging.getLogger(__name__)

try:
    from google import genai
    from google.genai import types

    _GENAI_AVAILABLE = True
except Exception:
    _GENAI_AVAILABLE = False


def sanitize_for_tts(text: str) -> str:
    """Remove Markdown formatting and special symbols so text sounds natural in TTS."""
    if not text:
        return ""
    cleaned = text
    # Remove markdown bold/italic/code/headings
    cleaned = re.sub(r"[*_`#~]+", "", cleaned)
    # Remove bullet points at line starts
    cleaned = re.sub(r"(?m)^\s*[-•+]\s+", "", cleaned)
    # Collapse newlines and extra spaces
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


class ConversationalAgent:
    """On-demand online Gemini Agent with Vision, Radar control, and Search Grounding."""

    def __init__(
        self,
        get_frame_jpeg: Callable[[], Optional[bytes]],
        set_radar_target: Callable[[str], str],
        api_key: str = config.GEMINI_API_KEY,
        model: str = config.GEMINI_MODEL,
        max_turns: int = config.AGENT_MEMORY_MAX_TURNS,
    ) -> None:
        self._get_frame_jpeg = get_frame_jpeg
        self._set_radar_target = set_radar_target
        self._api_key = (api_key or "").strip()
        self._model = model
        self._max_turns = max(1, max_turns)

        self._lock = threading.Lock()
        # Each turn holds (role, text) tuples; 2 entries per turn (user + model)
        self._history: Deque[tuple[str, str]] = deque(maxlen=self._max_turns * 2)
        self._client = None

        self._init_client()

    def _init_client(self) -> None:
        if not _GENAI_AVAILABLE:
            logger.warning("google-genai is not installed. Loop 2 Agent running in offline mode.")
            return
        if not self._api_key or self._api_key == "your_key_here":
            logger.warning(
                "GEMINI_API_KEY is not configured. Loop 2 Agent disabled; Loop 1 remains active."
            )
            return
        try:
            self._client = genai.Client(api_key=self._api_key)
            logger.info("Gemini ConversationalAgent initialized with model=%s.", self._model)
        except Exception as exc:
            logger.error("Failed to initialize Gemini client: %s", exc)
            self._client = None

    @property
    def is_available(self) -> bool:
        return self._client is not None

    def clear_memory(self) -> None:
        with self._lock:
            self._history.clear()

    # ------------------------------------------------------------------
    # Tool Implementations (invoked via Gemini Function Calling)
    # ------------------------------------------------------------------
    def _tool_analyze_camera_view(self, question: str) -> str:
        """Grab 1 latest frame from Loop 1 buffer and inspect it with Gemini Vision."""
        if not self._client:
            return "Không thể phân tích hình ảnh khi đang ngoại tuyến."

        jpeg_bytes = self._get_frame_jpeg()
        if not jpeg_bytes:
            return "Hiện tại camera chưa có hình ảnh để quan sát."

        vision_prompt = (
            "Bạn đang mô tả hình ảnh từ camera đeo trên người khiếm thị trong nhà. "
            "Hãy trả lời ngắn gọn tối đa 2 đến 3 câu bằng tiếng Việt tự nhiên, không dùng Markdown hay ký hiệu đặc biệt. "
            f"Câu hỏi của người dùng: {question}"
        )

        try:
            response = self._generate_with_fallback(
                contents=[
                    types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg"),
                    vision_prompt,
                ],
                gen_config=types.GenerateContentConfig(temperature=0.3),
            )
            return sanitize_for_tts(response.text or "Tôi chưa nhìn rõ vật thể trong khung hình.")
        except Exception as exc:
            logger.warning("analyze_camera_view failed: %s", exc)
            return "Xin lỗi, tôi gặp trục trặc khi phân tích hình ảnh từ camera."

    def _tool_set_edge_target(self, object_name: str) -> str:
        """Map Vietnamese object name to COCO/custom class and toggle Loop 1 Radar Mode."""
        raw = (object_name or "").strip()
        if not raw or raw.lower() in {"none", "null", "stop", "dừng", "tắt", "hủy"}:
            self._set_radar_target("")
            return "Đã tắt chế độ tìm đồ vật Radar và quay lại cảnh báo vật cản bình thường."

        canonical = self._set_radar_target(raw)
        vn_name = config.coco_to_vn(canonical)
        return (
            f"Đã bật chế độ Radar tìm kiếm {vn_name} (nhãn {canonical}). "
            "Hãy xoay camera chậm xung quanh, tôi sẽ phát âm thanh dẫn đường khi thấy."
        )

    def _tool_google_search(self, query: str) -> str:
        """Run Gemini built-in Google Search Grounding for live queries."""
        if not self._client:
            return "Không thể tìm kiếm thông tin khi đang ngoại tuyến."

        search_prompt = (
            "Trả lời câu hỏi sau bằng tiếng Việt ngắn gọn tối đa 2 đến 3 câu, "
            "tự nhiên để đọc thành tiếng, không dùng Markdown hay ký hiệu đặc biệt: "
            f"{query}"
        )
        try:
            response = self._generate_with_fallback(
                contents=search_prompt,
                gen_config=types.GenerateContentConfig(
                    tools=[types.Tool(google_search=types.GoogleSearch())],
                    temperature=0.3,
                ),
            )
            return sanitize_for_tts(response.text or "Tôi chưa tìm thấy thông tin phù hợp.")
        except Exception as exc:
            logger.warning("google_search grounding failed: %s", exc)
            return "Xin lỗi, hiện tại tôi không thể tra cứu thông tin trực tuyến."

    # ------------------------------------------------------------------
    # Main Conversational Entry Point
    # ------------------------------------------------------------------
    def ask(self, user_text: str) -> str:
        """Process a user query in Vietnamese and return a concise TTS-ready reply."""
        prompt = (user_text or "").strip()
        if not prompt:
            return ""

        if not self.is_available:
            return (
                "Hiện tại trợ lý trực tuyến chưa sẵn sàng do thiếu khóa API hoặc mất mạng, "
                "nhưng hệ thống phát hiện vật cản ngoại tuyến vẫn đang bảo vệ bạn."
            )

        # Build tool functions for Gemini automatic/manual function calling
        def analyze_camera_view(question: str) -> str:
            """Chụp 1 khung hình mới nhất từ camera và mô tả hoặc trả lời câu hỏi về khung cảnh trước mặt (đọc hạn sử dụng, kiểm tra bếp, mô tả phòng)."""
            return self._tool_analyze_camera_view(question)

        def set_edge_target(object_name: str) -> str:
            """Bật chế độ Radar tìm đồ vật cụ thể bằng tiếng Việt hoặc tiếng Anh (ví dụ: ly nước, điện thoại, ghế, chai nước). Truyền chuỗi rỗng để tắt Radar."""
            return self._tool_set_edge_target(object_name)

        def google_search(query: str) -> str:
            """Tra cứu thông tin trực tuyến qua Google Search cho thời tiết, tin tức, hoặc thông tin thuốc men."""
            return self._tool_google_search(query)

        with self._lock:
            contents = self._build_contents_locked(prompt)

        gen_config = types.GenerateContentConfig(
            system_instruction=config.AGENT_SYSTEM_PROMPT,
            tools=[analyze_camera_view, set_edge_target, google_search],
            temperature=0.5,
        )

        try:
            response = self._generate_with_fallback(contents=contents, gen_config=gen_config)
            reply = sanitize_for_tts(response.text or "")
            if not reply:
                reply = "Tôi đã nghe rõ nhưng chưa có câu trả lời phù hợp, bạn có thể hỏi lại giúp tôi nhé."

            with self._lock:
                self._history.append(("user", prompt))
                self._history.append(("model", reply))
            return reply
        except Exception as exc:
            logger.error("Gemini Agent request failed: %s", exc)
            return (
                "Xin lỗi, kết nối mạng đang gặp sự cố nên tôi chưa trả lời được. "
                "Hệ thống tránh vật cản ngoại tuyến vẫn hoạt động bình thường."
            )

    def _build_contents_locked(self, current_user_text: str) -> List["types.Content"]:
        contents: List[types.Content] = []
        for role, text in self._history:
            contents.append(
                types.Content(role=role, parts=[types.Part.from_text(text=text)])
            )
        contents.append(
            types.Content(role="user", parts=[types.Part.from_text(text=current_user_text)])
        )
        return contents

    def _generate_with_fallback(self, contents, gen_config):
        try:
            return self._client.models.generate_content(
                model=self._model,
                contents=contents,
                config=gen_config,
            )
        except Exception as exc:
            # Automatically fall back to gemini-2.0-flash if primary model is unavailable
            if self._model != config.GEMINI_FALLBACK_MODEL and "404" in str(exc):
                logger.warning(
                    "Model %s unavailable; falling back to %s.",
                    self._model,
                    config.GEMINI_FALLBACK_MODEL,
                )
                self._model = config.GEMINI_FALLBACK_MODEL
                return self._client.models.generate_content(
                    model=self._model,
                    contents=contents,
                    config=gen_config,
                )
            raise
