/**
 * Loop 2: Online Conversational AI Agent client.
 * - Calls backend `/api/chat` (which holds GEMINI_API_KEY securely on the server).
 * - Maintains sliding-window conversation memory (last 10 turns).
 * - Handles offline Vietnamese Radar voice commands locally even if internet drops.
 */

import { AGENT_MEMORY_MAX_TURNS, cocoToVn } from "./config.js";

export class WebConversationalAgent {
  constructor({ getFrameBase64, setRadarTarget }) {
    this._getFrameBase64 = getFrameBase64;
    this._setRadarTarget = setRadarTarget;
    this._history = []; // Array<{ role: "user" | "model", text: string }>
  }

  async ask(userText) {
    const prompt = (userText || "").trim();
    if (!prompt) return "";

    // Instant offline handling for Radar commands when offline
    if (!navigator.onLine) {
      const localReply = this._tryOfflineCommand(prompt);
      if (localReply) return localReply;
      return "Hiện tại đang mất mạng, nhưng chế độ cảnh báo vật cản và tìm đồ vật ngoại tuyến vẫn đang hoạt động.";
    }

    try {
      const imageBase64 = this._getFrameBase64();
      const res = await fetch("./api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: prompt,
          image_base64: imageBase64,
          history: this._history,
        }),
      });

      if (!res.ok) {
        throw new Error(`HTTP ${res.status}`);
      }

      const data = await res.json();

      // Apply radar target update requested by Gemini tool call (if any)
      if (typeof data.radar_target === "string") {
        this._setRadarTarget(data.radar_target);
      }

      const reply = (data.reply || "").trim();
      if (reply) {
        this._pushHistory("user", prompt);
        this._pushHistory("model", reply);
        return reply;
      }
      return "Tôi đã nghe rõ nhưng chưa có câu trả lời phù hợp.";
    } catch (err) {
      console.warn("Online Agent error, trying offline fallback:", err);
      const localReply = this._tryOfflineCommand(prompt);
      if (localReply) return localReply;
      return "Xin lỗi, kết nối trợ lý trực tuyến đang gián đoạn. Hệ thống cảnh báo vật cản ngoại tuyến vẫn đang bảo vệ bạn.";
    }
  }

  _tryOfflineCommand(prompt) {
    const lower = prompt.toLowerCase();
    if (/(tắt|dừng|hủy|ngừng)\s*(radar|tìm)/.test(lower) || lower === "tắt radar") {
      this._setRadarTarget("");
      return "Đã tắt chế độ tìm đồ vật Radar.";
    }
    const findMatch = lower.match(/(?:tìm|kiếm|ở đâu|đâu rồi)\s*(?:giúp tôi|cho tôi|cái|chiếc|một)?\s*(.+)/);
    if (findMatch && findMatch[1]) {
      const targetQuery = findMatch[1].replace(/[?!.]/g, "").trim();
      const canonical = this._setRadarTarget(targetQuery);
      if (canonical) {
        const vn = cocoToVn(canonical);
        return `Đã bật chế độ Radar tìm ${vn}. Hãy xoay điện thoại chậm xung quanh để nghe tín hiệu dẫn đường.`;
      }
    }
    return null;
  }

  _pushHistory(role, text) {
    this._history.push({ role, text });
    const maxEntries = AGENT_MEMORY_MAX_TURNS * 2;
    if (this._history.length > maxEntries) {
      this._history = this._history.slice(this._history.length - maxEntries);
    }
  }
}
