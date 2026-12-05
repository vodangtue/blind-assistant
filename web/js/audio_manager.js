/**
 * Interruptible Vietnamese Audio Manager for Browser (Offline-capable).
 * - Uses native Web Speech API (speechSynthesis) with hard `interrupt()` via `cancel()`.
 * - Uses Web Audio API oscillators for Radar beeps & urgent Safety Interrupt tones.
 * - Uses navigator.vibrate() on mobile devices for haptic feedback.
 * - Uses Web SpeechRecognition (vi-VN) for voice commands.
 */

export class WebAudioManager {
  constructor(onSubtitle = () => {}) {
    this.onSubtitle = onSubtitle;
    this.muted = false;
    this.isSpeaking = false;
    this.currentSource = null; // "safety" | "radar" | "agent" | null
    this.lastSpoken = "";

    this._audioCtx = null;
    this._viVoice = null;
    this._lastRadarBeepTs = 0;
    this._generation = 0;

    this._initVoices();
  }

  unlock() {
    if (!this._audioCtx) {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (AudioCtx) {
        this._audioCtx = new AudioCtx();
      }
    }
    if (this._audioCtx && this._audioCtx.state === "suspended") {
      this._audioCtx.resume().catch(() => {});
    }
    this._pickVietnameseVoice();
  }

  _initVoices() {
    if (!("speechSynthesis" in window)) return;
    this._pickVietnameseVoice();
    window.speechSynthesis.onvoiceschanged = () => this._pickVietnameseVoice();
  }

  _pickVietnameseVoice() {
    if (!("speechSynthesis" in window)) return;
    const voices = window.speechSynthesis.getVoices() || [];
    this._viVoice =
      voices.find((v) => v.lang.toLowerCase().startsWith("vi") && v.localService) ||
      voices.find((v) => v.lang.toLowerCase().startsWith("vi")) ||
      null;
  }

  get isAgentSpeaking() {
    return this.isSpeaking && this.currentSource === "agent";
  }

  setMuted(muted) {
    this.muted = Boolean(muted);
    if (this.muted) {
      this.interrupt();
    }
  }

  /**
   * Hard-interrupt any active TTS utterance immediately.
   */
  interrupt() {
    this._generation += 1;
    if ("speechSynthesis" in window) {
      try {
        window.speechSynthesis.cancel();
      } catch (_) {}
    }
    this.isSpeaking = false;
    this.currentSource = null;
  }

  safetyInterruptSpeak(text) {
    if (!text) return;
    this.interrupt();
    this.playTone(1180, 95, 0.28);
    if (navigator.vibrate) {
      try {
        navigator.vibrate([120, 60, 160]);
      } catch (_) {}
    }
    this._speak(text, "safety", 1.18);
  }

  speakSafety(text, urgent = false) {
    if (!text) return;
    if (urgent) {
      this.safetyInterruptSpeak(text);
      return;
    }
    if (this.isSpeaking && this.currentSource === "safety") return;
    this._speak(text, "safety", 1.12);
  }

  speakRadar(text) {
    if (!text) return;
    if (this.isSpeaking && (this.currentSource === "safety" || this.currentSource === "agent")) {
      return;
    }
    this._speak(text, "radar", 1.08);
  }

  speakAgent(text) {
    if (!text) return;
    this._speak(text, "agent", 1.02);
  }

  _speak(text, source, rate = 1.05) {
    const cleanText = String(text).trim();
    if (!cleanText) return;

    this.lastSpoken = cleanText;
    const tagMap = {
      safety: "CẢNH BÁO",
      radar: "RADAR",
      agent: "TRỢ LÝ AI",
    };
    this.onSubtitle(tagMap[source] || "HỆ THỐNG", cleanText);

    if (this.muted || !("speechSynthesis" in window)) return;

    const myGen = ++this._generation;
    try {
      window.speechSynthesis.cancel();
      const utter = new SpeechSynthesisUtterance(cleanText);
      utter.lang = "vi-VN";
      utter.rate = rate;
      utter.pitch = 1.0;
      if (this._viVoice) {
        utter.voice = this._viVoice;
      }

      utter.onstart = () => {
        if (this._generation !== myGen) return;
        this.isSpeaking = true;
        this.currentSource = source;
      };
      utter.onend = () => {
        if (this._generation !== myGen) return;
        this.isSpeaking = false;
        this.currentSource = null;
      };
      utter.onerror = () => {
        if (this._generation !== myGen) return;
        this.isSpeaking = false;
        this.currentSource = null;
      };

      this.isSpeaking = true;
      this.currentSource = source;
      window.speechSynthesis.speak(utter);
    } catch (err) {
      console.warn("speechSynthesis error:", err);
      this.isSpeaking = false;
      this.currentSource = null;
    }
  }

  maybePlayRadarBeep(intervalMs, freqHz) {
    if (this.muted || !intervalMs || !freqHz) return;
    const now = performance.now();
    if (now - this._lastRadarBeepTs < intervalMs) return;
    this._lastRadarBeepTs = now;
    this.playTone(freqHz, 65, 0.22);
    if (navigator.vibrate && intervalMs < 350) {
      try {
        navigator.vibrate(35);
      } catch (_) {}
    }
  }

  playTone(freqHz = 880, durationMs = 70, gainLevel = 0.22) {
    if (this.muted) return;
    this.unlock();
    if (!this._audioCtx) return;

    try {
      const ctx = this._audioCtx;
      const now = ctx.currentTime;
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();

      osc.type = "sine";
      osc.frequency.setValueAtTime(freqHz, now);

      gain.gain.setValueAtTime(0.001, now);
      gain.gain.exponentialRampToValueAtTime(gainLevel, now + 0.008);
      gain.gain.exponentialRampToValueAtTime(0.001, now + durationMs / 1000);

      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(now);
      osc.stop(now + durationMs / 1000 + 0.01);
    } catch (_) {}
  }

  /**
   * Capture a single Vietnamese voice prompt using Web SpeechRecognition.
   */
  listenVietnamese() {
    return new Promise((resolve, reject) => {
      const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
      if (!SR) {
        reject(new Error("Trình duyệt chưa hỗ trợ nhận diện giọng nói. Bạn hãy nhập câu hỏi ở ô bên cạnh."));
        return;
      }

      const recognition = new SR();
      recognition.lang = "vi-VN";
      recognition.interimResults = false;
      recognition.maxAlternatives = 1;

      let settled = false;
      const timer = setTimeout(() => {
        if (!settled) {
          settled = true;
          try { recognition.stop(); } catch (_) {}
          reject(new Error("Hết thời gian lắng nghe."));
        }
      }, 9000);

      recognition.onresult = (event) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        const text = event.results?.[0]?.[0]?.transcript?.trim() || "";
        resolve(text);
      };

      recognition.onerror = (event) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        reject(new Error(`Lỗi micro: ${event.error}`));
      };

      recognition.onend = () => {
        if (!settled) {
          settled = true;
          clearTimeout(timer);
          resolve("");
        }
      };

      try {
        recognition.start();
      } catch (err) {
        clearTimeout(timer);
        reject(err);
      }
    });
  }
}
