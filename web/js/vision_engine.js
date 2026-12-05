/**
 * Client-side Offline Vision Engine (Loop 1): YOLO11n (ONNX Runtime Web).
 *
 * Runs real YOLO11n (320x320) locally in the browser with letterbox preprocessing,
 * class-aware NMS, and byte-level download progress (cached offline by Service Worker).
 */

import { DETECTION_MIN_SCORE, cocoToVn } from "./config.js";

const YOLO_MODEL_URL = "./models/yolo11n.onnx";
const YOLO_INPUT_SIZE = 320;
const YOLO_IOU_THRESHOLD = 0.45;

// Standard 80 COCO class names in exact YOLO11 order
const COCO_CLASSES = [
  "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
  "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
  "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
  "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
  "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
  "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich",
  "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
  "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
  "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book",
  "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
];

function computeIoU(a, b) {
  const x1 = Math.max(a[0], b[0]);
  const y1 = Math.max(a[1], b[1]);
  const x2 = Math.min(a[2], b[2]);
  const y2 = Math.min(a[3], b[3]);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  if (inter <= 0) return 0;
  const areaA = (a[2] - a[0]) * (a[3] - a[1]);
  const areaB = (b[2] - b[0]) * (b[3] - b[1]);
  return inter / Math.max(1e-6, areaA + areaB - inter);
}

export class OfflineVisionEngine {
  constructor() {
    this._session = null;
    this._inputName = "images";
    this._outputName = "output0";
    this.isLoading = false;
    this.backend = "wasm";
    this._canvas = document.createElement("canvas");
    this._canvas.width = YOLO_INPUT_SIZE;
    this._canvas.height = YOLO_INPUT_SIZE;
    this._ctx = this._canvas.getContext("2d", { willReadFrequently: true });
    this._chw = new Float32Array(3 * YOLO_INPUT_SIZE * YOLO_INPUT_SIZE);
  }

  async load(onProgress = () => {}) {
    if (this._session) return true;
    if (this.isLoading) return false;
    this.isLoading = true;

    try {
      if (typeof window.ort === "undefined") {
        throw new Error("ONNX Runtime Web chưa được tải.");
      }

      onProgress(5, "Đang tải YOLO11n...");
      const modelBytes = await this._fetchWithProgress(YOLO_MODEL_URL, onProgress);

      onProgress(92, "Khởi tạo YOLO11n...");
      const ort = window.ort;
      ort.env.wasm.numThreads = 1; // Safe on iOS Safari without COOP/COEP
      ort.env.wasm.simd = true;

      const providersToTry = [];
      if (typeof navigator !== "undefined" && "gpu" in navigator) {
        providersToTry.push(["webgpu", "wasm"]);
      }
      providersToTry.push(["wasm"]);

      let created = null;
      for (const ep of providersToTry) {
        try {
          created = await ort.InferenceSession.create(modelBytes, {
            executionProviders: ep,
            graphOptimizationLevel: "all",
          });
          this.backend = ep[0];
          break;
        } catch (err) {
          console.warn(`YOLO11n EP ${ep[0]} failed, trying next:`, err);
        }
      }

      if (!created) throw new Error("Không thể khởi tạo phiên YOLO11n.");

      this._session = created;
      this._inputName = created.inputNames[0] || "images";
      this._outputName = created.outputNames[0] || "output0";
      onProgress(100, `Xong YOLO11n (${this.backend.toUpperCase()})`);
      return true;
    } catch (err) {
      console.warn("OfflineVisionEngine (YOLO11n) load error:", err);
      onProgress(100, "Lỗi tải YOLO11n");
      return false;
    } finally {
      this.isLoading = false;
    }
  }

  async _fetchWithProgress(url, onProgress) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`HTTP ${res.status} loading ${url}`);

    const total = Number(res.headers.get("content-length") || 0);
    if (!res.body || !total) {
      const buf = await res.arrayBuffer();
      onProgress(88, "88%");
      return new Uint8Array(buf);
    }

    const reader = res.body.getReader();
    const chunks = [];
    let loaded = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      loaded += value.byteLength;
      const pct = Math.min(88, Math.round((loaded / total) * 88));
      onProgress(
        pct,
        `${pct}% (${(loaded / 1048576).toFixed(1)}/${(total / 1048576).toFixed(1)} MB)`
      );
    }

    const merged = new Uint8Array(loaded);
    let offset = 0;
    for (const c of chunks) {
      merged.set(c, offset);
      offset += c.byteLength;
    }
    return merged;
  }

  get isReady() {
    return Boolean(this._session);
  }

  async detect(videoEl, frameWidth, frameHeight) {
    if (!this._session || !videoEl || videoEl.readyState < 2) return [];

    // 1. Letterbox resize to 320x320 preserving aspect ratio
    const scale = Math.min(YOLO_INPUT_SIZE / frameWidth, YOLO_INPUT_SIZE / frameHeight);
    const newW = Math.round(frameWidth * scale);
    const newH = Math.round(frameHeight * scale);
    const padX = Math.floor((YOLO_INPUT_SIZE - newW) / 2);
    const padY = Math.floor((YOLO_INPUT_SIZE - newH) / 2);

    this._ctx.fillStyle = "#727272";
    this._ctx.fillRect(0, 0, YOLO_INPUT_SIZE, YOLO_INPUT_SIZE);
    this._ctx.drawImage(videoEl, padX, padY, newW, newH);

    const rgba = this._ctx.getImageData(0, 0, YOLO_INPUT_SIZE, YOLO_INPUT_SIZE).data;
    const area = YOLO_INPUT_SIZE * YOLO_INPUT_SIZE;
    const chw = this._chw;

    for (let i = 0; i < area; i++) {
      const p = i * 4;
      chw[i] = rgba[p] / 255;
      chw[area + i] = rgba[p + 1] / 255;
      chw[2 * area + i] = rgba[p + 2] / 255;
    }

    const tensor = new window.ort.Tensor("float32", chw, [1, 3, YOLO_INPUT_SIZE, YOLO_INPUT_SIZE]);
    const outputs = await this._session.run({ [this._inputName]: tensor });
    const out = outputs[this._outputName];
    if (!out || !out.data || !out.dims) return [];

    return this._decodeYolo11(out.data, out.dims, frameWidth, frameHeight, scale, padX, padY);
  }

  _decodeYolo11(data, dims, frameW, frameH, scale, padX, padY) {
    // Expected YOLO11 output shape: [1, 84, 2100] -> 4 box coords + 80 class scores
    const numAttrs = dims[1]; // 84
    const numBoxes = dims[2]; // 2100
    const numClasses = numAttrs - 4;
    const candidates = [];

    for (let i = 0; i < numBoxes; i++) {
      let bestScore = DETECTION_MIN_SCORE;
      let bestCls = -1;

      for (let c = 0; c < numClasses; c++) {
        const score = data[(4 + c) * numBoxes + i];
        if (score > bestScore) {
          bestScore = score;
          bestCls = c;
        }
      }
      if (bestCls < 0) continue;

      const cx = data[i];
      const cy = data[numBoxes + i];
      const bw = data[2 * numBoxes + i];
      const bh = data[3 * numBoxes + i];

      const x1 = Math.max(0, Math.min(frameW - 1, Math.round((cx - bw / 2 - padX) / scale)));
      const y1 = Math.max(0, Math.min(frameH - 1, Math.round((cy - bh / 2 - padY) / scale)));
      const x2 = Math.max(0, Math.min(frameW - 1, Math.round((cx + bw / 2 - padX) / scale)));
      const y2 = Math.max(0, Math.min(frameH - 1, Math.round((cy + bh / 2 - padY) / scale)));
      if (x2 <= x1 || y2 <= y1) continue;

      const className = COCO_CLASSES[bestCls] || String(bestCls);
      candidates.push({
        className,
        vnLabel: cocoToVn(className),
        score: bestScore,
        bbox: [x1, y1, x2, y2],
      });
    }

    // Class-aware Greedy NMS
    candidates.sort((a, b) => b.score - a.score);
    const kept = [];
    for (const cand of candidates) {
      let suppressed = false;
      for (const k of kept) {
        if (k.className === cand.className && computeIoU(k.bbox, cand.bbox) > YOLO_IOU_THRESHOLD) {
          suppressed = true;
          break;
        }
      }
      if (!suppressed) {
        kept.push(cand);
        if (kept.length >= 15) break;
      }
    }
    return kept;
  }
}
