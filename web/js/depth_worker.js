/**
 * Dedicated Web Worker for Depth Anything V2 Small (ONNX).
 *
 * Key speedups for iPhone / mobile Safari:
 * 1. Runs completely off the main thread so camera & COCO-SSD never stutter.
 * 2. Bypasses AutoImageProcessor's hidden 518x518 resize by building the normalized
 *    NCHW Float32 Tensor directly at 168x168 (12x12 = 144 patches vs 1,369 patches).
 */

const TRANSFORMERS_CDN =
  "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.4.0/dist/transformers.min.js";
const DEPTH_MODEL_ID = "onnx-community/depth-anything-v2-small";

// ImageNet normalization constants used by Depth Anything V2
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];

let model = null;
let TensorCtor = null;
let deviceUsed = "wasm";

async function initModel() {
  const fileProgress = new Map();
  const handleProgress = (info) => {
    if (!info) return;
    const file = info.file || "model";
    if (info.status === "progress" && typeof info.progress === "number") {
      fileProgress.set(file, {
        progress: info.progress,
        loaded: info.loaded || 0,
        total: info.total || 0,
      });
    } else if (info.status === "done") {
      const prev = fileProgress.get(file) || { loaded: 0, total: 0 };
      fileProgress.set(file, {
        progress: 100,
        loaded: prev.total || prev.loaded,
        total: prev.total,
      });
    }

    let totalBytes = 0;
    let loadedBytes = 0;
    let sumPct = 0;
    let count = 0;
    for (const entry of fileProgress.values()) {
      totalBytes += entry.total || 0;
      loadedBytes += entry.loaded || 0;
      sumPct += entry.progress || 0;
      count += 1;
    }

    const pct =
      totalBytes > 0
        ? Math.min(99, Math.round((loadedBytes / totalBytes) * 100))
        : count > 0
          ? Math.min(99, Math.round(sumPct / count))
          : 5;

    const mbText =
      totalBytes > 0
        ? ` (${(loadedBytes / 1048576).toFixed(1)}/${(totalBytes / 1048576).toFixed(1)} MB)`
        : "";
    self.postMessage({ type: "progress", pct, label: `${pct}%${mbText}` });
  };

  try {
    self.postMessage({ type: "progress", pct: 5, label: "Đang tải Worker AI..." });
    const { AutoModelForDepthEstimation, Tensor, env } = await import(TRANSFORMERS_CDN);
    env.allowLocalModels = false;
    env.useBrowserCache = true;
    TensorCtor = Tensor;

    const hasWebGpu = typeof navigator !== "undefined" && "gpu" in navigator;
    const preferredDevice = hasWebGpu ? "webgpu" : "wasm";

    try {
      model = await AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL_ID, {
        device: preferredDevice,
        dtype: "q8",
        progress_callback: handleProgress,
      });
      deviceUsed = preferredDevice;
    } catch (gpuErr) {
      if (preferredDevice === "webgpu") {
        self.postMessage({ type: "progress", pct: 15, label: "Chuyển sang WASM..." });
        model = await AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL_ID, {
          device: "wasm",
          dtype: "q8",
          progress_callback: handleProgress,
        });
        deviceUsed = "wasm";
      } else {
        throw gpuErr;
      }
    }

    self.postMessage({
      type: "ready",
      device: deviceUsed,
      label: `Xong 168px (${deviceUsed.toUpperCase()})`,
    });
  } catch (err) {
    self.postMessage({
      type: "error",
      error: String(err?.message || err),
    });
  }
}

async function runDepth(rgbaBuffer, width, height) {
  if (!model || !TensorCtor) return;
  const t0 = performance.now();

  try {
    const rgba = new Uint8ClampedArray(rgbaBuffer);
    const area = width * height;
    const chw = new Float32Array(3 * area);

    // Convert RGBA [0..255] -> normalized NCHW Float32
    for (let i = 0; i < area; i++) {
      const p = i * 4;
      chw[i] = (rgba[p] / 255 - MEAN[0]) / STD[0];
      chw[area + i] = (rgba[p + 1] / 255 - MEAN[1]) / STD[1];
      chw[2 * area + i] = (rgba[p + 2] / 255 - MEAN[2]) / STD[2];
    }

    const inputTensor = new TensorCtor("float32", chw, [1, 3, height, width]);
    const output = await model({ pixel_values: inputTensor });
    const pred = output?.predicted_depth;

    if (!pred || !pred.data || !pred.dims || pred.dims.length < 2) {
      self.postMessage({ type: "frame_done" });
      return;
    }

    const dims = pred.dims;
    const outH = dims[dims.length - 2];
    const outW = dims[dims.length - 1];
    const raw = pred.data;
    const n = outW * outH;

    let dMin = Infinity;
    let dMax = -Infinity;
    for (let i = 0; i < n; i++) {
      const v = raw[i];
      if (v < dMin) dMin = v;
      if (v > dMax) dMax = v;
    }

    const range = dMax - dMin;
    const norm = new Float32Array(n);
    if (range > 1e-6) {
      for (let i = 0; i < n; i++) {
        norm[i] = (raw[i] - dMin) / range;
      }
    }

    const ms = Math.round(performance.now() - t0);
    self.postMessage(
      { type: "depth", data: norm.buffer, width: outW, height: outH, ms },
      [norm.buffer]
    );
  } catch (err) {
    self.postMessage({ type: "frame_error", error: String(err?.message || err) });
  }
}

self.onmessage = (event) => {
  const msg = event.data;
  if (!msg) return;
  if (msg.type === "init") {
    initModel();
  } else if (msg.type === "infer") {
    runDepth(msg.rgba, msg.width, msg.height);
  }
};
