/**
 * Main-thread bridge for the dedicated Depth Anything V2 Small Web Worker.
 * Keeps camera + COCO-SSD completely smooth while running 168x168 depth off-thread.
 */

// 168 = 12 * 14 (valid ViT-Small patch14 multiple -> 144 patches, ~10x faster than 518px)
export const FAST_DEPTH_SIZE = 168;

export class OfflineDepthEngine {
  constructor() {
    this._worker = null;
    this.isLoading = false;
    this.isReady = false;
    this.device = "wasm";
    this.lastInferenceMs = 0;
    this.latestDepth = null; // { data: Float32Array [0..1], width: number, height: number }
    this._busy = false;
    this._offscreen = document.createElement("canvas");
    this._offscreen.width = FAST_DEPTH_SIZE;
    this._offscreen.height = FAST_DEPTH_SIZE;
    this._offCtx = this._offscreen.getContext("2d", { willReadFrequently: true });
  }

  load(onProgress = () => {}) {
    if (this.isReady || this.isLoading) {
      return Promise.resolve(this.isReady);
    }
    this.isLoading = true;

    return new Promise((resolve) => {
      try {
        this._worker = new Worker(new URL("./depth_worker.js", import.meta.url), {
          type: "module",
        });

        this._worker.onmessage = (event) => {
          const msg = event.data;
          if (!msg) return;

          if (msg.type === "progress") {
            onProgress(msg.pct, msg.label);
          } else if (msg.type === "ready") {
            this.isReady = true;
            this.isLoading = false;
            this.device = msg.device || "wasm";
            onProgress(100, msg.label || "Xong");
            resolve(true);
          } else if (msg.type === "error") {
            console.warn("Depth worker error:", msg.error);
            this.isReady = false;
            this.isLoading = false;
            onProgress(100, "Fallback hình học");
            resolve(false);
          } else if (msg.type === "depth") {
            this.latestDepth = {
              data: new Float32Array(msg.data),
              width: msg.width,
              height: msg.height,
            };
            this.lastInferenceMs = msg.ms || 0;
            this._busy = false;
          } else if (msg.type === "frame_done" || msg.type === "frame_error") {
            if (msg.error) console.warn("Depth frame error:", msg.error);
            this._busy = false;
          }
        };

        this._worker.onerror = (err) => {
          console.warn("Depth worker failed to start:", err);
          this.isReady = false;
          this.isLoading = false;
          onProgress(100, "Fallback hình học");
          resolve(false);
        };

        this._worker.postMessage({ type: "init" });
      } catch (err) {
        console.warn("Web Worker unavailable for depth:", err);
        this.isReady = false;
        this.isLoading = false;
        onProgress(100, "Fallback hình học");
        resolve(false);
      }
    });
  }

  /**
   * Zero-blocking off-thread depth estimate using Transferable ArrayBuffer.
   */
  triggerEstimate(videoEl) {
    if (!this.isReady || this._busy || !this._worker || !videoEl || videoEl.readyState < 2) {
      return;
    }
    if (!videoEl.videoWidth || !videoEl.videoHeight) return;

    this._busy = true;
    this._offCtx.drawImage(videoEl, 0, 0, FAST_DEPTH_SIZE, FAST_DEPTH_SIZE);
    const imgData = this._offCtx.getImageData(0, 0, FAST_DEPTH_SIZE, FAST_DEPTH_SIZE);
    const buf = imgData.data.buffer;

    this._worker.postMessage(
      { type: "infer", rgba: buf, width: FAST_DEPTH_SIZE, height: FAST_DEPTH_SIZE },
      [buf]
    );
  }
}
