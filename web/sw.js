/**
 * Service Worker for Offline-First PWA operation.
 * Caches the app shell and runtime-caches TensorFlow.js scripts & COCO-SSD weights
 * so Loop 1 runs 100% offline on the user's device after the first visit.
 */

const CACHE_NAME = "blindassist-pwa-v7";
const APP_SHELL = [
  "./",
  "./index.html",
  "./styles.css",
  "./manifest.json",
  "./models/yolo11n.onnx",
  "./js/config.js",
  "./js/vision_engine.js",
  "./js/depth_engine.js",
  "./js/depth_worker.js",
  "./js/spatial_filter.js",
  "./js/audio_manager.js",
  "./js/agent.js",
  "./js/app.js",
];

// Hosts whose assets (TF.js scripts & COCO-SSD model shards) should be cached for offline use
const CACHEABLE_EXTERNAL_HOSTS = [
  "cdn.jsdelivr.net",
  "storage.googleapis.com",
  "tfhub.dev",
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(APP_SHELL)).catch(() => {})
  );
  self.skipWaiting();
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k)))
    )
  );
  self.clients.claim();
});

self.addEventListener("fetch", (event) => {
  const req = event.request;
  if (req.method !== "GET") return;

  const url = new URL(req.url);

  // Never cache live Gemini API calls
  if (url.hostname === "generativelanguage.googleapis.com") {
    return;
  }

  const isSameOrigin = url.origin === self.location.origin;
  const isCacheableModelAsset = CACHEABLE_EXTERNAL_HOSTS.some(
    (h) => url.hostname === h || url.hostname.endsWith(`.${h}`)
  );

  if (!isSameOrigin && !isCacheableModelAsset) {
    return;
  }

  // Cache-first for model shards & app shell, updating in background when online
  event.respondWith(
    caches.match(req).then((cached) => {
      const networkFetch = fetch(req)
        .then((res) => {
          if (res && (res.status === 200 || res.type === "opaque")) {
            const copy = res.clone();
            caches.open(CACHE_NAME).then((cache) => cache.put(req, copy)).catch(() => {});
          }
          return res;
        })
        .catch(() => cached);

      return cached || networkFetch;
    })
  );
});
