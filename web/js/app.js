/**
 * Camera-Only Full-Screen Voice-First Dual-Loop Assistant.
 *
 * Design for visually impaired users:
 * - Zero buttons, zero menus, zero text inputs on screen — 100% full-screen camera.
 * - Loop 1 (Offline Local AI): Runs TensorFlow.js COCO-SSD directly on the user's device
 *   for real-time obstacle avoidance, 3-zone spatial audio, Radar beeps, and Safety Interrupt.
 * - Loop 2 (Online AI Agent): Pure voice interaction via Web SpeechRecognition (vi-VN)
 *   connected to the online Gemini backend (`/api/chat`).
 * - Single tap anywhere on the screen unlocks fullscreen/audio/camera on first launch,
 *   and afterward triggers immediate voice listening (or continuous hands-free listening).
 */

import {
  DEPTH_INTERVAL_FRAMES,
  TIER_CRITICAL,
  TIER_NEAR,
  ZONE_CENTER_END,
  ZONE_LEFT_END,
  ZONE_SHORT_VN,
} from "./config.js";
import { OfflineVisionEngine } from "./vision_engine.js";
import { OfflineDepthEngine } from "./depth_engine.js";
import { SpatialFilter } from "./spatial_filter.js";
import { WebAudioManager } from "./audio_manager.js";
import { WebConversationalAgent } from "./agent.js";

const stageEl = document.getElementById("stage");
const videoEl = document.getElementById("camera-video");
const canvasEl = document.getElementById("hud-canvas");
const ctx = canvasEl.getContext("2d");

const loadingHudEl = document.getElementById("loading-hud");
const detProgressBar = document.getElementById("det-progress-bar");
const detProgressText = document.getElementById("det-progress-text");
const depthProgressBar = document.getElementById("depth-progress-bar");
const depthProgressText = document.getElementById("depth-progress-text");

const vision = new OfflineVisionEngine();
const depthEngine = new OfflineDepthEngine();
const spatial = new SpatialFilter();
const audio = new WebAudioManager();

function captureLatestFrameBase64() {
  if (!videoEl.videoWidth || !videoEl.videoHeight) return "";
  const off = document.createElement("canvas");
  off.width = Math.min(640, videoEl.videoWidth);
  off.height = Math.round(off.width * (videoEl.videoHeight / videoEl.videoWidth));
  off.getContext("2d").drawImage(videoEl, 0, 0, off.width, off.height);
  return (off.toDataURL("image/jpeg", 0.8).split(",")[1]) || "";
}

const agent = new WebConversationalAgent({
  getFrameBase64: captureLatestFrameBase64,
  setRadarTarget: (objName) => spatial.setTarget(objName),
});

let activated = false;
let isInferring = false;
let frameCounter = 0;
let agentBusy = false;
let isListening = false;
let latestAnalysis = { objects: [], radarTargetClass: "" };
let interruptFlashUntil = 0;
let recognition = null;
let wakeLock = null;

// Offscreen canvas for rendering the mini Depth Anything V2 heatmap overlay
const depthPipCanvas = document.createElement("canvas");
const depthPipCtx = depthPipCanvas.getContext("2d");

// Register offline Service Worker
if ("serviceWorker" in navigator) {
  window.addEventListener("load", () => {
    navigator.serviceWorker.register("./sw.js").catch(() => {});
  });
}

// Start camera & preload both local offline AI models with live progress
startCamera();

let detDone = false;
let depthDone = false;

function maybeHideLoadingHud() {
  if (detDone && depthDone && loadingHudEl) {
    setTimeout(() => {
      loadingHudEl.classList.add("done");
      setTimeout(() => {
        loadingHudEl.style.display = "none";
      }, 500);
    }, 1000);
  }
}

function setDetProgress(pct, label) {
  if (detProgressBar) detProgressBar.style.width = `${pct}%`;
  if (detProgressText) detProgressText.textContent = label;
}

function setDepthProgress(pct, label) {
  if (depthProgressBar) depthProgressBar.style.width = `${pct}%`;
  if (depthProgressText) depthProgressText.textContent = label;
}

setDetProgress(5, "Đang kết nối...");
vision.load((pct, label) => {
  setDetProgress(pct, label);
}).then(() => {
  detDone = true;
  maybeHideLoadingHud();
});

setDepthProgress(5, "Đang kết nối...");
depthEngine.load((pct, label) => {
  setDepthProgress(pct, label);
}).then(() => {
  depthDone = true;
  maybeHideLoadingHud();
});

// ---------------------------------------------------------------------------
// Camera, Fullscreen & WakeLock
// ---------------------------------------------------------------------------
async function startCamera() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) return;
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: { ideal: "environment" },
        width: { ideal: 1280 },
        height: { ideal: 720 },
      },
      audio: false,
    });
    videoEl.srcObject = stream;
    await videoEl.play();
  } catch (_) {
    try {
      const fallback = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      videoEl.srcObject = fallback;
      await videoEl.play();
    } catch (err) {
      console.warn("Camera permission error:", err);
    }
  }
}

function enterFullscreen() {
  const el = document.documentElement;
  try {
    if (!document.fullscreenElement) {
      if (el.requestFullscreen) el.requestFullscreen().catch(() => {});
      else if (el.webkitRequestFullscreen) el.webkitRequestFullscreen();
    }
  } catch (_) {}
}

async function requestWakeLock() {
  try {
    if ("wakeLock" in navigator) {
      wakeLock = await navigator.wakeLock.request("screen");
    }
  } catch (_) {}
}

document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible" && activated) {
    requestWakeLock();
  }
});

// ---------------------------------------------------------------------------
// Hands-Free Continuous Vietnamese Voice Recognition
// ---------------------------------------------------------------------------
function startContinuousVoice() {
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SR || isListening) return;

  try {
    recognition = new SR();
    recognition.lang = "vi-VN";
    recognition.continuous = false; // Single-utterance + auto-restart is most reliable on Android Chrome
    recognition.interimResults = false;
    recognition.maxAlternatives = 1;

    recognition.onstart = () => {
      isListening = true;
    };

    recognition.onresult = async (event) => {
      const transcript = event.results?.[0]?.[0]?.transcript?.trim() || "";
      if (!transcript) return;

      // Ignore accidental self-capture while TTS is speaking
      if (audio.isSpeaking) return;

      await handleVoiceQuery(transcript);
    };

    recognition.onerror = () => {
      isListening = false;
    };

    recognition.onend = () => {
      isListening = false;
      // Automatically resume hands-free listening when not busy
      if (activated) {
        setTimeout(() => {
          if (activated && !agentBusy && !audio.isSpeaking && !isListening) {
            startContinuousVoice();
          }
        }, 450);
      }
    };

    recognition.start();
  } catch (_) {
    isListening = false;
  }
}

function stopVoice() {
  if (recognition) {
    try {
      recognition.onend = null;
      recognition.stop();
    } catch (_) {}
    recognition = null;
  }
  isListening = false;
}

async function handleVoiceQuery(transcript) {
  if (agentBusy) return;
  agentBusy = true;
  stopVoice();

  try {
    audio.playTone(720, 55, 0.16);
    if (navigator.vibrate) {
      try { navigator.vibrate(40); } catch (_) {}
    }

    const reply = await agent.ask(transcript);
    if (reply) {
      audio.speakAgent(reply);
    }
  } finally {
    agentBusy = false;
    // Wait briefly until TTS finishes, then resume hands-free listening
    const waitAndResume = () => {
      if (!activated) return;
      if (audio.isSpeaking) {
        setTimeout(waitAndResume, 350);
      } else if (!agentBusy && !isListening) {
        startContinuousVoice();
      }
    };
    setTimeout(waitAndResume, 500);
  }
}

// ---------------------------------------------------------------------------
// Full-Screen Touch / Spacebar Activation (No Buttons Needed!)
// ---------------------------------------------------------------------------
async function onScreenTap() {
  audio.unlock();
  enterFullscreen();

  if (!activated) {
    activated = true;
    requestWakeLock();
    if (!videoEl.srcObject) {
      await startCamera();
    }
    if (navigator.vibrate) {
      try { navigator.vibrate([60, 40, 60]); } catch (_) {}
    }
    audio.playTone(880, 80, 0.2);
    audio.speakRadar("Trợ lý thị giác đã sẵn sàng. Bạn cứ nói bất cứ lúc nào.");
    setTimeout(() => {
      if (!isListening && !agentBusy) startContinuousVoice();
    }, 2200);
    return;
  }

  // Subsequent tap anywhere on screen: interrupt current speech & listen immediately
  if (audio.isAgentSpeaking) {
    audio.interrupt();
  }
  stopVoice();
  audio.playTone(660, 60, 0.18);
  if (navigator.vibrate) {
    try { navigator.vibrate(50); } catch (_) {}
  }
  startContinuousVoice();
}

stageEl.addEventListener("pointerdown", onScreenTap);

window.addEventListener("keydown", (e) => {
  if (e.code === "Space") {
    e.preventDefault();
    onScreenTap();
  }
});

// ---------------------------------------------------------------------------
// Loop 1: Continuous Local Offline Obstacle Detection & Minimal Camera Overlay
// ---------------------------------------------------------------------------
function resizeCanvas() {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = window.innerWidth;
  const h = window.innerHeight;
  if (canvasEl.width !== Math.round(w * dpr) || canvasEl.height !== Math.round(h * dpr)) {
    canvasEl.width = Math.round(w * dpr);
    canvasEl.height = Math.round(h * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }
}

window.addEventListener("resize", resizeCanvas);

function mapBoxToViewport(bbox, srcW, srcH, viewW, viewH) {
  const scale = Math.max(viewW / srcW, viewH / srcH);
  const offsetX = (viewW - srcW * scale) / 2;
  const offsetY = (viewH - srcH * scale) / 2;
  return [
    bbox[0] * scale + offsetX,
    bbox[1] * scale + offsetY,
    bbox[2] * scale + offsetX,
    bbox[3] * scale + offsetY,
  ];
}

async function runInferenceStep() {
  if (isInferring || !vision.isReady) return;
  const srcW = videoEl.videoWidth;
  const srcH = videoEl.videoHeight;
  if (!srcW || !srcH) return;

  isInferring = true;
  frameCounter += 1;
  try {
    // Run Depth Anything V2 Small asynchronously every N frames without blocking detection
    if (depthEngine.isReady && frameCounter % DEPTH_INTERVAL_FRAMES === 0) {
      depthEngine.triggerEstimate(videoEl);
    }

    const detections = await vision.detect(videoEl, srcW, srcH);
    const analysis = spatial.process(detections, srcW, srcH, depthEngine.latestDepth);
    latestAnalysis = analysis;

    if (activated) {
      if (analysis.radarBeepIntervalMs) {
        audio.maybePlayRadarBeep(analysis.radarBeepIntervalMs, analysis.radarBeepFreqHz);
      }
      for (const action of analysis.safetyActions) {
        if (action.kind === "SAFETY_INTERRUPT") {
          interruptFlashUntil = performance.now() + 2200;
          audio.safetyInterruptSpeak(action.messageVn);
        } else if (action.kind === "OBSTACLE_WARNING") {
          audio.speakSafety(action.messageVn, action.urgent);
        } else if (action.kind === "RADAR_GUIDANCE") {
          audio.speakRadar(action.messageVn);
        }
      }
    }
  } catch (err) {
    console.warn("Loop 1 error:", err);
  } finally {
    isInferring = false;
  }
}

function drawOverlay() {
  resizeCanvas();
  const w = window.innerWidth;
  const h = window.innerHeight;
  ctx.clearRect(0, 0, w, h);

  const srcW = videoEl.videoWidth;
  const srcH = videoEl.videoHeight;
  if (!srcW || !srcH) return;

  // Subtle 3-zone guides
  const xLeft = Math.round(w * ZONE_LEFT_END);
  const xRight = Math.round(w * ZONE_CENTER_END);
  ctx.save();
  ctx.setLineDash([8, 8]);
  ctx.strokeStyle = "rgba(255, 255, 255, 0.25)";
  ctx.lineWidth = 1.2;
  for (const x of [xLeft, xRight]) {
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, h);
    ctx.stroke();
  }
  ctx.restore();

  // Bounding boxes from local offline AI
  for (const obj of latestAnalysis.objects || []) {
    const [x1, y1, x2, y2] = mapBoxToViewport(obj.bbox, srcW, srcH, w, h);
    const bw = x2 - x1;
    const bh = y2 - y1;
    if (bw <= 2 || bh <= 2) continue;

    let color = "#2ec46b";
    if (obj.isRadarTarget) color = "#00e5ff";
    else if (obj.distanceTier === TIER_CRITICAL) color = "#ef3b3b";
    else if (obj.distanceTier === TIER_NEAR) color = "#ff9f1c";

    ctx.strokeStyle = color;
    ctx.lineWidth = obj.distanceTier === TIER_CRITICAL || obj.isRadarTarget ? 3.5 : 2;
    ctx.strokeRect(x1, y1, bw, bh);

    const vnCap = obj.vnLabel.charAt(0).toUpperCase() + obj.vnLabel.slice(1);
    const zoneShort = ZONE_SHORT_VN[obj.zone] || obj.zone;
    const label = `${vnCap} | ${zoneShort} | ${obj.distanceTier}`;
    ctx.font = "700 14px system-ui, sans-serif";
    const pillW = ctx.measureText(label).width + 16;
    const px = Math.max(4, Math.min(w - pillW - 4, x1));
    const py = Math.max(8, y1 - 28);

    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.roundRect(px, py, pillW, 24, 5);
    ctx.fill();

    ctx.fillStyle = obj.isRadarTarget ? "#04131c" : "#ffffff";
    ctx.fillText(label, px + 8, py + 17);
  }

  // Mini Depth Anything V2 heatmap (top-right corner, non-interactive)
  if (depthEngine.latestDepth) {
    drawDepthPip(depthEngine.latestDepth, w);
  }

  // Red border flash during Safety Interrupt
  if (performance.now() < interruptFlashUntil) {
    ctx.strokeStyle = "rgba(239, 59, 59, 0.9)";
    ctx.lineWidth = 12;
    ctx.strokeRect(6, 6, w - 12, h - 12);
  }
}

function drawDepthPip(depthMap, viewW) {
  const { data, width, height } = depthMap;
  if (!data || !width || !height) return;

  if (depthPipCanvas.width !== width || depthPipCanvas.height !== height) {
    depthPipCanvas.width = width;
    depthPipCanvas.height = height;
  }

  const imgData = depthPipCtx.createImageData(width, height);
  const px = imgData.data;
  for (let i = 0; i < width * height; i++) {
    const v = Math.max(0, Math.min(1, data[i]));
    // Inferno-like palette: far = dark purple, near = orange, critical = bright yellow
    const r = Math.round(Math.min(255, v * 360));
    const g = Math.round(Math.max(0, Math.min(255, (v - 0.35) * 390)));
    const b = Math.round(Math.max(0, Math.min(255, Math.sin(v * Math.PI) * 165)));
    const idx = i * 4;
    px[idx] = r;
    px[idx + 1] = g;
    px[idx + 2] = b;
    px[idx + 3] = 225;
  }
  depthPipCtx.putImageData(imgData, 0, 0);

  const pipW = Math.min(140, Math.round(viewW * 0.28));
  const pipH = Math.round((pipW * height) / width);
  const x = viewW - pipW - 12;
  const y = 12;

  ctx.save();
  ctx.drawImage(depthPipCanvas, x, y, pipW, pipH);
  ctx.strokeStyle = "rgba(255, 255, 255, 0.7)";
  ctx.lineWidth = 1.5;
  ctx.strokeRect(x, y, pipW, pipH);

  if (depthEngine.lastInferenceMs > 0) {
    ctx.fillStyle = "rgba(0, 0, 0, 0.65)";
    ctx.fillRect(x, y + pipH - 18, pipW, 18);
    ctx.fillStyle = "#ffffff";
    ctx.font = "700 11px system-ui, sans-serif";
    ctx.fillText(`Depth ${depthMap.width}px: ${depthEngine.lastInferenceMs}ms`, x + 5, y + pipH - 5);
  }
  ctx.restore();
}

function loop() {
  runInferenceStep();
  drawOverlay();
  requestAnimationFrame(loop);
}

requestAnimationFrame(loop);
