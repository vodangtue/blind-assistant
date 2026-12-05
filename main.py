"""Entry point for the Indoor AI Visual Assistant (Dual-Loop PoC).

Orchestrates:
- CameraStream (background frame buffer)
- Loop 1: Edge Safety & Radar Loop (offline, continuous, high-priority thread)
- Loop 2: Conversational AI Agent (on-demand online thread via Space / T)
- AudioManager (interruptible Vietnamese TTS + Safety Interrupt + Radar beeps)
- HUDVisualizer (main-thread OpenCV window for live demo & KHKT screenshots)

Hotkeys:
  Space : Voice prompt (Vietnamese STT with automatic CLI text fallback)
  T     : Type prompt directly in terminal
  R     : Clear Radar target object
  D     : Toggle Depth Anything V2 PiP heatmap
  Q/Esc : Quit
"""

from __future__ import annotations

import argparse
import logging
import sys
import threading
import time
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

import config
from core.agent import ConversationalAgent
from core.audio_manager import AudioManager, listen_vietnamese
from core.camera import CameraStream
from core.edge_vision import EdgeVisionEngine
from core.spatial_filter import SpatialAnalysis, SpatialFilter
from utils.visualizer import HUDVisualizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("main")


@dataclass
class _SharedRenderState:
    frame: Optional[np.ndarray] = None
    analysis: SpatialAnalysis = None  # type: ignore[assignment]
    depth_map: Optional[np.ndarray] = None
    loop1_fps: float = 0.0


class DualLoopAssistant:
    """Coordinates Loop 1 (Edge Safety/Radar) and Loop 2 (Gemini Agent)."""

    def __init__(
        self,
        source: int | str = config.CAMERA_SOURCE,
        use_depth: bool = config.USE_DEPTH_MODEL,
        device: str = config.INFERENCE_DEVICE,
    ) -> None:
        self.camera = CameraStream(source=source)
        self.vision = EdgeVisionEngine(use_depth=use_depth, device=device)
        self.spatial = SpatialFilter()
        self.audio = AudioManager()
        self.visualizer = HUDVisualizer(show_depth_pip=use_depth)
        self.agent = ConversationalAgent(
            get_frame_jpeg=self.camera.get_latest_jpeg,
            set_radar_target=self.spatial.set_target,
        )

        self._state_lock = threading.Lock()
        self._render_state = _SharedRenderState(analysis=SpatialAnalysis())

        self._status_lock = threading.Lock()
        self._agent_status: str = (
            config.AgentStatus.IDLE
            if self.agent.is_available
            else config.AgentStatus.OFFLINE
        )
        self._agent_busy: bool = False
        self._interrupt_banner_until: float = 0.0

        self._running = False
        self._loop1_thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------------
    # Thread-safe Status Helpers
    # ------------------------------------------------------------------
    def _set_agent_status(self, status: str) -> None:
        with self._status_lock:
            self._agent_status = status

    def _get_hud_status(self) -> tuple[str, bool]:
        now = time.monotonic()
        with self._status_lock:
            interrupt_active = now < self._interrupt_banner_until
            if interrupt_active:
                return config.AgentStatus.SAFETY_INTERRUPT, True
            if self._agent_status in {
                config.AgentStatus.LISTENING,
                config.AgentStatus.THINKING,
            }:
                return self._agent_status, False
            if self.audio.is_agent_speaking:
                return config.AgentStatus.SPEAKING, False
            if not self.agent.is_available:
                return config.AgentStatus.OFFLINE, False
            return config.AgentStatus.IDLE, False

    def _trigger_safety_interrupt_banner(self, duration_sec: float = 2.5) -> None:
        with self._status_lock:
            self._interrupt_banner_until = time.monotonic() + duration_sec

    # ------------------------------------------------------------------
    # Loop 1: Continuous Offline Edge Safety & Radar Thread
    # ------------------------------------------------------------------
    def _edge_safety_loop(self) -> None:
        last_frame_id = -1
        fps_count = 0
        fps_t0 = time.perf_counter()
        loop_fps = 0.0

        logger.info("Loop 1 (Edge Safety & Radar) started.")
        while self._running:
            frame, frame_id, _ = self.camera.get_latest_frame()
            if frame is None or frame_id == last_frame_id:
                time.sleep(0.005)
                continue
            last_frame_id = frame_id

            vision_res = self.vision.infer(frame)
            analysis = self.spatial.process(
                detections=vision_res.detections,
                frame_shape=frame.shape[:2],
                depth_map=vision_res.depth_map,
            )

            # Radar beep feedback (non-blocking)
            if analysis.radar_beep_interval is not None:
                self.audio.maybe_play_radar_beep(
                    analysis.radar_beep_interval, analysis.radar_beep_freq_hz
                )

            # Handle safety / radar voice actions
            for action in analysis.safety_actions:
                if action.kind == "SAFETY_INTERRUPT":
                    was_agent_speaking = self.audio.is_agent_speaking
                    self._trigger_safety_interrupt_banner(2.5)
                    self.audio.safety_interrupt_speak(action.message_vn)
                    if was_agent_speaking:
                        logger.warning(
                            "SAFETY INTERRUPT! Cut off Agent TTS for obstacle: %s",
                            action.message_vn,
                        )
                elif action.kind == "OBSTACLE_WARNING":
                    if action.urgent:
                        self._trigger_safety_interrupt_banner(1.8)
                    self.audio.speak_safety(action.message_vn, urgent=action.urgent)
                elif action.kind == "RADAR_GUIDANCE":
                    self.audio.speak_radar(action.message_vn)

            fps_count += 1
            elapsed = time.perf_counter() - fps_t0
            if elapsed >= 0.5:
                loop_fps = fps_count / elapsed
                fps_count = 0
                fps_t0 = time.perf_counter()

            with self._state_lock:
                self._render_state.frame = frame
                self._render_state.analysis = analysis
                self._render_state.depth_map = vision_res.depth_map
                self._render_state.loop1_fps = loop_fps

        logger.info("Loop 1 stopped.")

    # ------------------------------------------------------------------
    # Loop 2: On-Demand Conversational Agent Trigger (Voice or Text)
    # ------------------------------------------------------------------
    def trigger_agent_interaction(self, text_only: bool = False) -> None:
        with self._status_lock:
            if self._agent_busy:
                logger.info("Agent is already handling a request.")
                return
            self._agent_busy = True

        worker = threading.Thread(
            target=self._run_agent_turn,
            args=(text_only,),
            name="AgentWorkerThread",
            daemon=True,
        )
        worker.start()

    def _run_agent_turn(self, text_only: bool) -> None:
        try:
            # Stop any previous agent speech when the user initiates a new prompt
            if self.audio.is_agent_speaking:
                self.audio.interrupt()

            user_prompt: Optional[str] = None
            if not text_only:
                self._set_agent_status(config.AgentStatus.LISTENING)
                logger.info("Listening for Vietnamese voice input...")
                transcript, err = listen_vietnamese()
                if transcript:
                    user_prompt = transcript
                    logger.info("User (voice): %s", user_prompt)
                else:
                    logger.info("Voice input unavailable (%s). Falling back to CLI text input.", err)

            if not user_prompt:
                self._set_agent_status(config.AgentStatus.LISTENING)
                try:
                    print("\n[Nhập câu hỏi tiếng Việt cho trợ lý AI, sau đó nhấn Enter]: ", end="", flush=True)
                    typed = input().strip()
                    user_prompt = typed if typed else None
                except EOFError:
                    user_prompt = None

            if not user_prompt:
                return

            self._set_agent_status(config.AgentStatus.THINKING)
            reply = self.agent.ask(user_prompt)
            logger.info("Agent: %s", reply)

            if reply:
                self._set_agent_status(config.AgentStatus.SPEAKING)
                self.audio.speak_agent(reply)
        finally:
            with self._status_lock:
                self._agent_busy = False
                self._agent_status = (
                    config.AgentStatus.IDLE
                    if self.agent.is_available
                    else config.AgentStatus.OFFLINE
                )

    # ------------------------------------------------------------------
    # Lifecycle & Main OpenCV UI Loop
    # ------------------------------------------------------------------
    def run(self) -> int:
        if not self.camera.start():
            logger.error("Could not start camera/video source. Exiting.")
            return 1

        self.audio.start()
        self._running = True
        self._loop1_thread = threading.Thread(
            target=self._edge_safety_loop, name="EdgeSafetyLoopThread", daemon=True
        )
        self._loop1_thread.start()

        logger.info("System ready. Press [Space] to speak, [T] to type, [R] to clear Radar, [Q] to quit.")
        try:
            while self._running:
                with self._state_lock:
                    frame = self._render_state.frame
                    analysis = self._render_state.analysis
                    depth_map = self._render_state.depth_map
                    fps = self._render_state.loop1_fps

                if frame is not None:
                    status, interrupt_active = self._get_hud_status()
                    hud = self.visualizer.render(
                        frame_bgr=frame,
                        analysis=analysis,
                        depth_map=depth_map,
                        agent_status=status,
                        fps=fps,
                        depth_enabled=self.vision.depth_enabled,
                        last_spoken=self.audio.last_spoken,
                        interrupt_active=interrupt_active,
                    )
                    cv2.imshow(config.WINDOW_TITLE, hud)

                key = cv2.waitKey(15) & 0xFF
                if key in (ord("q"), ord("Q"), 27):  # Q or ESC
                    break
                elif key == ord(" "):
                    self.trigger_agent_interaction(text_only=False)
                elif key in (ord("t"), ord("T")):
                    self.trigger_agent_interaction(text_only=True)
                elif key in (ord("r"), ord("R")):
                    if self.spatial.get_target():
                        self.spatial.clear_target()
                        self.audio.speak_radar("Đã tắt chế độ tìm đồ vật Radar.")
                        logger.info("Radar target cleared by hotkey [R].")
                elif key in (ord("d"), ord("D")):
                    self.visualizer.show_depth_pip = not self.visualizer.show_depth_pip
                    logger.info("Depth PiP toggled: %s", self.visualizer.show_depth_pip)
        except KeyboardInterrupt:
            logger.info("Interrupted by user (Ctrl+C).")
        finally:
            self.shutdown()

        return 0

    def shutdown(self) -> None:
        self._running = False
        if self._loop1_thread is not None and self._loop1_thread.is_alive():
            self._loop1_thread.join(timeout=2.0)
        self.camera.stop()
        self.audio.stop()
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        logger.info("Shutdown complete.")


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Indoor AI Visual Assistant (Dual-Loop PoC for KHKT)"
    )
    parser.add_argument(
        "--source",
        default=str(config.CAMERA_SOURCE),
        help="Camera index (e.g. 0) or path to a sample video file.",
    )
    parser.add_argument(
        "--no-depth",
        action="store_true",
        help="Disable Depth Anything V2 and use geometric bbox distance fallback.",
    )
    parser.add_argument(
        "--device",
        default=config.INFERENCE_DEVICE,
        choices=["auto", "cpu", "cuda"],
        help="Inference device for Loop 1 edge models.",
    )
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args()
    source: int | str = int(args.source) if args.source.isdigit() else args.source
    use_depth = (not args.no_depth) and config.USE_DEPTH_MODEL
    app = DualLoopAssistant(source=source, use_depth=use_depth, device=args.device)
    return app.run()


if __name__ == "__main__":
    sys.exit(main())
