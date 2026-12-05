"""Thread-safe camera and video frame buffer for Loop 1 and Loop 2."""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Optional, Tuple, Union

import cv2
import numpy as np

import config

logger = logging.getLogger(__name__)


class CameraStream:
    """Continuously captures frames in a background thread without blocking consumers.

    Supports both live webcams (int index) and video files (str path, with optional
    looping for repeatable KHKT demos).
    """

    def __init__(
        self,
        source: Union[int, str] = config.CAMERA_SOURCE,
        width: int = config.FRAME_WIDTH,
        height: int = config.FRAME_HEIGHT,
        loop_video: bool = True,
    ) -> None:
        self.source = source
        self.width = width
        self.height = height
        self.loop_video = loop_video
        self._is_video_file = isinstance(source, str) and not source.isdigit()

        self._cap: Optional[cv2.VideoCapture] = None
        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._frame_id: int = 0
        self._frame_ts: float = 0.0
        self._fps: float = 0.0

        self._running = False
        self._thread: Optional[threading.Thread] = None

    def start(self) -> bool:
        """Open the capture device and start the background reader thread."""
        if self._running:
            return True

        source = int(self.source) if isinstance(self.source, str) and self.source.isdigit() else self.source

        if isinstance(source, int) and os.name == "nt":
            # DirectShow avoids long startup delays on Windows webcams
            self._cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
            if not self._cap.isOpened():
                self._cap.release()
                self._cap = cv2.VideoCapture(source)
        else:
            self._cap = cv2.VideoCapture(source)

        if not self._cap or not self._cap.isOpened():
            logger.error("Failed to open camera/video source: %s", self.source)
            return False

        if not self._is_video_file:
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        # Grab an initial frame to confirm readability
        ret, frame = self._cap.read()
        if ret and frame is not None:
            with self._lock:
                self._latest_frame = frame
                self._frame_id = 1
                self._frame_ts = time.time()

        self._running = True
        self._thread = threading.Thread(
            target=self._capture_loop, name="CameraStreamThread", daemon=True
        )
        self._thread.start()
        logger.info("CameraStream started on source=%s", self.source)
        return True

    def _capture_loop(self) -> None:
        source_fps = 30.0
        if self._is_video_file and self._cap is not None:
            detected = self._cap.get(cv2.CAP_PROP_FPS)
            if detected and detected > 1.0:
                source_fps = detected
        frame_delay = (1.0 / source_fps) if self._is_video_file else 0.0

        fps_counter = 0
        fps_t0 = time.perf_counter()

        while self._running and self._cap is not None:
            t_start = time.perf_counter()
            ret, frame = self._cap.read()

            if not ret or frame is None:
                if self._is_video_file and self.loop_video:
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                time.sleep(0.02)
                continue

            now = time.time()
            with self._lock:
                self._latest_frame = frame
                self._frame_id += 1
                self._frame_ts = now

            fps_counter += 1
            elapsed = time.perf_counter() - fps_t0
            if elapsed >= 1.0:
                self._fps = fps_counter / elapsed
                fps_counter = 0
                fps_t0 = time.perf_counter()

            if frame_delay > 0.0:
                spent = time.perf_counter() - t_start
                if spent < frame_delay:
                    time.sleep(frame_delay - spent)

    def get_latest_frame(self) -> Tuple[Optional[np.ndarray], int, float]:
        """Return a thread-safe copy of (frame, frame_id, timestamp)."""
        with self._lock:
            if self._latest_frame is None:
                return None, self._frame_id, self._frame_ts
            return self._latest_frame.copy(), self._frame_id, self._frame_ts

    def get_latest_jpeg(self, quality: int = 85) -> Optional[bytes]:
        """Encode the latest frame to JPEG bytes for Loop 2 Vision API calls."""
        frame, _, _ = self.get_latest_frame()
        if frame is None:
            return None
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            return None
        return buf.tobytes()

    @property
    def fps(self) -> float:
        return self._fps

    def is_running(self) -> bool:
        return self._running

    def stop(self) -> None:
        """Stop the background thread and release the capture device."""
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        logger.info("CameraStream stopped.")

    def __enter__(self) -> "CameraStream":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()
