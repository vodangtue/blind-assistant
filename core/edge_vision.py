"""Edge Vision Engine (Loop 1): YOLO11n + optional Depth Anything V2 Small.

Runs fully offline on local hardware. Depth estimation executes every N frames
and caches the latest normalized inverse-depth map to preserve high FPS.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np

import config

logger = logging.getLogger(__name__)


@dataclass
class RawDetection:
    """Single object detection output from YOLO11n."""

    class_name: str
    vn_label: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2) in pixel coordinates


@dataclass
class EdgeVisionResult:
    """Combined output from one edge inference step."""

    detections: List[RawDetection] = field(default_factory=list)
    depth_map: Optional[np.ndarray] = None  # float32 [0.0, 1.0], higher = closer
    depth_updated: bool = False
    inference_ms: float = 0.0


class EdgeVisionEngine:
    """Offline object detection (YOLO11n) + throttled monocular depth estimation."""

    def __init__(
        self,
        yolo_model_path: str = config.YOLO_MODEL_PATH,
        conf_threshold: float = config.YOLO_CONF_THRESHOLD,
        iou_threshold: float = config.YOLO_IOU_THRESHOLD,
        use_depth: bool = config.USE_DEPTH_MODEL,
        depth_model_id: str = config.DEPTH_MODEL_ID,
        depth_interval: int = config.DEPTH_INTERVAL_FRAMES,
        device: str = config.INFERENCE_DEVICE,
    ) -> None:
        self.yolo_model_path = yolo_model_path
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.use_depth = use_depth
        self.depth_model_id = depth_model_id
        self.depth_interval = max(1, depth_interval)

        self.device = self._resolve_device(device)
        self._yolo = None
        self._depth_processor = None
        self._depth_model = None
        self._cached_depth: Optional[np.ndarray] = None
        self._frame_counter: int = 0

        self._load_yolo()
        if self.use_depth:
            self._load_depth_model()

    @staticmethod
    def _resolve_device(requested: str) -> str:
        if requested != "auto":
            return requested
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def _load_yolo(self) -> None:
        try:
            from ultralytics import YOLO

            logger.info("Loading YOLO model '%s' on %s...", self.yolo_model_path, self.device)
            self._yolo = YOLO(self.yolo_model_path)
            logger.info("YOLO11n loaded successfully.")
        except Exception as exc:
            logger.error("Failed to load YOLO model: %s", exc)
            self._yolo = None

    def _load_depth_model(self) -> None:
        try:
            import torch
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation

            logger.info(
                "Loading Depth Anything V2 '%s' on %s...", self.depth_model_id, self.device
            )
            self._depth_processor = AutoImageProcessor.from_pretrained(self.depth_model_id)
            self._depth_model = AutoModelForDepthEstimation.from_pretrained(self.depth_model_id)
            self._depth_model.to(self.device)
            self._depth_model.eval()
            logger.info("Depth Anything V2 Small loaded successfully.")
        except Exception as exc:
            logger.warning(
                "Depth Anything V2 unavailable (%s). Falling back to geometric distance heuristics.",
                exc,
            )
            self._depth_processor = None
            self._depth_model = None
            self.use_depth = False

    @property
    def depth_enabled(self) -> bool:
        return self.use_depth and self._depth_model is not None

    def infer(self, frame_bgr: np.ndarray) -> EdgeVisionResult:
        """Run YOLO11n on every frame and Depth Anything V2 every N frames."""
        t0 = time.perf_counter()
        self._frame_counter += 1

        detections = self._run_yolo(frame_bgr)
        depth_updated = False

        if self.depth_enabled and (
            self._cached_depth is None
            or (self._frame_counter - 1) % self.depth_interval == 0
        ):
            depth = self._run_depth(frame_bgr)
            if depth is not None:
                self._cached_depth = depth
                depth_updated = True

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return EdgeVisionResult(
            detections=detections,
            depth_map=self._cached_depth,
            depth_updated=depth_updated,
            inference_ms=elapsed_ms,
        )

    def _run_yolo(self, frame_bgr: np.ndarray) -> List[RawDetection]:
        if self._yolo is None:
            return []

        results = self._yolo.predict(
            source=frame_bgr,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            device=self.device,
            verbose=False,
        )
        if not results:
            return []

        r = results[0]
        names = r.names
        h, w = frame_bgr.shape[:2]
        detections: List[RawDetection] = []

        if r.boxes is None:
            return detections

        for box in r.boxes:
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            x1 = max(0, min(w - 1, int(x1)))
            y1 = max(0, min(h - 1, int(y1)))
            x2 = max(0, min(w - 1, int(x2)))
            y2 = max(0, min(h - 1, int(y2)))
            if x2 <= x1 or y2 <= y1:
                continue

            cls_name = str(names.get(cls_id, str(cls_id)))
            detections.append(
                RawDetection(
                    class_name=cls_name,
                    vn_label=config.coco_to_vn(cls_name),
                    confidence=conf,
                    bbox=(x1, y1, x2, y2),
                )
            )
        return detections

    def _run_depth(self, frame_bgr: np.ndarray) -> Optional[np.ndarray]:
        if self._depth_model is None or self._depth_processor is None:
            return None

        try:
            import torch
            from PIL import Image

            h, w = frame_bgr.shape[:2]
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)

            inputs = self._depth_processor(images=pil_img, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self._depth_model(**inputs)
                predicted_depth = outputs.predicted_depth  # (1, H', W')

            prediction = torch.nn.functional.interpolate(
                predicted_depth.unsqueeze(1),
                size=(h, w),
                mode="bicubic",
                align_corners=False,
            ).squeeze()

            depth_np = prediction.detach().cpu().numpy().astype(np.float32)
            d_min = float(np.min(depth_np))
            d_max = float(np.max(depth_np))
            if d_max - d_min < 1e-6:
                return np.zeros((h, w), dtype=np.float32)

            # Normalize to [0.0, 1.0]; Depth Anything V2 predicts relative inverse depth
            # so higher values correspond to closer surfaces.
            normalized = (depth_np - d_min) / (d_max - d_min)
            return normalized
        except Exception as exc:
            logger.warning("Depth inference failed on frame: %s", exc)
            return None
