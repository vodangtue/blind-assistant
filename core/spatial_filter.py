"""Spatial & Distance Filter, Anti-Spam Cooldown, and Radar Object Finder (Loop 1)."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

import config
from core.edge_vision import RawDetection


@dataclass
class TrackedObject:
    """Enriched detection with spatial zone, distance tier, and priority metadata."""

    class_name: str
    vn_label: str
    confidence: float
    bbox: Tuple[int, int, int, int]
    center_x_norm: float
    zone: str
    distance_tier: str
    proximity_score: float  # [0.0, 1.0], higher = closer
    is_obstacle: bool = False
    is_radar_target: bool = False

    @property
    def priority_key(self) -> Tuple[int, int, float]:
        """Higher tuple sorts first: CENTER+CRITICAL always wins."""
        is_center_critical = 1 if (
            self.zone == config.ZONE_CENTER and self.distance_tier == config.TIER_CRITICAL
        ) else 0
        tier_rank = config.TIER_PRIORITY.get(self.distance_tier, 0)
        return (is_center_critical, tier_rank, self.proximity_score)


@dataclass
class SafetyAction:
    """Actionable audio/interrupt instruction produced by Loop 1."""

    kind: str  # SAFETY_INTERRUPT | OBSTACLE_WARNING | RADAR_GUIDANCE
    message_vn: str
    urgent: bool = False
    target_obj: Optional[TrackedObject] = None


@dataclass
class SpatialAnalysis:
    """Full spatial reasoning output for a single frame."""

    objects: List[TrackedObject] = field(default_factory=list)
    critical_center_obstacle: Optional[TrackedObject] = None
    radar_target_class: str = ""
    radar_target_obj: Optional[TrackedObject] = None
    safety_actions: List[SafetyAction] = field(default_factory=list)
    radar_beep_interval: Optional[float] = None
    radar_beep_freq_hz: Optional[int] = None


class SpatialFilter:
    """Maps raw detections + depth map into 3-zone spatial warnings and Radar guidance."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._target_object: str = ""  # Canonical COCO/custom class name

        # Cooldown tracking: (class_name, zone) -> last_warn_ts
        self._object_cooldowns: Dict[Tuple[str, str], float] = {}
        self._last_global_warning_ts: float = 0.0
        self._last_interrupt_ts: float = 0.0
        self._last_radar_voice_ts: float = 0.0
        self._last_radar_missing_ts: float = 0.0

    # ------------------------------------------------------------------
    # Thread-safe Radar Target Controls (called by Loop 2 or hotkeys)
    # ------------------------------------------------------------------
    def set_target(self, object_name: Optional[str]) -> str:
        """Set or clear the Radar Mode target object. Returns canonical class name."""
        canonical = config.resolve_target_class(object_name or "")
        with self._lock:
            self._target_object = canonical
            self._last_radar_voice_ts = 0.0
            self._last_radar_missing_ts = 0.0
        return canonical

    def clear_target(self) -> None:
        self.set_target("")

    def get_target(self) -> str:
        with self._lock:
            return self._target_object

    # ------------------------------------------------------------------
    # Core Spatial Processing
    # ------------------------------------------------------------------
    def process(
        self,
        detections: List[RawDetection],
        frame_shape: Tuple[int, int],
        depth_map: Optional[np.ndarray] = None,
        now: Optional[float] = None,
    ) -> SpatialAnalysis:
        """Analyze detections for obstacles, Safety Interrupts, and Radar guidance."""
        t_now = time.monotonic() if now is None else now
        frame_h, frame_w = frame_shape[:2]
        target_cls = self.get_target()

        tracked: List[TrackedObject] = []
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            cx_norm = ((x1 + x2) * 0.5) / max(1, frame_w)
            zone = self._classify_zone(cx_norm)
            tier, prox = self._estimate_distance(det.bbox, frame_h, frame_w, depth_map)

            cls_lower = det.class_name.lower()
            is_target = bool(target_cls and cls_lower == target_cls)
            is_obstacle = cls_lower in config.OBSTACLE_CLASSES

            tracked.append(
                TrackedObject(
                    class_name=det.class_name,
                    vn_label=det.vn_label,
                    confidence=det.confidence,
                    bbox=det.bbox,
                    center_x_norm=cx_norm,
                    zone=zone,
                    distance_tier=tier,
                    proximity_score=prox,
                    is_obstacle=is_obstacle,
                    is_radar_target=is_target,
                )
            )

        # Sort by priority: CENTER + CRITICAL always first
        tracked.sort(key=lambda o: o.priority_key, reverse=True)

        analysis = SpatialAnalysis(
            objects=tracked,
            radar_target_class=target_cls,
        )

        # 1. Check for CRITICAL obstacle in CENTER zone (Safety Interrupt!)
        center_critical_obstacles = [
            obj
            for obj in tracked
            if obj.is_obstacle
            and obj.zone == config.ZONE_CENTER
            and obj.distance_tier == config.TIER_CRITICAL
            and not obj.is_radar_target
        ]
        if center_critical_obstacles:
            top_hazard = center_critical_obstacles[0]
            analysis.critical_center_obstacle = top_hazard

            if (t_now - self._last_interrupt_ts) >= config.SAFETY_INTERRUPT_COOLDOWN_SEC:
                self._last_interrupt_ts = t_now
                self._object_cooldowns[(top_hazard.class_name, top_hazard.zone)] = t_now
                self._last_global_warning_ts = t_now
                msg = f"Cảnh báo! Có {top_hazard.vn_label} rất gần ngay phía trước, hãy dừng lại."
                analysis.safety_actions.append(
                    SafetyAction(
                        kind="SAFETY_INTERRUPT",
                        message_vn=msg,
                        urgent=True,
                        target_obj=top_hazard,
                    )
                )

        # 2. Radar Mode (Object Finder)
        if target_cls:
            matches = [obj for obj in tracked if obj.is_radar_target]
            if matches:
                best = matches[0]
                analysis.radar_target_obj = best
                interval, freq_hz = self._compute_radar_beep(best)
                analysis.radar_beep_interval = interval
                analysis.radar_beep_freq_hz = freq_hz

                if (t_now - self._last_radar_voice_ts) >= config.RADAR_VOICE_COOLDOWN_SEC:
                    self._last_radar_voice_ts = t_now
                    msg = self._build_radar_message(best)
                    analysis.safety_actions.append(
                        SafetyAction(
                            kind="RADAR_GUIDANCE",
                            message_vn=msg,
                            urgent=False,
                            target_obj=best,
                        )
                    )
            else:
                if (t_now - self._last_radar_missing_ts) >= config.RADAR_MISSING_COOLDOWN_SEC:
                    self._last_radar_missing_ts = t_now
                    vn_target = config.coco_to_vn(target_cls)
                    analysis.safety_actions.append(
                        SafetyAction(
                            kind="RADAR_GUIDANCE",
                            message_vn=f"Chưa thấy {vn_target}, bạn hãy xoay camera chậm sang hai bên.",
                            urgent=False,
                            target_obj=None,
                        )
                    )
            return analysis

        # 3. Standard Obstacle Warnings (when no Safety Interrupt fired this frame)
        if not analysis.safety_actions and (
            t_now - self._last_global_warning_ts >= config.GLOBAL_WARNING_COOLDOWN_SEC
        ):
            for obj in tracked:
                if not obj.is_obstacle:
                    continue
                if obj.distance_tier == config.TIER_FAR:
                    continue

                key = (obj.class_name, obj.zone)
                last_seen = self._object_cooldowns.get(key, 0.0)
                if (t_now - last_seen) < config.OBJECT_COOLDOWN_SEC:
                    continue

                self._object_cooldowns[key] = t_now
                self._last_global_warning_ts = t_now

                zone_vn = config.ZONE_LABELS_VN.get(obj.zone, "phía trước")
                tier_vn = config.TIER_LABELS_VN.get(obj.distance_tier, "gần")
                msg = f"Chú ý, có {obj.vn_label} ở {zone_vn}, khoảng cách {tier_vn}."
                analysis.safety_actions.append(
                    SafetyAction(
                        kind="OBSTACLE_WARNING",
                        message_vn=msg,
                        urgent=(obj.distance_tier == config.TIER_CRITICAL),
                        target_obj=obj,
                    )
                )
                break  # At most one warning per frame to avoid audio spam

        return analysis

    # ------------------------------------------------------------------
    # Internal Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _classify_zone(cx_norm: float) -> str:
        if cx_norm < config.ZONE_LEFT_END:
            return config.ZONE_LEFT
        if cx_norm < config.ZONE_CENTER_END:
            return config.ZONE_CENTER
        return config.ZONE_RIGHT

    @staticmethod
    def _estimate_distance(
        bbox: Tuple[int, int, int, int],
        frame_h: int,
        frame_w: int,
        depth_map: Optional[np.ndarray],
    ) -> Tuple[str, float]:
        x1, y1, x2, y2 = bbox

        # Preferred path: normalized Depth Anything V2 map inside inner 60% of bbox
        if depth_map is not None and depth_map.shape[:2] == (frame_h, frame_w):
            bw = x2 - x1
            bh = y2 - y1
            mx = int(bw * 0.2)
            my = int(bh * 0.2)
            rx1 = max(x1, min(x2 - 1, x1 + mx))
            ry1 = max(y1, min(y2 - 1, y1 + my))
            rx2 = max(rx1 + 1, x2 - mx)
            ry2 = max(ry1 + 1, y2 - my)

            roi = depth_map[ry1:ry2, rx1:rx2]
            if roi.size > 0:
                prox = float(np.percentile(roi, config.DEPTH_BBOX_PERCENTILE))
                if prox >= config.DEPTH_CRITICAL_THRESHOLD:
                    return config.TIER_CRITICAL, prox
                if prox >= config.DEPTH_NEAR_THRESHOLD:
                    return config.TIER_NEAR, prox
                return config.TIER_FAR, prox

        # Fallback path: geometric bbox area ratio + bottom-edge y heuristic
        area_ratio = ((x2 - x1) * (y2 - y1)) / float(max(1, frame_w * frame_h))
        bottom_norm = y2 / float(max(1, frame_h))

        # Blend into a [0, 1] proximity score
        area_score = min(1.0, area_ratio / max(1e-6, config.FALLBACK_AREA_CRITICAL))
        bottom_score = max(0.0, min(1.0, (bottom_norm - 0.35) / 0.55))
        prox = float(0.6 * area_score + 0.4 * bottom_score)

        if (
            area_ratio >= config.FALLBACK_AREA_CRITICAL
            or (bottom_norm >= config.FALLBACK_BOTTOM_CRITICAL and area_ratio >= config.FALLBACK_AREA_NEAR)
        ):
            return config.TIER_CRITICAL, max(prox, 0.75)
        if (
            area_ratio >= config.FALLBACK_AREA_NEAR
            or bottom_norm >= config.FALLBACK_BOTTOM_NEAR
        ):
            return config.TIER_NEAR, max(min(prox, 0.74), 0.45)
        return config.TIER_FAR, min(prox, 0.44)

    @staticmethod
    def _compute_radar_beep(obj: TrackedObject) -> Tuple[float, int]:
        """Compute beep interval (s) and pitch (Hz): faster & higher as centered & closer."""
        # Center alignment score in [0.0, 1.0]: 1.0 when cx_norm == 0.5
        center_align = max(0.0, 1.0 - abs(obj.center_x_norm - 0.5) * 2.0)
        closeness = max(0.0, min(1.0, obj.proximity_score))
        combined = 0.55 * closeness + 0.45 * center_align

        interval = config.RADAR_BEEP_MAX_INTERVAL_SEC - combined * (
            config.RADAR_BEEP_MAX_INTERVAL_SEC - config.RADAR_BEEP_MIN_INTERVAL_SEC
        )
        freq_hz = int(580 + combined * 820)  # 580 Hz -> 1400 Hz
        return round(interval, 3), freq_hz

    @staticmethod
    def _build_radar_message(obj: TrackedObject) -> str:
        zone_vn = config.ZONE_LABELS_VN.get(obj.zone, "phía trước")
        tier_vn = config.TIER_LABELS_VN.get(obj.distance_tier, "gần")

        if obj.zone == config.ZONE_CENTER and obj.distance_tier == config.TIER_CRITICAL:
            return f"{obj.vn_label.capitalize()} đang ở ngay trước mặt, rất gần, bạn có thể với lấy."
        if obj.zone == config.ZONE_LEFT:
            return f"{obj.vn_label.capitalize()} ở {zone_vn}, {tier_vn}, hãy xoay nhẹ sang trái."
        if obj.zone == config.ZONE_RIGHT:
            return f"{obj.vn_label.capitalize()} ở {zone_vn}, {tier_vn}, hãy xoay nhẹ sang phải."
        return f"{obj.vn_label.capitalize()} ở {zone_vn}, khoảng cách {tier_vn}, hãy tiến tới chậm."
