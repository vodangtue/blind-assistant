"""Demo-ready OpenCV HUD visualizer for KHKT screenshots and live monitoring.

Renders:
- 3-zone vertical divider lines (Left / Center / Right)
- Color-coded bounding boxes with [Vietnamese Label | Zone | Distance Tier]
- Radar target reticle when Object Finder mode is active
- Optional Picture-in-Picture Depth Anything V2 heatmap
- Top status HUD (FPS, Edge Mode, Agent status / SAFETY INTERRUPT! banner)
- Bottom subtitle & hotkey legend bar
"""

from __future__ import annotations

import os
from typing import Optional, Tuple

import cv2
import numpy as np

import config
from core.spatial_filter import SpatialAnalysis, TrackedObject

try:
    from PIL import Image, ImageDraw, ImageFont

    _PIL_AVAILABLE = True
except Exception:
    _PIL_AVAILABLE = False


def _load_vn_font(size: int) -> Optional["ImageFont.FreeTypeFont"]:
    if not _PIL_AVAILABLE:
        return None
    candidates = [
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\tahoma.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    try:
        return ImageFont.load_default()
    except Exception:
        return None


class HUDVisualizer:
    """Renders the Dual-Loop status HUD on top of live camera frames."""

    def __init__(self, show_depth_pip: bool = True) -> None:
        self.show_depth_pip = show_depth_pip
        self._font_title = _load_vn_font(20)
        self._font_label = _load_vn_font(16)
        self._font_small = _load_vn_font(14)

    def render(
        self,
        frame_bgr: np.ndarray,
        analysis: SpatialAnalysis,
        depth_map: Optional[np.ndarray] = None,
        agent_status: str = config.AgentStatus.IDLE,
        fps: float = 0.0,
        depth_enabled: bool = False,
        last_spoken: str = "",
        interrupt_active: bool = False,
    ) -> np.ndarray:
        """Draw the complete HUD onto a copy of `frame_bgr`."""
        canvas = frame_bgr.copy()
        h, w = canvas.shape[:2]

        # 1. Draw 3-zone vertical divider lines
        self._draw_zone_guides(canvas, w, h)

        # 2. Draw bounding boxes (OpenCV shapes first, then crisp Unicode text in one PIL pass)
        text_items = []
        for obj in analysis.objects:
            color = self._box_color(obj)
            thickness = 3 if (obj.distance_tier == config.TIER_CRITICAL or obj.is_radar_target) else 2
            x1, y1, x2, y2 = obj.bbox
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

            if obj.is_radar_target:
                self._draw_radar_reticle(canvas, obj.bbox, color)

            zone_vn = config.ZONE_SHORT_VN.get(obj.zone, obj.zone)
            label_text = f"{obj.vn_label.capitalize()} | {zone_vn} | {obj.distance_tier}"
            if obj.is_radar_target:
                label_text = f"[RADAR] {label_text}"

            # Label pill background
            pill_h = 26
            pill_w = min(w - x1, max(160, len(label_text) * 9 + 18))
            py1 = max(56, y1 - pill_h)
            py2 = py1 + pill_h
            cv2.rectangle(canvas, (x1, py1), (min(w - 1, x1 + pill_w), py2), color, -1)
            text_color_rgb = (15, 15, 15) if obj.is_radar_target else (255, 255, 255)
            text_items.append((x1 + 6, py1 + 4, label_text, self._font_label, text_color_rgb))

        # 3. Optional Picture-in-Picture Depth Map
        if self.show_depth_pip and depth_map is not None:
            self._draw_depth_pip(canvas, depth_map)

        # 4. Top status bar (semi-transparent)
        top_h = 52
        self._blend_rect(canvas, (0, 0), (w, top_h), config.COLOR_HUD_BG, alpha=0.80)

        # Status badge on top-right
        is_interrupt = interrupt_active or agent_status == config.AgentStatus.SAFETY_INTERRUPT
        badge_color = self._status_color(agent_status, is_interrupt)
        badge_w = 270
        cv2.rectangle(canvas, (w - badge_w - 12, 8), (w - 12, top_h - 8), badge_color, -1)

        # 5. Urgent Safety Interrupt banner across center-top
        if is_interrupt:
            banner_y1, banner_y2 = top_h + 6, top_h + 50
            self._blend_rect(
                canvas, (w // 6, banner_y1), (5 * w // 6, banner_y2), config.COLOR_INTERRUPT_BG, alpha=0.88
            )
            cv2.rectangle(canvas, (w // 6, banner_y1), (5 * w // 6, banner_y2), (255, 255, 255), 2)
            text_items.append((
                w // 6 + 24,
                banner_y1 + 10,
                "SAFETY INTERRUPT! Vật cản rất gần ngay phía trước!",
                self._font_title,
                (255, 255, 255),
            ))

        # 6. Bottom bar (Radar target + last spoken TTS + hotkeys)
        bot_h = 62
        self._blend_rect(canvas, (0, h - bot_h), (w, h), config.COLOR_HUD_BG, alpha=0.82)

        # Collect HUD text items for single PIL render pass
        depth_tag = "DepthV2: ON" if depth_enabled else "DepthV2: OFF (Fallback)"
        header_left = f"Dual-Loop AI Assistant  |  FPS: {fps:4.1f}  |  {depth_tag}"
        text_items.append((14, 14, header_left, self._font_title, (240, 240, 245)))
        text_items.append((w - badge_w, 15, f"Agent: {agent_status}", self._font_label, (255, 255, 255)))

        # Zone headers just below top bar
        x_l = int(w * config.ZONE_LEFT_END)
        x_c = int(w * config.ZONE_CENTER_END)
        text_items.append((12, top_h + 6, "TRÁI (0-33%)", self._font_small, (220, 220, 220)))
        text_items.append((x_l + 12, top_h + 6, "GIỮA (33-66%)", self._font_small, (220, 220, 220)))
        text_items.append((x_c + 12, top_h + 6, "PHẢI (66-100%)", self._font_small, (220, 220, 220)))

        # Bottom line 1: Radar status & last spoken message
        if analysis.radar_target_class:
            vn_t = config.coco_to_vn(analysis.radar_target_class)
            radar_str = f"RADAR ĐANG TÌM: {vn_t.upper()} ({analysis.radar_target_class})"
            text_items.append((14, h - bot_h + 6, radar_str, self._font_label, (0, 235, 255)))
        elif last_spoken:
            preview = last_spoken if len(last_spoken) <= 95 else last_spoken[:92] + "..."
            text_items.append((14, h - bot_h + 6, f"Âm thanh: {preview}", self._font_label, (230, 245, 230)))
        else:
            text_items.append((14, h - bot_h + 6, "Loop 1: Đang quét vật cản ngoại tuyến...", self._font_label, (200, 220, 200)))

        # Bottom line 2: Controls
        controls = "[SPACE] Nói / Hỏi AI   |   [T] Nhập câu hỏi   |   [R] Tắt Radar   |   [D] Bật/Tắt Depth PiP   |   [Q] Thoát"
        text_items.append((14, h - 24, controls, self._font_small, (185, 190, 200)))

        return self._draw_unicode_texts(canvas, text_items)

    # ------------------------------------------------------------------
    # Drawing Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _draw_zone_guides(canvas: np.ndarray, w: int, h: int) -> None:
        x1 = int(w * config.ZONE_LEFT_END)
        x2 = int(w * config.ZONE_CENTER_END)
        for x in (x1, x2):
            for y in range(54, h - 64, 18):
                cv2.line(canvas, (x, y), (x, min(y + 10, h - 64)), config.COLOR_ZONE_LINE, 1, cv2.LINE_AA)

    @staticmethod
    def _draw_radar_reticle(
        canvas: np.ndarray, bbox: Tuple[int, int, int, int], color: Tuple[int, int, int]
    ) -> None:
        x1, y1, x2, y2 = bbox
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        r = max(12, min(x2 - x1, y2 - y1) // 6)
        cv2.circle(canvas, (cx, cy), r, color, 2, cv2.LINE_AA)
        cv2.line(canvas, (cx - r - 6, cy), (cx + r + 6, cy), color, 2)
        cv2.line(canvas, (cx, cy - r - 6), (cx, cy + r + 6), color, 2)

    @staticmethod
    def _draw_depth_pip(canvas: np.ndarray, depth_map: np.ndarray) -> None:
        h, w = canvas.shape[:2]
        pip_w = max(160, w // 5)
        pip_h = max(90, int(pip_w * (h / max(1, w))))

        depth_u8 = np.clip(depth_map * 255.0, 0, 255).astype(np.uint8)
        depth_color = cv2.applyColorMap(depth_u8, cv2.COLORMAP_INFERNO)
        depth_resized = cv2.resize(depth_color, (pip_w, pip_h))

        x2 = w - 12
        y2 = h - 72
        x1 = x2 - pip_w
        y1 = y2 - pip_h
        if x1 > 0 and y1 > 56:
            canvas[y1:y2, x1:x2] = depth_resized
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (240, 240, 240), 1)

    @staticmethod
    def _blend_rect(
        canvas: np.ndarray,
        pt1: Tuple[int, int],
        pt2: Tuple[int, int],
        color: Tuple[int, int, int],
        alpha: float,
    ) -> None:
        x1, y1 = max(0, pt1[0]), max(0, pt1[1])
        x2, y2 = min(canvas.shape[1], pt2[0]), min(canvas.shape[0], pt2[1])
        if x2 <= x1 or y2 <= y1:
            return
        overlay = canvas[y1:y2, x1:x2].copy()
        overlay[:] = color
        cv2.addWeighted(overlay, alpha, canvas[y1:y2, x1:x2], 1.0 - alpha, 0, canvas[y1:y2, x1:x2])

    @staticmethod
    def _box_color(obj: TrackedObject) -> Tuple[int, int, int]:
        if obj.is_radar_target:
            return config.COLOR_RADAR
        if obj.distance_tier == config.TIER_CRITICAL:
            return config.COLOR_CRITICAL
        if obj.distance_tier == config.TIER_NEAR:
            return config.COLOR_NEAR
        return config.COLOR_FAR

    @staticmethod
    def _status_color(status: str, is_interrupt: bool) -> Tuple[int, int, int]:
        if is_interrupt:
            return config.COLOR_CRITICAL
        if status == config.AgentStatus.LISTENING:
            return (180, 110, 20)
        if status == config.AgentStatus.THINKING:
            return (160, 80, 170)
        if status == config.AgentStatus.SPEAKING:
            return (40, 150, 60)
        if status == config.AgentStatus.OFFLINE:
            return (90, 90, 95)
        return (70, 75, 85)

    @staticmethod
    def _draw_unicode_texts(canvas_bgr: np.ndarray, items: list) -> np.ndarray:
        if not items:
            return canvas_bgr
        if _PIL_AVAILABLE:
            rgb = cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            draw = ImageDraw.Draw(pil_img)
            for x, y, text, font, color_rgb in items:
                draw.text((x, y), text, font=font, fill=color_rgb)
            return cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)

        # Fallback if Pillow is unavailable
        for x, y, text, _, color_rgb in items:
            bgr = (color_rgb[2], color_rgb[1], color_rgb[0])
            cv2.putText(
                canvas_bgr,
                text.encode("ascii", "ignore").decode("ascii"),
                (x, y + 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                bgr,
                1,
                cv2.LINE_AA,
            )
        return canvas_bgr
