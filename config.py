"""Central configuration for the Indoor AI Visual Assistant (Dual-Loop PoC).

All thresholds, zone boundaries, cooldowns, model identifiers, prompts, and
bilingual COCO <-> Vietnamese class mappings live here to avoid hardcoding.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


# ---------------------------------------------------------------------------
# Camera & Video Settings
# ---------------------------------------------------------------------------
_raw_cam = os.getenv("CAMERA_SOURCE", "0").strip()
CAMERA_SOURCE: int | str = int(_raw_cam) if _raw_cam.isdigit() else _raw_cam
FRAME_WIDTH: int = 1280
FRAME_HEIGHT: int = 720
CAMERA_TARGET_FPS: int = 30

# ---------------------------------------------------------------------------
# Edge Vision Models (Loop 1)
# ---------------------------------------------------------------------------
YOLO_MODEL_PATH: str = os.getenv("YOLO_MODEL_PATH", "yolo11n.pt")
YOLO_CONF_THRESHOLD: float = 0.40
YOLO_IOU_THRESHOLD: float = 0.45

USE_DEPTH_MODEL: bool = _env_bool("USE_DEPTH_MODEL", True)
DEPTH_MODEL_ID: str = os.getenv(
    "DEPTH_MODEL_ID", "depth-anything/Depth-Anything-V2-Small-hf"
)
DEPTH_INTERVAL_FRAMES: int = 4  # Run depth every 3-5 frames; cache in between
INFERENCE_DEVICE: str = os.getenv("INFERENCE_DEVICE", "auto")  # auto | cuda | cpu

# ---------------------------------------------------------------------------
# Spatial Zones & Distance Estimation
# ---------------------------------------------------------------------------
ZONE_LEFT = "LEFT"
ZONE_CENTER = "CENTER"
ZONE_RIGHT = "RIGHT"

ZONE_LEFT_END: float = 1.0 / 3.0    # 0% - 33.3%
ZONE_CENTER_END: float = 2.0 / 3.0  # 33.3% - 66.7%

ZONE_LABELS_VN: dict[str, str] = {
    ZONE_LEFT: "bên trái",
    ZONE_CENTER: "phía trước",
    ZONE_RIGHT: "bên phải",
}

ZONE_SHORT_VN: dict[str, str] = {
    ZONE_LEFT: "Trái",
    ZONE_CENTER: "Giữa",
    ZONE_RIGHT: "Phải",
}

TIER_CRITICAL = "CRITICAL"  # < 1.5m
TIER_NEAR = "NEAR"          # 1.5m - 3.0m
TIER_FAR = "FAR"            # > 3.0m

TIER_PRIORITY: dict[str, int] = {
    TIER_CRITICAL: 3,
    TIER_NEAR: 2,
    TIER_FAR: 1,
}

TIER_LABELS_VN: dict[str, str] = {
    TIER_CRITICAL: "rất gần",
    TIER_NEAR: "gần",
    TIER_FAR: "xa",
}

# Depth Anything V2 produces normalized inverse depth in [0.0, 1.0]
# where higher values mean closer to the camera.
DEPTH_CRITICAL_THRESHOLD: float = 0.68
DEPTH_NEAR_THRESHOLD: float = 0.42
DEPTH_BBOX_PERCENTILE: float = 75.0  # Robust proximity estimate inside bbox

# Fallback geometric heuristics when Depth model is disabled/unavailable
FALLBACK_AREA_CRITICAL: float = 0.22
FALLBACK_BOTTOM_CRITICAL: float = 0.85
FALLBACK_AREA_NEAR: float = 0.08
FALLBACK_BOTTOM_NEAR: float = 0.65

# ---------------------------------------------------------------------------
# Anti-Spam Filter & Radar (Object Finder)
# ---------------------------------------------------------------------------
OBJECT_COOLDOWN_SEC: float = 3.5          # Per-(class, zone) cooldown
GLOBAL_WARNING_COOLDOWN_SEC: float = 1.2  # Minimum gap between non-critical warnings
SAFETY_INTERRUPT_COOLDOWN_SEC: float = 2.0

RADAR_BEEP_MIN_INTERVAL_SEC: float = 0.18  # Fast beep when CENTER + CRITICAL
RADAR_BEEP_MAX_INTERVAL_SEC: float = 1.15  # Slow beep when FAR / side
RADAR_VOICE_COOLDOWN_SEC: float = 3.2      # Spoken directional guidance interval
RADAR_MISSING_COOLDOWN_SEC: float = 5.0    # Remind user if target not in view

# Classes that count as physical obstacles in indoor safety warnings
OBSTACLE_CLASSES: set[str] = {
    "person", "bicycle", "chair", "couch", "potted plant", "bed",
    "dining table", "toilet", "tv", "refrigerator", "oven", "sink",
    "suitcase", "backpack", "bench", "dog", "cat", "umbrella",
    "handbag", "fire hydrant", "stop sign", "stairs", "door",
}

# ---------------------------------------------------------------------------
# COCO <-> Vietnamese Label Mappings
# ---------------------------------------------------------------------------
COCO_TO_VN: dict[str, str] = {
    "person": "người",
    "bicycle": "xe đạp",
    "car": "ô tô",
    "motorcycle": "xe máy",
    "bench": "ghế dài",
    "bird": "chim",
    "cat": "mèo",
    "dog": "chó",
    "backpack": "ba lô",
    "umbrella": "ô dù",
    "handbag": "túi xách",
    "tie": "cà vạt",
    "suitcase": "va li",
    "sports ball": "quả bóng",
    "bottle": "chai nước",
    "wine glass": "ly thủy tinh",
    "cup": "ly nước",
    "fork": "nĩa",
    "knife": "dao",
    "spoon": "thìa",
    "bowl": "bát",
    "banana": "chuối",
    "apple": "táo",
    "sandwich": "bánh mì kẹp",
    "orange": "cam",
    "cake": "bánh ngọt",
    "chair": "ghế",
    "couch": "ghế sofa",
    "potted plant": "chậu cây",
    "bed": "giường",
    "dining table": "bàn",
    "toilet": "bồn cầu",
    "tv": "ti vi",
    "laptop": "máy tính xách tay",
    "mouse": "chuột máy tính",
    "remote": "điều khiển",
    "keyboard": "bàn phím",
    "cell phone": "điện thoại",
    "microwave": "lò vi sóng",
    "oven": "lò nướng",
    "toaster": "máy nướng bánh",
    "sink": "bồn rửa",
    "refrigerator": "tủ lạnh",
    "book": "quyển sách",
    "clock": "đồng hồ",
    "vase": "lọ hoa",
    "scissors": "kéo",
    "teddy bear": "gấu bông",
    "hair drier": "máy sấy tóc",
    "toothbrush": "bàn chải đánh răng",
    # Future fine-tuned indoor classes
    "stairs": "cầu thang",
    "door": "cửa",
    "keys": "chìa khóa",
    "medicine box": "hộp thuốc",
}

# Vietnamese aliases -> canonical COCO/custom class label (lowercased)
VN_TO_COCO: dict[str, str] = {
    # Direct reverse map
    **{vn.lower(): en for en, vn in COCO_TO_VN.items()},
    # Common Vietnamese synonyms
    "cốc": "cup",
    "cốc nước": "cup",
    "ly": "cup",
    "tách": "cup",
    "chai": "bottle",
    "bình nước": "bottle",
    "điện thoại di động": "cell phone",
    "dế": "cell phone",
    "smartphone": "cell phone",
    "laptop": "laptop",
    "máy tính": "laptop",
    "ghế ngồi": "chair",
    "sofa": "couch",
    "bàn ăn": "dining table",
    "bàn học": "dining table",
    "bàn làm việc": "dining table",
    "sách": "book",
    "vở": "book",
    "túi": "handbag",
    "cặp": "backpack",
    "balo": "backpack",
    "vali": "suitcase",
    "điều khiển tivi": "remote",
    "remote": "remote",
    "chén": "bowl",
    "tô": "bowl",
    "muỗng": "spoon",
    "cây": "potted plant",
    "cây cảnh": "potted plant",
    "tivi": "tv",
    "màn hình": "tv",
    "người": "person",
    "chìa khóa": "keys",
    "thuốc": "medicine box",
    "hộp thuốc": "medicine box",
    "cửa ra vào": "door",
    "cầu thang": "stairs",
}


def coco_to_vn(label: str) -> str:
    """Return Vietnamese display name for a COCO/custom class label."""
    return COCO_TO_VN.get(label.lower().strip(), label)


def resolve_target_class(query: str) -> str:
    """Map a Vietnamese or English object name to a canonical COCO/custom class."""
    cleaned = query.strip().lower()
    if not cleaned:
        return ""
    if cleaned in COCO_TO_VN:
        return cleaned
    if cleaned in VN_TO_COCO:
        return VN_TO_COCO[cleaned]
    # Substring fallback for phrases like "cái ly nước của tôi"
    for vn_alias, coco_cls in sorted(
        VN_TO_COCO.items(), key=lambda kv: len(kv[0]), reverse=True
    ):
        if vn_alias in cleaned:
            return coco_cls
    return cleaned


# ---------------------------------------------------------------------------
# Audio, TTS & STT Settings
# ---------------------------------------------------------------------------
TTS_VOICE: str = os.getenv("TTS_VOICE", "vi-VN-HoaiMyNeural")
TTS_RATE: str = os.getenv("TTS_RATE", "+8%")
TTS_SAFETY_RATE: str = os.getenv("TTS_SAFETY_RATE", "+18%")

STT_LANGUAGE: str = "vi-VN"
STT_TIMEOUT_SEC: float = 5.0
STT_PHRASE_LIMIT_SEC: float = 10.0

# ---------------------------------------------------------------------------
# Loop 2: Gemini Conversational AI Agent
# ---------------------------------------------------------------------------
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
GEMINI_FALLBACK_MODEL: str = "gemini-2.0-flash"
AGENT_MEMORY_MAX_TURNS: int = 10  # Sliding window (8-10 turns)

AGENT_SYSTEM_PROMPT: str = (
    "Bạn là trợ lý thị giác AI đồng hành cùng người khiếm thị trong môi trường trong nhà. "
    "Hãy luôn trả lời bằng tiếng Việt tự nhiên, ấm áp, gần gũi và dễ hiểu. "
    "Mỗi câu trả lời PHẢI ngắn gọn tối đa 2 đến 3 câu để đọc thành tiếng qua loa. "
    "TUYỆT ĐỐI KHÔNG dùng ký tự Markdown, dấu sao, gạch đầu dòng, tiêu đề hay ký hiệu đặc biệt. "
    "Khi người dùng hỏi về những gì đang ở trước mặt, đọc chữ, xem hạn sử dụng, kiểm tra bếp hay mô tả căn phòng, "
    "hãy gọi công cụ analyze_camera_view. "
    "Khi người dùng muốn tìm một đồ vật cụ thể như ly nước, điện thoại, ghế, chai nước hay muốn dừng tìm đồ vật, "
    "hãy gọi công cụ set_edge_target với tên đồ vật (hoặc chuỗi rỗng để dừng). "
    "Khi người dùng hỏi thông tin thời sự, thời tiết hoặc tra cứu thông tin thuốc, hãy tận dụng tìm kiếm Google nếu khả dụng. "
    "Nếu người dùng chỉ muốn trò chuyện tâm sự, hãy trả lời trực tiếp thật ấm áp mà không cần gọi công cụ."
)

# ---------------------------------------------------------------------------
# Visualizer / Demo HUD Settings
# ---------------------------------------------------------------------------
WINDOW_TITLE: str = "Indoor AI Visual Assistant - Dual-Loop PoC (KHKT)"

# BGR colors for OpenCV
COLOR_CRITICAL = (40, 40, 235)      # Red
COLOR_NEAR = (0, 165, 255)          # Orange / Amber
COLOR_FAR = (70, 200, 90)           # Green
COLOR_RADAR = (255, 220, 0)         # Cyan
COLOR_ZONE_LINE = (220, 220, 220)   # Light gray
COLOR_HUD_BG = (24, 24, 28)         # Dark slate
COLOR_TEXT_LIGHT = (245, 245, 245)
COLOR_INTERRUPT_BG = (20, 20, 200)  # Urgent red banner


@dataclass(frozen=True)
class AgentStatus:
    """Standardized agent states displayed on the HUD."""
    IDLE: str = "Idle"
    LISTENING: str = "Listening"
    THINKING: str = "Thinking"
    SPEAKING: str = "Speaking"
    SAFETY_INTERRUPT: str = "SAFETY INTERRUPT!"
    OFFLINE: str = "Offline (Loop 1 Active)"
