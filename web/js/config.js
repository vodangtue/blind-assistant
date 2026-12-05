/**
 * Central configuration for the Browser-based Dual-Loop AI Visual Assistant.
 */

export const ZONE_LEFT = "LEFT";
export const ZONE_CENTER = "CENTER";
export const ZONE_RIGHT = "RIGHT";

export const ZONE_LEFT_END = 1 / 3;
export const ZONE_CENTER_END = 2 / 3;

export const ZONE_LABELS_VN = {
  [ZONE_LEFT]: "bên trái",
  [ZONE_CENTER]: "phía trước",
  [ZONE_RIGHT]: "bên phải",
};

export const ZONE_SHORT_VN = {
  [ZONE_LEFT]: "Trái",
  [ZONE_CENTER]: "Giữa",
  [ZONE_RIGHT]: "Phải",
};

export const TIER_CRITICAL = "CRITICAL";
export const TIER_NEAR = "NEAR";
export const TIER_FAR = "FAR";

export const TIER_PRIORITY = {
  [TIER_CRITICAL]: 3,
  [TIER_NEAR]: 2,
  [TIER_FAR]: 1,
};

export const TIER_LABELS_VN = {
  [TIER_CRITICAL]: "rất gần",
  [TIER_NEAR]: "gần",
  [TIER_FAR]: "xa",
};

// Depth Anything V2 Small (Local Browser ONNX via Transformers.js)
export const DEPTH_MODEL_ID = "onnx-community/depth-anything-v2-small";
export const DEPTH_INTERVAL_FRAMES = 4;
export const DEPTH_CRITICAL_THRESHOLD = 0.68;
export const DEPTH_NEAR_THRESHOLD = 0.42;
export const DEPTH_BBOX_PERCENTILE = 75;

// Geometric proximity fallback thresholds when depth model is still loading
export const AREA_CRITICAL = 0.22;
export const BOTTOM_CRITICAL = 0.85;
export const AREA_NEAR = 0.08;
export const BOTTOM_NEAR = 0.65;

// Anti-spam cooldowns (milliseconds)
export const OBJECT_COOLDOWN_MS = 3500;
export const GLOBAL_WARNING_COOLDOWN_MS = 1400;
export const SAFETY_INTERRUPT_COOLDOWN_MS = 2200;

// Radar (Object Finder) settings
export const RADAR_BEEP_MIN_MS = 180;
export const RADAR_BEEP_MAX_MS = 1150;
export const RADAR_VOICE_COOLDOWN_MS = 3200;
export const RADAR_MISSING_COOLDOWN_MS = 5000;

export const DETECTION_MIN_SCORE = 0.45;
export const AGENT_MEMORY_MAX_TURNS = 10;

export const OBSTACLE_CLASSES = new Set([
  "person", "bicycle", "chair", "couch", "potted plant", "bed",
  "dining table", "toilet", "tv", "refrigerator", "oven", "sink",
  "suitcase", "backpack", "bench", "dog", "cat", "umbrella",
  "handbag", "fire hydrant", "stop sign",
]);

export const COCO_TO_VN = {
  person: "người",
  bicycle: "xe đạp",
  car: "ô tô",
  motorcycle: "xe máy",
  bench: "ghế dài",
  bird: "chim",
  cat: "mèo",
  dog: "chó",
  backpack: "ba lô",
  umbrella: "ô dù",
  handbag: "túi xách",
  tie: "cà vạt",
  suitcase: "va li",
  "sports ball": "quả bóng",
  bottle: "chai nước",
  "wine glass": "ly thủy tinh",
  cup: "ly nước",
  fork: "nĩa",
  knife: "dao",
  spoon: "thìa",
  bowl: "bát",
  banana: "chuối",
  apple: "táo",
  sandwich: "bánh mì kẹp",
  orange: "cam",
  cake: "bánh ngọt",
  chair: "ghế",
  couch: "ghế sofa",
  "potted plant": "chậu cây",
  bed: "giường",
  "dining table": "bàn",
  toilet: "bồn cầu",
  tv: "ti vi",
  laptop: "máy tính xách tay",
  mouse: "chuột máy tính",
  remote: "điều khiển",
  keyboard: "bàn phím",
  "cell phone": "điện thoại",
  microwave: "lò vi sóng",
  oven: "lò nướng",
  toaster: "máy nướng bánh",
  sink: "bồn rửa",
  refrigerator: "tủ lạnh",
  book: "quyển sách",
  clock: "đồng hồ",
  vase: "lọ hoa",
  scissors: "kéo",
  "teddy bear": "gấu bông",
  "hair drier": "máy sấy tóc",
  toothbrush: "bàn chải đánh răng",
};

const VN_SYNONYMS = {
  "cốc": "cup",
  "cốc nước": "cup",
  "ly": "cup",
  "tách": "cup",
  "chai": "bottle",
  "bình nước": "bottle",
  "điện thoại di động": "cell phone",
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
};

export const VN_TO_COCO = {
  ...Object.fromEntries(Object.entries(COCO_TO_VN).map(([en, vn]) => [vn.toLowerCase(), en])),
  ...VN_SYNONYMS,
};

export function cocoToVn(label) {
  const key = (label || "").toLowerCase().trim();
  return COCO_TO_VN[key] || label;
}

export function resolveTargetClass(query) {
  const cleaned = (query || "").toLowerCase().trim();
  if (!cleaned) return "";
  if (COCO_TO_VN[cleaned]) return cleaned;
  if (VN_TO_COCO[cleaned]) return VN_TO_COCO[cleaned];

  const sortedAliases = Object.entries(VN_TO_COCO).sort((a, b) => b[0].length - a[0].length);
  for (const [alias, cocoCls] of sortedAliases) {
    if (cleaned.includes(alias)) return cocoCls;
  }
  return cleaned;
}

export const AGENT_SYSTEM_PROMPT =
  "Bạn là trợ lý thị giác AI đồng hành cùng người khiếm thị trong môi trường trong nhà. " +
  "Hãy luôn trả lời bằng tiếng Việt tự nhiên, ấm áp, gần gũi và dễ hiểu. " +
  "Mỗi câu trả lời PHẢI ngắn gọn tối đa 2 đến 3 câu để đọc thành tiếng qua loa. " +
  "TUYỆT ĐỐI KHÔNG dùng ký tự Markdown, dấu sao, gạch đầu dòng, tiêu đề hay ký hiệu đặc biệt. " +
  "Khi người dùng hỏi về những gì đang ở trước mặt, đọc chữ, xem hạn sử dụng, kiểm tra bếp hay mô tả căn phòng, " +
  "hãy gọi công cụ analyze_camera_view. " +
  "Khi người dùng muốn tìm một đồ vật cụ thể như ly nước, điện thoại, ghế, chai nước hay muốn dừng tìm đồ vật, " +
  "hãy gọi công cụ set_edge_target với tên đồ vật (hoặc chuỗi rỗng để dừng). " +
  "Khi người dùng hỏi thông tin thời sự, thời tiết hoặc tra cứu thông tin thuốc, hãy gọi công cụ google_search. " +
  "Nếu người dùng chỉ muốn trò chuyện tâm sự, hãy trả lời trực tiếp thật ấm áp mà không cần gọi công cụ.";

export const AGENT_STATUS = {
  IDLE: "Idle",
  LISTENING: "Listening",
  THINKING: "Thinking",
  SPEAKING: "Speaking",
  SAFETY_INTERRUPT: "SAFETY INTERRUPT!",
  OFFLINE: "Offline (Loop 1 Active)",
};
