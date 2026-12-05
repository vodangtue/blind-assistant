import Foundation

enum SpatialZone: String {
    case left = "LEFT"
    case center = "CENTER"
    case right = "RIGHT"

    var vnFull: String {
        switch self {
        case .left: return "bên trái"
        case .center: return "phía trước"
        case .right: return "bên phải"
        }
    }

    var vnShort: String {
        switch self {
        case .left: return "Trái"
        case .center: return "Giữa"
        case .right: return "Phải"
        }
    }
}

enum DistanceTier: String {
    case critical = "CRITICAL"
    case near = "NEAR"
    case far = "FAR"

    var priority: Int {
        switch self {
        case .critical: return 3
        case .near: return 2
        case .far: return 1
        }
    }

    var vnLabel: String {
        switch self {
        case .critical: return "rất gần"
        case .near: return "gần"
        case .far: return "xa"
        }
    }
}

enum AppConfig {
    // 3-zone boundaries
    static let zoneLeftEnd: CGFloat = 1.0 / 3.0
    static let zoneCenterEnd: CGFloat = 2.0 / 3.0

    // Real metric distance thresholds (meters) from iPhone 12 Pro LiDAR
    static let criticalMeters: Float = 1.5
    static let nearMeters: Float = 3.0

    // Geometric fallback thresholds (if running on non-LiDAR iPhone)
    static let fallbackAreaCritical: CGFloat = 0.22
    static let fallbackAreaNear: CGFloat = 0.08

    // Anti-spam cooldowns (seconds)
    static let objectCooldownSec: TimeInterval = 3.5
    static let globalWarningCooldownSec: TimeInterval = 1.3
    static let safetyInterruptCooldownSec: TimeInterval = 2.0

    // Radar settings
    static let radarBeepMinSec: TimeInterval = 0.16
    static let radarBeepMaxSec: TimeInterval = 1.15
    static let radarVoiceCooldownSec: TimeInterval = 3.0
    static let radarMissingCooldownSec: TimeInterval = 5.0

    // Detection confidence
    static let minConfidence: Float = 0.42

    // Gemini online settings
    static let geminiModel = "gemini-2.5-flash"
    static let geminiFallbackModel = "gemini-2.0-flash"
    static let maxMemoryTurns = 10

    static var geminiApiKey: String {
        let raw = (Bundle.main.object(forInfoDictionaryKey: "GEMINI_API_KEY") as? String ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        if raw.isEmpty || raw == "$(GEMINI_API_KEY)" || raw == "your_key_here" {
            return ""
        }
        return raw
    }

    static let agentSystemPrompt =
        "Bạn là trợ lý thị giác AI đồng hành cùng người khiếm thị trong môi trường trong nhà. " +
        "Hãy luôn trả lời bằng tiếng Việt tự nhiên, ấm áp, gần gũi và dễ hiểu. " +
        "Mỗi câu trả lời PHẢI ngắn gọn tối đa 2 đến 3 câu để đọc thành tiếng qua loa. " +
        "TUYỆT ĐỐI KHÔNG dùng ký tự Markdown, dấu sao, gạch đầu dòng, tiêu đề hay ký hiệu đặc biệt. " +
        "Khi người dùng hỏi về những gì đang ở trước mặt, đọc chữ, xem hạn sử dụng, kiểm tra bếp hay mô tả phòng, " +
        "hãy gọi công cụ analyze_camera_view. " +
        "Khi người dùng muốn tìm một đồ vật cụ thể như ly nước, điện thoại, ghế, chai nước hay muốn tắt tìm đồ, " +
        "hãy gọi công cụ set_edge_target với tên đồ vật (hoặc chuỗi rỗng để tắt). " +
        "Khi người dùng hỏi thông tin thời sự, thời tiết hoặc tra cứu thông tin thuốc, hãy gọi công cụ google_search."

    static let obstacleClasses: Set<String> = [
        "person", "bicycle", "chair", "couch", "potted plant", "bed",
        "dining table", "toilet", "tv", "refrigerator", "oven", "sink",
        "suitcase", "backpack", "bench", "dog", "cat", "umbrella",
        "handbag", "fire hydrant", "stop sign"
    ]

    static let cocoToVn: [String: String] = [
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
        "toothbrush": "bàn chải đánh răng"
    ]

    static let vnSynonyms: [String: String] = [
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
        "màn hình": "tv"
    ]

    static func vnLabel(for cocoClass: String) -> String {
        let key = cocoClass.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
        return cocoToVn[key] ?? cocoClass
    }

    static func resolveTargetClass(_ query: String) -> String {
        let cleaned = query.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
        if cleaned.isEmpty { return "" }
        if cocoToVn[cleaned] != nil { return cleaned }

        var reverseMap = vnSynonyms
        for (en, vn) in cocoToVn {
            reverseMap[vn.lowercased()] = en
        }
        if let exact = reverseMap[cleaned] { return exact }

        let sorted = reverseMap.sorted { $0.key.count > $1.key.count }
        for (alias, cocoCls) in sorted {
            if cleaned.contains(alias) { return cocoCls }
        }
        return cleaned
    }
}
