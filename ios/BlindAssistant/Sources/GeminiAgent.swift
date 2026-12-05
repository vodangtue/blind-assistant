import Foundation

final class GeminiAgent {
    private let getFrameJPEG: () -> Data?
    private let setRadarTarget: (String) -> String

    private var history: [(role: String, text: String)] = []
    private let lock = NSLock()

    init(getFrameJPEG: @escaping () -> Data?, setRadarTarget: @escaping (String) -> String) {
        self.getFrameJPEG = getFrameJPEG
        self.setRadarTarget = setRadarTarget
    }

    func ask(_ userText: String) async -> String {
        let prompt = userText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !prompt.isEmpty else { return "" }

        let apiKey = AppConfig.geminiApiKey
        if apiKey.isEmpty {
            if let local = tryOfflineCommand(prompt) { return local }
            return "Chưa cấu hình khóa Gemini API. Tuy nhiên bạn vẫn có thể nói tìm ly nước, tìm điện thoại hoặc tắt radar ngay cả khi ngoại tuyến."
        }

        do {
            let reply = try await callGeminiWithTools(prompt: prompt, apiKey: apiKey)
            pushHistory(role: "user", text: prompt)
            pushHistory(role: "model", text: reply)
            return reply
        } catch {
            print("[GeminiAgent] Online error: \(error)")
            if let local = tryOfflineCommand(prompt) { return local }
            return "Xin lỗi, kết nối mạng đang gián đoạn. Hệ thống cảnh báo vật cản bằng LiDAR ngoại tuyến vẫn đang bảo vệ bạn."
        }
    }

    private func tryOfflineCommand(_ prompt: String) -> String? {
        let lower = prompt.lowercased()
        if lower.contains("tắt radar") || lower.contains("dừng tìm") || lower.contains("ngừng tìm") || lower.contains("hủy tìm") {
            _ = setRadarTarget("")
            return "Đã tắt chế độ Radar tìm đồ vật."
        }
        let triggers = ["tìm giúp tôi ", "tìm cho tôi ", "tìm cái ", "tìm chiếc ", "tìm "]
        for prefix in triggers {
            if let range = lower.range(of: prefix) {
                let query = String(lower[range.upperBound...])
                    .replacingOccurrences(of: "?", with: "")
                    .replacingOccurrences(of: ".", with: "")
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                if !query.isEmpty {
                    let canonical = setRadarTarget(query)
                    let vn = AppConfig.vnLabel(for: canonical)
                    return "Đã bật chế độ Radar tìm \(vn). Hãy xoay điện thoại chậm xung quanh để nghe tín hiệu dẫn đường."
                }
            }
        }
        return nil
    }

    private func pushHistory(role: String, text: String) {
        lock.lock()
        history.append((role, text))
        let limit = AppConfig.maxMemoryTurns * 2
        if history.count > limit {
            history.removeFirst(history.count - limit)
        }
        lock.unlock()
    }

    private func snapshotHistory() -> [[String: Any]] {
        lock.lock()
        defer { lock.unlock() }
        return history.map { ["role": $0.role, "parts": [["text": $0.text]]] }
    }

    private func callGeminiWithTools(prompt: String, apiKey: String) async throws -> String {
        var contents = snapshotHistory()
        contents.append(["role": "user", "parts": [["text": prompt]]])

        let tools: [[String: Any]] = [[
            "functionDeclarations": [
                [
                    "name": "analyze_camera_view",
                    "description": "Chụp 1 khung hình từ camera và mô tả hoặc trả lời câu hỏi về khung cảnh trước mặt (đọc hạn sử dụng, kiểm tra bếp, mô tả phòng).",
                    "parameters": [
                        "type": "OBJECT",
                        "properties": ["question": ["type": "STRING", "description": "Câu hỏi cần quan sát."]],
                        "required": ["question"]
                    ]
                ],
                [
                    "name": "set_edge_target",
                    "description": "Bật chế độ Radar tìm đồ vật cụ thể bằng tiếng Việt hoặc tiếng Anh (ly nước, điện thoại, ghế, chai nước). Truyền chuỗi rỗng để tắt.",
                    "parameters": [
                        "type": "OBJECT",
                        "properties": ["object_name": ["type": "STRING", "description": "Tên đồ vật hoặc chuỗi rỗng để tắt."]],
                        "required": ["object_name"]
                    ]
                ],
                [
                    "name": "google_search",
                    "description": "Tra cứu thông tin trực tuyến qua Google Search cho thời tiết, tin tức, hoặc thông tin thuốc.",
                    "parameters": [
                        "type": "OBJECT",
                        "properties": ["query": ["type": "STRING", "description": "Nội dung cần tra cứu."]],
                        "required": ["query"]
                    ]
                ]
            ]
        ]]

        let payload: [String: Any] = [
            "systemInstruction": ["parts": [["text": AppConfig.agentSystemPrompt]]],
            "contents": contents,
            "tools": tools,
            "generationConfig": ["temperature": 0.5]
        ]

        let data = try await postGeminiWithFallback(payload: payload, apiKey: apiKey)
        let parts = extractParts(from: data)

        guard let fnPart = parts.first(where: { $0["functionCall"] != nil }),
              let fnCall = fnPart["functionCall"] as? [String: Any],
              let name = fnCall["name"] as? String else {
            let text = parts.compactMap { $0["text"] as? String }.joined(separator: " ")
            return sanitizeForTTS(text.isEmpty ? "Tôi đã nghe rõ, bạn có thể nói thêm để tôi hỗ trợ nhé." : text)
        }

        let args = fnCall["args"] as? [String: Any] ?? [:]
        let toolOutput: String

        switch name {
        case "analyze_camera_view":
            let q = (args["question"] as? String) ?? prompt
            toolOutput = try await runVisionTool(question: q, apiKey: apiKey)
        case "set_edge_target":
            let obj = (args["object_name"] as? String) ?? ""
            toolOutput = runRadarTool(objectName: obj)
        case "google_search":
            let q = (args["query"] as? String) ?? prompt
            toolOutput = try await runSearchTool(query: q, apiKey: apiKey)
        default:
            toolOutput = "Công cụ không được hỗ trợ."
        }

        var followContents = contents
        followContents.append(["role": "model", "parts": [fnPart]])
        followContents.append([
            "role": "user",
            "parts": [[
                "functionResponse": [
                    "name": name,
                    "response": ["result": toolOutput]
                ]
            ]]
        ])

        let followPayload: [String: Any] = [
            "systemInstruction": ["parts": [["text": AppConfig.agentSystemPrompt]]],
            "contents": followContents,
            "generationConfig": ["temperature": 0.4]
        ]

        let followData = try await postGeminiWithFallback(payload: followPayload, apiKey: apiKey)
        let finalParts = extractParts(from: followData)
        let finalText = finalParts.compactMap { $0["text"] as? String }.joined(separator: " ")
        return sanitizeForTTS(finalText.isEmpty ? toolOutput : finalText)
    }

    private func runVisionTool(question: String, apiKey: String) async throws -> String {
        guard let jpegData = getFrameJPEG() else {
            return "Hiện tại camera chưa có hình ảnh để quan sát."
        }
        let b64 = jpegData.base64EncodedString()
        let payload: [String: Any] = [
            "contents": [[
                "role": "user",
                "parts": [
                    ["inlineData": ["mimeType": "image/jpeg", "data": b64]],
                    ["text": "Bạn đang mô tả ảnh camera cho người khiếm thị trong nhà. Trả lời ngắn gọn tối đa 2 đến 3 câu tiếng Việt tự nhiên, không Markdown. Câu hỏi: \(question)"]
                ]
            ]],
            "generationConfig": ["temperature": 0.3]
        ]
        let data = try await postGeminiWithFallback(payload: payload, apiKey: apiKey)
        let text = extractParts(from: data).compactMap { $0["text"] as? String }.joined(separator: " ")
        return sanitizeForTTS(text.isEmpty ? "Tôi chưa nhìn rõ khung cảnh trước mặt." : text)
    }

    private func runRadarTool(objectName: String) -> String {
        let raw = objectName.trimmingCharacters(in: .whitespacesAndNewlines)
        if raw.isEmpty || ["none", "null", "stop", "dừng", "tắt", "hủy"].contains(raw.lowercased()) {
            _ = setRadarTarget("")
            return "Đã tắt chế độ Radar tìm đồ vật."
        }
        let canonical = setRadarTarget(raw)
        let vn = AppConfig.vnLabel(for: canonical)
        return "Đã bật chế độ Radar tìm \(vn). Hãy xoay điện thoại chậm xung quanh để nghe tín hiệu dẫn đường."
    }

    private func runSearchTool(query: String, apiKey: String) async throws -> String {
        let payload: [String: Any] = [
            "contents": [[
                "role": "user",
                "parts": [["text": "Trả lời ngắn gọn tối đa 2 đến 3 câu tiếng Việt tự nhiên để đọc thành tiếng, không Markdown: \(query)"]]
            ]],
            "tools": [["google_search": [:]]],
            "generationConfig": ["temperature": 0.3]
        ]
        let data = try await postGeminiWithFallback(payload: payload, apiKey: apiKey)
        let text = extractParts(from: data).compactMap { $0["text"] as? String }.joined(separator: " ")
        return sanitizeForTTS(text.isEmpty ? "Tôi chưa tìm thấy thông tin phù hợp." : text)
    }

    private func postGeminiWithFallback(payload: [String: Any], apiKey: String) async throws -> [String: Any] {
        do {
            return try await postGemini(model: AppConfig.geminiModel, payload: payload, apiKey: apiKey)
        } catch {
            return try await postGemini(model: AppConfig.geminiFallbackModel, payload: payload, apiKey: apiKey)
        }
    }

    private func postGemini(model: String, payload: [String: Any], apiKey: String) async throws -> [String: Any] {
        let encodedModel = model.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? model
        let encodedKey = apiKey.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed) ?? apiKey
        guard let url = URL(string: "https://generativelanguage.googleapis.com/v1beta/models/\(encodedModel):generateContent?key=\(encodedKey)") else {
            throw URLError(.badURL)
        }

        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.timeoutInterval = 20
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = try JSONSerialization.data(withJSONObject: payload)

        let (data, resp) = try await URLSession.shared.data(for: req)
        if let http = resp as? HTTPURLResponse, !(200...299).contains(http.statusCode) {
            throw URLError(.badServerResponse)
        }
        return (try JSONSerialization.jsonObject(with: data) as? [String: Any]) ?? [:]
    }

    private func extractParts(from json: [String: Any]) -> [[String: Any]] {
        guard let candidates = json["candidates"] as? [[String: Any]],
              let first = candidates.first,
              let content = first["content"] as? [String: Any],
              let parts = content["parts"] as? [[String: Any]] else {
            return []
        }
        return parts
    }

    private func sanitizeForTTS(_ text: String) -> String {
        let stripped = text
            .replacingOccurrences(of: "*", with: "")
            .replacingOccurrences(of: "_", with: "")
            .replacingOccurrences(of: "`", with: "")
            .replacingOccurrences(of: "#", with: "")
        return stripped
            .components(separatedBy: .whitespacesAndNewlines)
            .filter { !$0.isEmpty }
            .joined(separator: " ")
    }
}
