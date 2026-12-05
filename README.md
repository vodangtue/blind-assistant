# Indoor AI Visual Assistant (Dual-Loop Architecture)

Trợ lý thị giác AI cho người khiếm thị trong nhà gồm 3 phiên bản trong cùng một dự án:
1. **iOS Native App (`ios/`)** — Chạy **YOLO11n Core ML trên Apple Neural Engine (ANE)** + **cảm biến LiDAR (`ARKit sceneDepth`)** trên iPhone 12 Pro (60 FPS đo mét thật), giao diện **100% camera toàn màn hình không nút bấm**, tương tác hoàn toàn bằng giọng nói & Taptic Engine, tự động build file `.ipa` qua GitHub Actions.
2. **Offline-First Web App (`web/` + `serve_web.py`)** — Chạy trực tiếp trên trình duyệt điện thoại qua HTTPS tunnel.
3. **Python Desktop PoC (`main.py`)** — Bản desktop YOLO11n + Depth Anything V2 Small + OpenCV HUD cho báo cáo KHKT.

---

## Cài App iOS vào iPhone 12 Pro từ Windows (Miễn phí, không cần Mac)

### Bước 1: Thêm `GEMINI_API_KEY` vào GitHub Secret (tùy chọn cho Loop 2 online)
- Vào repo GitHub → **Settings** → **Secrets and variables** → **Actions** → **New repository secret**.
- Name: `GEMINI_API_KEY`, Value: khóa Gemini API của bạn.
- *(Nếu bỏ qua, Loop 1 LiDAR + YOLO11n + Radar tìm đồ vật vẫn chạy 100% offline bình thường.)*

### Bước 2: Tải file `.ipa` từ GitHub Actions
- Vào tab **Actions** trên GitHub → chọn workflow **Build iOS App (.ipa)** → đợi ~3 phút build xong trên macOS runner.
- Kéo xuống mục **Artifacts** và tải về **`BlindAssistant-iOS-ipa`** → giải nén lấy file `BlindAssistant-iOS.ipa`.

### Bước 3: Cài vào iPhone 12 Pro bằng Sideloadly (Windows)
1. Tải và cài **Sideloadly** (Windows) + iTunes (bản từ website Apple, không phải Microsoft Store).
2. Cắm cáp iPhone 12 Pro vào máy Windows, chọn **Tin cậy máy tính này**.
3. Kéo thả file `BlindAssistant-iOS.ipa` vào Sideloadly → nhập Apple ID thường → bấm **Start**.
4. Trên iPhone: vào **Cài đặt → Cài đặt chung → Quản lý VPN & Thiết bị** → Tin cậy Apple ID của bạn → mở app **BlindAssist AI**!
