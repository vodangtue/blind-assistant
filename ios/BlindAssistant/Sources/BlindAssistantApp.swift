import ARKit
import SceneKit
import SwiftUI
import UIKit

@main
struct BlindAssistantApp: App {
    @StateObject private var coordinator = DualLoopCoordinator()

    var body: some Scene {
        WindowGroup {
            CameraOnlyView(coordinator: coordinator)
                .ignoresSafeArea()
                .statusBar(hidden: true)
                .persistentSystemOverlays(.hidden)
                .onAppear { coordinator.start() }
                .onDisappear { coordinator.stop() }
        }
    }
}

/// 100% Full-Screen Camera Only — Zero Buttons, Pure Voice + Full-Screen Tap.
struct CameraOnlyView: View {
    @ObservedObject var coordinator: DualLoopCoordinator

    var body: some View {
        ZStack {
            ARCameraPreview(session: coordinator.vision.session)
                .ignoresSafeArea()

            DetectionOverlayCanvas(
                objects: coordinator.trackedObjects,
                interruptActive: coordinator.interruptActive
            )
            .allowsHitTesting(false)
            .ignoresSafeArea()
        }
        .contentShape(Rectangle())
        .onTapGesture {
            coordinator.onScreenTap()
        }
        .accessibilityLabel("Camera Trợ lý Thị giác AI. Chạm bất kỳ đâu trên màn hình để nói.")
    }
}

struct ARCameraPreview: UIViewRepresentable {
    let session: ARSession

    func makeUIView(context: Context) -> ARSCNView {
        let view = ARSCNView(frame: .zero)
        view.session = session
        view.automaticallyUpdatesLighting = false
        view.rendersContinuously = false
        view.backgroundColor = .black
        return view
    }

    func updateUIView(_ uiView: ARSCNView, context: Context) {}
}

struct DetectionOverlayCanvas: View {
    let objects: [TrackedObject]
    let interruptActive: Bool

    var body: some View {
        Canvas { context, size in
            // Subtle 3-zone vertical guides
            let xLeft = size.width * AppConfig.zoneLeftEnd
            let xRight = size.width * AppConfig.zoneCenterEnd
            let dashStyle = StrokeStyle(lineWidth: 1.2, dash: [8, 8])

            for x in [xLeft, xRight] {
                var path = Path()
                path.move(to: CGPoint(x: x, y: 0))
                path.addLine(to: CGPoint(x: x, y: size.height))
                context.stroke(path, with: .color(.white.opacity(0.25)), style: dashStyle)
            }

            // Draw bounding boxes with Vietnamese label + real LiDAR meters
            for obj in objects {
                let rect = CGRect(
                    x: obj.normalizedRect.minX * size.width,
                    y: obj.normalizedRect.minY * size.height,
                    width: obj.normalizedRect.width * size.width,
                    height: obj.normalizedRect.height * size.height
                )

                let color: Color
                if obj.isRadarTarget {
                    color = .cyan
                } else if obj.distanceTier == .critical {
                    color = .red
                } else if obj.distanceTier == .near {
                    color = .orange
                } else {
                    color = .green
                }

                let lineW: CGFloat = (obj.distanceTier == .critical || obj.isRadarTarget) ? 3.5 : 2.0
                context.stroke(Path(rect), with: .color(color), lineWidth: lineW)

                let vnName = obj.vnLabel.prefix(1).uppercased() + obj.vnLabel.dropFirst()
                let distStr = obj.distanceMeters.map { String(format: "%.1fm", $0) } ?? obj.distanceTier.rawValue
                let labelText = "\(vnName) | \(obj.zone.vnShort) | \(distStr)"

                let resolved = context.resolve(
                    Text(labelText)
                        .font(.system(size: 13, weight: .bold))
                        .foregroundColor(obj.isRadarTarget ? .black : .white)
                )
                let textSize = resolved.measure(in: CGSize(width: size.width, height: 30))
                let pillRect = CGRect(
                    x: max(4, min(size.width - textSize.width - 16, rect.minX)),
                    y: max(12, rect.minY - 26),
                    width: textSize.width + 12,
                    height: 22
                )
                context.fill(Path(roundedRect: pillRect, cornerRadius: 5), with: .color(color))
                context.draw(resolved, at: CGPoint(x: pillRect.midX, y: pillRect.midY))
            }

            // Red border flash during Safety Interrupt
            if interruptActive {
                let border = CGRect(x: 6, y: 6, width: size.width - 12, height: size.height - 12)
                context.stroke(Path(border), with: .color(.red.opacity(0.92)), lineWidth: 12)
            }
        }
    }
}
