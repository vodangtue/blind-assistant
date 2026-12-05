import ARKit
import Combine
import Foundation
import SwiftUI
import UIKit

@MainActor
final class DualLoopCoordinator: ObservableObject {
    @Published var trackedObjects: [TrackedObject] = []
    @Published var interruptActive: Bool = false
    @Published var fps: Double = 0

    nonisolated let vision = VisionLiDARManager()
    private nonisolated let spatial = SpatialFilter()
    private nonisolated let audio = AudioVoiceManager()
    private lazy var agent = GeminiAgent(
        getFrameJPEG: { [weak self] in self?.vision.captureLatestJPEG() },
        setRadarTarget: { [weak self] obj in self?.spatial.setTarget(obj) ?? "" }
    )

    private var agentBusy = false
    private var started = false
    private var interruptResetTask: Task<Void, Never>?

    init() {
        vision.onDetections = { [weak self] rawDetections, currentFps in
            guard let self = self else { return }
            let analysis = self.spatial.process(detections: rawDetections)

            // Non-blocking Radar beep + Taptic feedback
            self.audio.maybePlayRadarBeep(
                interval: analysis.radarBeepInterval,
                freqHz: analysis.radarBeepFreqHz
            )

            // Safety Interrupt & Obstacle / Radar TTS
            for action in analysis.safetyActions {
                switch action.kind {
                case .safetyInterrupt:
                    self.audio.safetyInterruptSpeak(action.messageVn)
                    Task { @MainActor in self.flashInterruptBanner() }
                case .obstacleWarning:
                    self.audio.speakSafety(action.messageVn, urgent: action.urgent)
                    if action.urgent {
                        Task { @MainActor in self.flashInterruptBanner() }
                    }
                case .radarGuidance:
                    self.audio.speakRadar(action.messageVn)
                }
            }

            Task { @MainActor in
                self.trackedObjects = analysis.objects
                self.fps = currentFps
            }
        }

        audio.onVoiceQuery = { [weak self] query in
            Task { @MainActor [weak self] in
                await self?.handleVoiceQuery(query)
            }
        }
    }

    func start() {
        guard !started else { return }
        started = true
        UIApplication.shared.isIdleTimerDisabled = true
        vision.start()

        audio.requestPermissions { [weak self] granted in
            guard let self = self else { return }
            if granted {
                let sensorNote = self.vision.lidarAvailable ? "và cảm biến LiDAR" : ""
                self.audio.speakRadar(
                    "Trợ lý thị giác \(sensorNote) đã sẵn sàng. Chạm bất kỳ đâu trên màn hình để nói với tôi."
                )
            } else {
                self.audio.speakRadar(
                    "Chế độ cảnh báo vật cản đang hoạt động. Hãy cấp quyền micro để nói chuyện với trợ lý."
                )
            }
        }
    }

    func stop() {
        UIApplication.shared.isIdleTimerDisabled = false
        audio.stopListening()
        audio.interrupt()
        vision.stop()
        started = false
    }

    /// Single tap anywhere on the full-screen camera: interrupt speech and listen immediately.
    func onScreenTap() {
        if audio.isAgentSpeaking {
            audio.interrupt()
        }
        if audio.isListening {
            audio.stopListening()
        } else if !agentBusy {
            audio.startListening()
        }
    }

    private func handleVoiceQuery(_ query: String) async {
        guard !agentBusy else { return }
        agentBusy = true
        defer { agentBusy = false }

        let reply = await agent.ask(query)
        if !reply.isEmpty {
            audio.speakAgent(reply)
        }
    }

    private func flashInterruptBanner() {
        interruptActive = true
        interruptResetTask?.cancel()
        interruptResetTask = Task { [weak self] in
            try? await Task.sleep(nanoseconds: 2_200_000_000)
            guard !Task.isCancelled else { return }
            self?.interruptActive = false
        }
    }
}
