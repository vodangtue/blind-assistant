import ARKit
import CoreImage
import CoreML
import Foundation
import UIKit
import Vision

struct RawDetection {
    let className: String
    let vnLabel: String
    let confidence: Float
    /// Normalized portrait screen coordinates (0...1, origin top-left).
    let normalizedRect: CGRect
    /// Metric distance in meters from iPhone 12 Pro LiDAR (`nil` if unavailable).
    let distanceMeters: Float?
}

final class VisionLiDARManager: NSObject, ARSessionDelegate {
    let session = ARSession()
    private(set) var lidarAvailable: Bool = false

    var onDetections: (([RawDetection], Double) -> Void)?

    private let inferenceQueue = DispatchQueue(label: "com.khkt.blindassistant.ane", qos: .userInteractive)
    private let frameLock = NSLock()
    private var latestPixelBuffer: CVPixelBuffer?
    private var isInferring = false

    private var vnModel: VNCoreMLModel?
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false])

    private var fpsCount = 0
    private var fpsStart = CACurrentMediaTime()
    private var currentFps: Double = 0

    override init() {
        super.init()
        session.delegate = self
        loadCoreMLModel()
    }

    private func loadCoreMLModel() {
        let config = MLModelConfiguration()
        // Targets Apple Neural Engine (ANE) + GPU on iPhone 12 Pro (A14)
        config.computeUnits = .all

        guard let modelURL = Bundle.main.url(forResource: "YOLO11n", withExtension: "mlmodelc") else {
            print("[VisionLiDARManager] YOLO11n.mlmodelc not found in app bundle.")
            return
        }

        do {
            let mlModel = try MLModel(contentsOf: modelURL, configuration: config)
            self.vnModel = try VNCoreMLModel(for: mlModel)
            print("[VisionLiDARManager] Loaded YOLO11n Core ML model on ANE.")
        } catch {
            print("[VisionLiDARManager] Failed to load YOLO11n Core ML: \(error)")
        }
    }

    func start() {
        let arConfig = ARWorldTrackingConfiguration()
        arConfig.planeDetection = []
        arConfig.isLightEstimationEnabled = false

        if ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth) {
            arConfig.frameSemantics.insert(.sceneDepth)
            lidarAvailable = true
            print("[VisionLiDARManager] ARKit LiDAR sceneDepth enabled (60 FPS metric depth).")
        } else {
            lidarAvailable = false
            print("[VisionLiDARManager] LiDAR not supported on this device; using geometric distance fallback.")
        }

        session.run(arConfig, options: [.resetTracking, .removeExistingAnchors])
    }

    func stop() {
        session.pause()
    }

    /// Captures the latest camera frame as an upright portrait JPEG for Loop 2 Gemini Vision.
    func captureLatestJPEG(compressionQuality: CGFloat = 0.78) -> Data? {
        frameLock.lock()
        let buffer = latestPixelBuffer
        frameLock.unlock()

        guard let pixelBuffer = buffer else { return nil }
        let ciImage = CIImage(cvPixelBuffer: pixelBuffer).oriented(.right)
        guard let cgImage = ciContext.createCGImage(ciImage, from: ciImage.extent) else {
            return nil
        }
        return UIImage(cgImage: cgImage).jpegData(compressionQuality: compressionQuality)
    }

    // MARK: - ARSessionDelegate
    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        let pixelBuffer = frame.capturedImage
        let depthMap = frame.sceneDepth?.depthMap

        frameLock.lock()
        latestPixelBuffer = pixelBuffer
        let busy = isInferring
        if !busy { isInferring = true }
        frameLock.unlock()

        if busy { return }

        inferenceQueue.async { [weak self] in
            guard let self = self else { return }
            defer {
                self.frameLock.lock()
                self.isInferring = false
                self.frameLock.unlock()
            }

            let detections = self.runYOLO(pixelBuffer: pixelBuffer, depthMap: depthMap)

            self.fpsCount += 1
            let now = CACurrentMediaTime()
            if now - self.fpsStart >= 0.5 {
                self.currentFps = Double(self.fpsCount) / (now - self.fpsStart)
                self.fpsCount = 0
                self.fpsStart = now
            }

            self.onDetections?(detections, self.currentFps)
        }
    }

    private func runYOLO(pixelBuffer: CVPixelBuffer, depthMap: CVPixelBuffer?) -> [RawDetection] {
        guard let vnModel = vnModel else { return [] }

        var resultsOut: [RawDetection] = []
        let request = VNCoreMLRequest(model: vnModel) { request, _ in
            guard let observations = request.results as? [VNRecognizedObjectObservation] else {
                return
            }

            for obs in observations {
                guard let top = obs.labels.first, top.confidence >= AppConfig.minConfidence else {
                    continue
                }

                // Vision normalized bbox has origin at bottom-left -> convert to top-left portrait coords
                let bb = obs.boundingBox
                let screenRect = CGRect(
                    x: max(0, min(1, bb.minX)),
                    y: max(0, min(1, 1.0 - bb.maxY)),
                    width: max(0, min(1, bb.width)),
                    height: max(0, min(1, bb.height))
                )
                guard screenRect.width > 0.01, screenRect.height > 0.01 else { continue }

                let distMeters = depthMap.flatMap { self.sampleLiDARDistance(depthMap: $0, portraitRect: screenRect) }

                resultsOut.append(
                    RawDetection(
                        className: top.identifier,
                        vnLabel: AppConfig.vnLabel(for: top.identifier),
                        confidence: top.confidence,
                        normalizedRect: screenRect,
                        distanceMeters: distMeters
                    )
                )
            }
        }

        request.imageCropAndScaleOption = .scaleFill

        // Rear camera capturedImage is landscape-right; pass .right for upright portrait inference
        let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, orientation: .right, options: [:])
        do {
            try handler.perform([request])
        } catch {
            print("[VisionLiDARManager] VNCoreMLRequest error: \(error)")
        }

        return resultsOut
    }

    /// Samples the 25th-percentile closest LiDAR depth (in meters) inside the inner 50% of `portraitRect`.
    private func sampleLiDARDistance(depthMap: CVPixelBuffer, portraitRect: CGRect) -> Float? {
        CVPixelBufferLockBaseAddress(depthMap, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(depthMap, .readOnly) }

        guard let baseAddr = CVPixelBufferGetBaseAddress(depthMap) else { return nil }
        let width = CVPixelBufferGetWidth(depthMap)
        let height = CVPixelBufferGetHeight(depthMap)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(depthMap)

        let insetX = portraitRect.width * 0.25
        let insetY = portraitRect.height * 0.25
        let xStart = portraitRect.minX + insetX
        let xEnd = portraitRect.maxX - insetX
        let yStart = portraitRect.minY + insetY
        let yEnd = portraitRect.maxY - insetY

        var samples: [Float] = []
        samples.reserveCapacity(25)

        let gridSteps = 5
        for iy in 0..<gridSteps {
            let fy = gridSteps > 1 ? CGFloat(iy) / CGFloat(gridSteps - 1) : 0.5
            let sy = yStart + (yEnd - yStart) * fy
            for ix in 0..<gridSteps {
                let fx = gridSteps > 1 ? CGFloat(ix) / CGFloat(gridSteps - 1) : 0.5
                let sx = xStart + (xEnd - xStart) * fx

                // Convert portrait screen (sx, sy) to landscape-right depthMap coordinates
                let bx = max(0, min(width - 1, Int(sy * CGFloat(width - 1))))
                let by = max(0, min(height - 1, Int((1.0 - sx) * CGFloat(height - 1))))

                let rowPtr = baseAddr.advanced(by: by * bytesPerRow)
                let depthVal = rowPtr.assumingMemoryBound(to: Float32.self)[bx]
                if depthVal.isFinite && depthVal > 0.12 && depthVal < 8.0 {
                    samples.append(depthVal)
                }
            }
        }

        guard !samples.isEmpty else { return nil }
        samples.sort()
        let idx = min(samples.count - 1, Int(Float(samples.count) * 0.25))
        return samples[idx]
    }
}
