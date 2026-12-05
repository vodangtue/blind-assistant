import CoreGraphics
import Foundation

struct TrackedObject: Identifiable {
    let id = UUID()
    let className: String
    let vnLabel: String
    let confidence: Float
    let normalizedRect: CGRect
    let centerX: CGFloat
    let zone: SpatialZone
    let distanceTier: DistanceTier
    let distanceMeters: Float?
    let proximityScore: Float
    let isObstacle: Bool
    let isRadarTarget: Bool
}

enum SafetyActionKind {
    case safetyInterrupt
    case obstacleWarning
    case radarGuidance
}

struct SafetyAction {
    let kind: SafetyActionKind
    let messageVn: String
    let urgent: Bool
}

struct SpatialAnalysis {
    var objects: [TrackedObject] = []
    var criticalCenterObstacle: TrackedObject?
    var radarTargetClass: String = ""
    var radarTargetObj: TrackedObject?
    var safetyActions: [SafetyAction] = []
    var radarBeepInterval: TimeInterval?
    var radarBeepFreqHz: Double?
}

final class SpatialFilter {
    private let lock = NSLock()
    private var targetObject: String = ""

    private var objectCooldowns: [String: TimeInterval] = [:]
    private var lastGlobalWarningTs: TimeInterval = 0
    private var lastInterruptTs: TimeInterval = 0
    private var lastRadarVoiceTs: TimeInterval = 0
    private var lastRadarMissingTs: TimeInterval = 0

    @discardableResult
    func setTarget(_ objectName: String) -> String {
        let canonical = AppConfig.resolveTargetClass(objectName)
        lock.lock()
        targetObject = canonical
        lastRadarVoiceTs = 0
        lastRadarMissingTs = 0
        lock.unlock()
        return canonical
    }

    func clearTarget() {
        _ = setTarget("")
    }

    func getTarget() -> String {
        lock.lock()
        defer { lock.unlock() }
        return targetObject
    }

    func process(detections: [RawDetection], now: TimeInterval = ProcessInfo.processInfo.systemUptime) -> SpatialAnalysis {
        let targetCls = getTarget()

        var tracked: [TrackedObject] = detections.map { det in
            let cx = det.normalizedRect.midX
            let zone = classifyZone(cx)
            let (tier, prox) = estimateDistance(rect: det.normalizedRect, meters: det.distanceMeters)
            let clsLower = det.className.lowercased()

            return TrackedObject(
                className: det.className,
                vnLabel: det.vnLabel,
                confidence: det.confidence,
                normalizedRect: det.normalizedRect,
                centerX: cx,
                zone: zone,
                distanceTier: tier,
                distanceMeters: det.distanceMeters,
                proximityScore: prox,
                isObstacle: AppConfig.obstacleClasses.contains(clsLower),
                isRadarTarget: !targetCls.isEmpty && clsLower == targetCls
            )
        }

        // Priority sort: CENTER + CRITICAL always first
        tracked.sort { a, b in
            let aCC = (a.zone == .center && a.distanceTier == .critical) ? 1 : 0
            let bCC = (b.zone == .center && b.distanceTier == .critical) ? 1 : 0
            if aCC != bCC { return aCC > bCC }
            if a.distanceTier.priority != b.distanceTier.priority {
                return a.distanceTier.priority > b.distanceTier.priority
            }
            return a.proximityScore > b.proximityScore
        }

        var result = SpatialAnalysis(objects: tracked, radarTargetClass: targetCls)

        // 1. CENTER + CRITICAL obstacle -> Safety Interrupt!
        if let hazard = tracked.first(where: {
            $0.isObstacle && $0.zone == .center && $0.distanceTier == .critical && !$0.isRadarTarget
        }) {
            result.criticalCenterObstacle = hazard
            if now - lastInterruptTs >= AppConfig.safetyInterruptCooldownSec {
                lastInterruptTs = now
                lastGlobalWarningTs = now
                objectCooldowns["\(hazard.className)|\(hazard.zone.rawValue)"] = now

                let distText = formatDistanceVn(hazard.distanceMeters)
                let msg = "Cảnh báo! Có \(hazard.vnLabel) \(distText) ngay phía trước, hãy dừng lại."
                result.safetyActions.append(SafetyAction(kind: .safetyInterrupt, messageVn: msg, urgent: true))
            }
        }

        // 2. Radar Mode (Object Finder)
        if !targetCls.isEmpty {
            if let best = tracked.first(where: { $0.isRadarTarget }) {
                result.radarTargetObj = best
                let (interval, freq) = computeRadarBeep(best)
                result.radarBeepInterval = interval
                result.radarBeepFreqHz = freq

                if now - lastRadarVoiceTs >= AppConfig.radarVoiceCooldownSec {
                    lastRadarVoiceTs = now
                    result.safetyActions.append(
                        SafetyAction(kind: .radarGuidance, messageVn: buildRadarMessage(best), urgent: false)
                    )
                }
            } else if now - lastRadarMissingTs >= AppConfig.radarMissingCooldownSec {
                lastRadarMissingTs = now
                let vnTarget = AppConfig.vnLabel(for: targetCls)
                result.safetyActions.append(
                    SafetyAction(
                        kind: .radarGuidance,
                        messageVn: "Chưa thấy \(vnTarget), bạn hãy xoay điện thoại chậm sang hai bên.",
                        urgent: false
                    )
                )
            }
            return result
        }

        // 3. Standard obstacle warnings
        if result.safetyActions.isEmpty && (now - lastGlobalWarningTs >= AppConfig.globalWarningCooldownSec) {
            for obj in tracked {
                if !obj.isObstacle || obj.distanceTier == .far { continue }
                let key = "\(obj.className)|\(obj.zone.rawValue)"
                if let last = objectCooldowns[key], now - last < AppConfig.objectCooldownSec {
                    continue
                }
                objectCooldowns[key] = now
                lastGlobalWarningTs = now

                let distText = formatDistanceVn(obj.distanceMeters)
                let msg = "Chú ý, có \(obj.vnLabel) ở \(obj.zone.vnFull), \(distText)."
                result.safetyActions.append(
                    SafetyAction(kind: .obstacleWarning, messageVn: msg, urgent: obj.distanceTier == .critical)
                )
                break
            }
        }

        return result
    }

    private func classifyZone(_ cx: CGFloat) -> SpatialZone {
        if cx < AppConfig.zoneLeftEnd { return .left }
        if cx < AppConfig.zoneCenterEnd { return .center }
        return .right
    }

    private func estimateDistance(rect: CGRect, meters: Float?) -> (DistanceTier, Float) {
        if let m = meters, m.isFinite, m > 0 {
            let prox = max(0, min(1, 1.0 - (m / 4.5)))
            if m < AppConfig.criticalMeters { return (.critical, max(prox, 0.75)) }
            if m < AppConfig.nearMeters { return (.near, max(min(prox, 0.74), 0.45)) }
            return (.far, min(prox, 0.44))
        }

        // Geometric fallback when LiDAR is unavailable
        let area = rect.width * rect.height
        let prox = Float(min(1.0, area / max(0.01, AppConfig.fallbackAreaCritical)))
        if area >= AppConfig.fallbackAreaCritical { return (.critical, max(prox, 0.75)) }
        if area >= AppConfig.fallbackAreaNear { return (.near, max(min(prox, 0.74), 0.45)) }
        return (.far, min(prox, 0.44))
    }

    private func formatDistanceVn(_ meters: Float?) -> String {
        guard let m = meters, m.isFinite, m > 0 else { return "rất gần" }
        let rounded = (m * 10).rounded() / 10
        let formatted = String(format: "%.1f", rounded).replacingOccurrences(of: ".", with: " phẩy ")
        return "cách \(formatted) mét"
    }

    private func computeRadarBeep(_ obj: TrackedObject) -> (TimeInterval, Double) {
        let centerAlign = max(0.0, 1.0 - Double(abs(obj.centerX - 0.5)) * 2.0)
        let closeness = max(0.0, min(1.0, Double(obj.proximityScore)))
        let combined = 0.55 * closeness + 0.45 * centerAlign

        let interval = AppConfig.radarBeepMaxSec - combined * (AppConfig.radarBeepMaxSec - AppConfig.radarBeepMinSec)
        let freqHz = 580.0 + combined * 820.0
        return (interval, freqHz)
    }

    private func buildRadarMessage(_ obj: TrackedObject) -> String {
        let name = obj.vnLabel.prefix(1).uppercased() + obj.vnLabel.dropFirst()
        let distText = obj.distanceMeters != nil ? formatDistanceVn(obj.distanceMeters) : obj.distanceTier.vnLabel

        if obj.zone == .center && obj.distanceTier == .critical {
            return "\(name) đang ở ngay trước mặt, \(distText), bạn có thể với lấy."
        }
        if obj.zone == .left {
            return "\(name) ở bên trái, \(distText), hãy xoay nhẹ sang trái."
        }
        if obj.zone == .right {
            return "\(name) ở bên phải, \(distText), hãy xoay nhẹ sang phải."
        }
        return "\(name) ở phía trước, \(distText), hãy tiến tới chậm."
    }
}
