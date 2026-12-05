import AVFoundation
import Foundation
import Speech
import UIKit

enum SpeechSource {
    case safety
    case radar
    case agent
}

final class AudioVoiceManager: NSObject, AVSpeechSynthesizerDelegate {
    private let synthesizer = AVSpeechSynthesizer()
    private let speechRecognizer = SFSpeechRecognizer(locale: Locale(identifier: "vi-VN"))

    private let toneEngine = AVAudioEngine()
    private let tonePlayer = AVAudioPlayerNode()
    private var toneEngineReady = false

    private let sttAudioEngine = AVAudioEngine()
    private var recognitionRequest: SFSpeechAudioBufferRecognitionRequest?
    private var recognitionTask: SFSpeechRecognitionTask?
    private var silenceTimer: Timer?
    private var latestTranscript: String = ""

    private let impactHeavy = UIImpactFeedbackGenerator(style: .heavy)
    private let impactLight = UIImpactFeedbackGenerator(style: .light)
    private let notificationHaptic = UINotificationFeedbackGenerator()

    private let stateLock = NSLock()
    private var _isSpeaking = false
    private var _currentSource: SpeechSource?
    private var lastRadarBeepTs: TimeInterval = 0

    var isListening: Bool = false
    var onVoiceQuery: ((String) -> Void)?

    override init() {
        super.init()
        synthesizer.delegate = self
        configureAudioSession()
        setupToneEngine()
    }

    var isSpeaking: Bool {
        stateLock.lock()
        defer { stateLock.unlock() }
        return _isSpeaking
    }

    var isAgentSpeaking: Bool {
        stateLock.lock()
        defer { stateLock.unlock() }
        return _isSpeaking && _currentSource == .agent
    }

    private func configureAudioSession() {
        let session = AVAudioSession.sharedInstance()
        do {
            try session.setCategory(
                .playAndRecord,
                mode: .measurement,
                options: [.defaultToSpeaker, .allowBluetooth, .mixWithOthers]
            )
            try session.setActive(true, options: .notifyOthersOnDeactivation)
        } catch {
            print("[AudioVoiceManager] AVAudioSession error: \(error)")
        }
    }

    private func setupToneEngine() {
        toneEngine.attach(tonePlayer)
        let format = AVAudioFormat(standardFormatWithSampleRate: 24000, channels: 1)!
        toneEngine.connect(tonePlayer, to: toneEngine.mainMixerNode, format: format)
        do {
            try toneEngine.start()
            toneEngineReady = true
        } catch {
            print("[AudioVoiceManager] Tone engine start error: \(error)")
        }
    }

    // MARK: - Permissions
    func requestPermissions(completion: @escaping (Bool) -> Void) {
        SFSpeechRecognizer.requestAuthorization { speechStatus in
            AVAudioSession.sharedInstance().requestRecordPermission { micGranted in
                DispatchQueue.main.async {
                    completion(speechStatus == .authorized && micGranted)
                }
            }
        }
    }

    // MARK: - Interruptible Vietnamese TTS
    func interrupt() {
        DispatchQueue.main.async { [weak self] in
            guard let self = self else { return }
            self.synthesizer.stopSpeaking(at: .immediate)
            self.stateLock.lock()
            self._isSpeaking = false
            self._currentSource = nil
            self.stateLock.unlock()
        }
    }

    func safetyInterruptSpeak(_ text: String) {
        guard !text.isEmpty else { return }
        stopListening()
        interrupt()
        playTone(freqHz: 1180, durationMs: 95, amplitude: 0.32)
        DispatchQueue.main.async { [weak self] in
            self?.notificationHaptic.notificationOccurred(.warning)
            self?.impactHeavy.impactOccurred()
        }
        speak(text, source: .safety, rate: 0.56)
    }

    func speakSafety(_ text: String, urgent: Bool) {
        if urgent {
            safetyInterruptSpeak(text)
            return
        }
        stateLock.lock()
        let busySafety = _isSpeaking && _currentSource == .safety
        stateLock.unlock()
        if busySafety { return }
        speak(text, source: .safety, rate: 0.54)
    }

    func speakRadar(_ text: String) {
        stateLock.lock()
        let busyOther = _isSpeaking && (_currentSource == .safety || _currentSource == .agent)
        stateLock.unlock()
        if busyOther { return }
        speak(text, source: .radar, rate: 0.53)
    }

    func speakAgent(_ text: String) {
        speak(text, source: .agent, rate: 0.51)
    }

    private func speak(_ text: String, source: SpeechSource, rate: Float) {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }

        DispatchQueue.main.async { [weak self] in
            guard let self = self else { return }
            self.synthesizer.stopSpeaking(at: .immediate)

            let utterance = AVSpeechUtterance(string: trimmed)
            utterance.voice = AVSpeechSynthesisVoice(language: "vi-VN")
            utterance.rate = rate
            utterance.pitchMultiplier = 1.0

            self.stateLock.lock()
            self._isSpeaking = true
            self._currentSource = source
            self.stateLock.unlock()

            self.synthesizer.speak(utterance)
        }
    }

    // MARK: - AVSpeechSynthesizerDelegate
    func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didFinish utterance: AVSpeechUtterance) {
        stateLock.lock()
        _isSpeaking = false
        _currentSource = nil
        stateLock.unlock()
    }

    func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didCancel utterance: AVSpeechUtterance) {
        stateLock.lock()
        _isSpeaking = false
        _currentSource = nil
        stateLock.unlock()
    }

    // MARK: - Radar Beeps & Taptic Feedback
    func maybePlayRadarBeep(interval: TimeInterval?, freqHz: Double?) {
        guard let interval = interval, let freqHz = freqHz else { return }
        let now = ProcessInfo.processInfo.systemUptime
        guard now - lastRadarBeepTs >= interval else { return }
        lastRadarBeepTs = now

        playTone(freqHz: freqHz, durationMs: 65, amplitude: 0.24)
        if interval < 0.35 {
            DispatchQueue.main.async { [weak self] in
                self?.impactLight.impactOccurred()
            }
        }
    }

    func playTone(freqHz: Double = 880, durationMs: Int = 70, amplitude: Float = 0.22) {
        guard toneEngineReady else { return }
        let sampleRate = 24000.0
        let frameCount = AVAudioFrameCount(max(1, Int(sampleRate * Double(durationMs) / 1000.0)))
        let format = AVAudioFormat(standardFormatWithSampleRate: sampleRate, channels: 1)!
        guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frameCount) else { return }
        buffer.frameLength = frameCount

        guard let samples = buffer.floatChannelData?[0] else { return }
        let fade = max(1, min(Int(frameCount) / 4, Int(sampleRate * 0.005)))
        for i in 0..<Int(frameCount) {
            let t = Double(i) / sampleRate
            var env: Float = 1.0
            if i < fade { env = Float(i) / Float(fade) }
            else if i > Int(frameCount) - fade { env = Float(Int(frameCount) - i) / Float(fade) }
            samples[i] = Float(sin(2.0 * Double.pi * freqHz * t)) * amplitude * env
        }

        if !toneEngine.isRunning {
            try? toneEngine.start()
        }
        if !tonePlayer.isPlaying {
            tonePlayer.play()
        }
        tonePlayer.scheduleBuffer(buffer, at: nil, options: .interrupts, completionHandler: nil)
    }

    // MARK: - Vietnamese Voice Recognition (Hands-Free / Single-Tap)
    func startListening() {
        DispatchQueue.main.async { [weak self] in
            guard let self = self else { return }
            guard !self.isListening, let recognizer = self.speechRecognizer, recognizer.isAvailable else {
                return
            }

            self.stopListeningInternal()
            self.latestTranscript = ""

            let request = SFSpeechAudioBufferRecognitionRequest()
            request.shouldReportPartialResults = true
            self.recognitionRequest = request

            let inputNode = self.sttAudioEngine.inputNode
            let recordingFormat = inputNode.outputFormat(forBus: 0)
            inputNode.removeTap(onBus: 0)
            inputNode.installTap(onBus: 0, bufferSize: 1024, format: recordingFormat) { buffer, _ in
                request.append(buffer)
            }

            self.sttAudioEngine.prepare()
            do {
                try self.sttAudioEngine.start()
                self.isListening = true
                self.playTone(freqHz: 680, durationMs: 55, amplitude: 0.16)
                self.impactLight.impactOccurred()
            } catch {
                print("[AudioVoiceManager] STT audio engine error: \(error)")
                self.stopListeningInternal()
                return
            }

            self.recognitionTask = recognizer.recognitionTask(with: request) { [weak self] result, error in
                guard let self = self else { return }

                if let result = result {
                    let text = result.bestTranscription.formattedString.trimmingCharacters(in: .whitespacesAndNewlines)
                    if !text.isEmpty {
                        self.latestTranscript = text
                        // Reset 1.35s silence timer to auto-submit once user finishes speaking
                        DispatchQueue.main.async {
                            self.silenceTimer?.invalidate()
                            self.silenceTimer = Timer.scheduledTimer(withTimeInterval: 1.35, repeats: false) { _ in
                                self.finishListeningAndEmit()
                            }
                        }
                    }
                    if result.isFinal {
                        self.finishListeningAndEmit()
                    }
                }

                if error != nil {
                    self.stopListening()
                }
            }
        }
    }

    private func finishListeningAndEmit() {
        DispatchQueue.main.async { [weak self] in
            guard let self = self else { return }
            let finalQuery = self.latestTranscript.trimmingCharacters(in: .whitespacesAndNewlines)
            self.stopListeningInternal()
            if !finalQuery.isEmpty {
                self.onVoiceQuery?(finalQuery)
            }
        }
    }

    func stopListening() {
        DispatchQueue.main.async { [weak self] in
            self?.stopListeningInternal()
        }
    }

    private func stopListeningInternal() {
        silenceTimer?.invalidate()
        silenceTimer = nil
        if sttAudioEngine.isRunning {
            sttAudioEngine.stop()
            sttAudioEngine.inputNode.removeTap(onBus: 0)
        }
        recognitionRequest?.endAudio()
        recognitionRequest = nil
        recognitionTask?.cancel()
        recognitionTask = nil
        isListening = false
    }
}
