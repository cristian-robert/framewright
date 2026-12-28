import AVFoundation
import AudioToolbox

/// Offline render through AUSoundIsolation. The output has as many frames as the input;
/// the unit's own delay is reported, not removed.
func isolate(input: URL, output: URL, highQuality: Bool, amount: Float) throws {
    let source = try AVAudioFile(forReading: input)
    let format = source.processingFormat
    let desc = AudioComponentDescription(
        componentType: kAudioUnitType_Effect, componentSubType: kAudioUnitSubType_AUSoundIsolation,
        componentManufacturer: kAudioUnitManufacturer_Apple, componentFlags: 0, componentFlagsMask: 0)
    guard AudioComponentFindNext(nil, [desc]) != nil else { fail("AUSoundIsolation is not available on this Mac") }

    let engine = AVAudioEngine()
    let player = AVAudioPlayerNode()
    let unit = AVAudioUnitEffect(audioComponentDescription: desc)
    engine.attach(player)
    engine.attach(unit)
    engine.connect(player, to: unit, format: format)
    engine.connect(unit, to: engine.mainMixerNode, format: format)
    let block: AVAudioFrameCount = 4096
    try engine.enableManualRenderingMode(.offline, format: format, maximumFrameCount: block)

    let kind = highQuality ? kAUSoundIsolationSoundType_HighQualityVoice : kAUSoundIsolationSoundType_Voice
    let a = AudioUnitSetParameter(unit.audioUnit, AudioUnitParameterID(kAUSoundIsolationParam_SoundToIsolate), kAudioUnitScope_Global, 0, AudioUnitParameterValue(kind), 0)
    let b = AudioUnitSetParameter(unit.audioUnit, AudioUnitParameterID(kAUSoundIsolationParam_WetDryMixPercent), kAudioUnitScope_Global, 0, amount, 0)
    guard a == noErr, b == noErr else { fail("cannot set the isolation mode (\(a), \(b))") }

    try engine.start()
    var used: AudioUnitParameterValue = -1
    AudioUnitGetParameter(unit.audioUnit, AudioUnitParameterID(kAUSoundIsolationParam_SoundToIsolate), kAudioUnitScope_Global, 0, &used)
    let latency = unit.auAudioUnit.latency
    // feed the file and then silence, so the delayed tail comes out too
    let tail = AVAudioFrameCount(format.sampleRate)
    guard let silence = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: tail) else { fail("no memory") }
    silence.frameLength = tail
    player.scheduleFile(source, at: nil)
    player.scheduleBuffer(silence)
    player.play()

    let total = source.length + AVAudioFramePosition(tail)
    let out = try AVAudioFile(forWriting: output, settings: [
        AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: format.sampleRate, AVNumberOfChannelsKey: format.channelCount,
        AVLinearPCMBitDepthKey: 32, AVLinearPCMIsFloatKey: true, AVLinearPCMIsBigEndianKey: false, AVLinearPCMIsNonInterleaved: false,
    ], commonFormat: .pcmFormatFloat32, interleaved: false)
    let buffer = AVAudioPCMBuffer(pcmFormat: engine.manualRenderingFormat, frameCapacity: block)!
    var shown = 0
    while engine.manualRenderingSampleTime < total {
        let n = AVAudioFrameCount(min(AVAudioFramePosition(block), total - engine.manualRenderingSampleTime))
        switch try engine.renderOffline(n, to: buffer) {
        case .success: try out.write(from: buffer)
        case .cannotDoInCurrentContext: usleep(500)
        case .insufficientDataFromInputNode: continue
        case .error: fail("rendering failed")
        @unknown default: fail("rendering failed")
        }
        let percent = Int(engine.manualRenderingSampleTime * 100 / total)
        if percent >= shown + 2 {
            shown = percent
            emit(["progress": Double(percent) / 100])
        }
    }
    player.stop()
    engine.stop()
    emit(["done": true, "latency": latency, "sampleRate": format.sampleRate, "frames": source.length, "mode": used == 0 ? "high_quality" : "voice"])
}
