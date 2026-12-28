import CoreMedia
import CoreVideo
import Foundation
import VideoToolbox

func fourcc(_ t: OSType) -> String { String(bytes: [24, 16, 8, 0].map { UInt8((t >> $0) & 255) }, encoding: .ascii) ?? "\(t)" }

final class FrameSession {
    let kind: String, w: Int, h: Int, ow: Int, oh: Int
    let wire: OSType  // layout of the frames in the arena
    let proc = VTFrameProcessor()
    var srcFmt: OSType = 0, dstFmt: OSType = 0
    var srcPool: CVPixelBufferPool?, dstPool: CVPixelBufferPool?, wirePool: CVPixelBufferPool?, wireOut: CVPixelBufferPool?
    var transfer: VTPixelTransferSession?
    var window: [VTFrameProcessorFrame] = []  // frames waiting for their successors
    var past: [VTFrameProcessorFrame] = []
    var lastOut: VTFrameProcessorFrame?
    var before = 0, after = 0
    var fresh = true
    let strength: Double

    init(_ r: Obj) throws {
        kind = r["kind"] as? String ?? ""
        w = Int(num(r, "w", 0)); h = Int(num(r, "h", 0))
        strength = num(r, "strength", 50)
        let scale = kind == "sr" || kind == "llsr" ? num(r, "scale", 2) : 1
        ow = Int((Double(w) * scale).rounded()); oh = Int((Double(h) * scale).rounded())
        let deep = r["deep"] as? Bool ?? false, full = r["full"] as? Bool ?? false
        wire = deep ? (full ? kCVPixelFormatType_420YpCbCr10BiPlanarFullRange : kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange) : (full ? kCVPixelFormatType_420YpCbCr8BiPlanarFullRange : kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange)
        let cfg: any VTFrameProcessorConfiguration
        var formats: [OSType]
        let best = r["best"] as? Bool ?? true
        switch kind {
        case "frc":
            guard VTFrameRateConversionConfiguration.isSupported, let c = VTFrameRateConversionConfiguration(frameWidth: w, frameHeight: h, usePrecomputedFlow: false, qualityPrioritization: best ? .quality : .normal, revision: .revision1) else { throw Fail("unsupported: frame-rate conversion at \(w)x\(h)") }
            cfg = c; formats = c.__frameSupportedPixelFormats.map(\.uint32Value)
        case "blur":
            guard VTMotionBlurConfiguration.isSupported, let c = VTMotionBlurConfiguration(frameWidth: w, frameHeight: h, usePrecomputedFlow: false, qualityPrioritization: best ? .quality : .normal, revision: .revision1) else { throw Fail("unsupported: motion blur at \(w)x\(h)") }
            cfg = c; formats = c.__frameSupportedPixelFormats.map(\.uint32Value); before = 1; after = 1
        case "denoise":
            // the filter only takes losslessly compressed surfaces
            let packed = deep ? (full ? kCVPixelFormatType_Lossless_420YpCbCr10PackedBiPlanarFullRange : kCVPixelFormatType_Lossless_420YpCbCr10PackedBiPlanarVideoRange) : (full ? kCVPixelFormatType_Lossless_420YpCbCr8BiPlanarFullRange : kCVPixelFormatType_Lossless_420YpCbCr8BiPlanarVideoRange)
            guard VTTemporalNoiseFilterConfiguration.isSupported, let c = VTTemporalNoiseFilterConfiguration(frameWidth: w, frameHeight: h, sourcePixelFormat: packed) else { throw Fail("unsupported: temporal noise filter at \(w)x\(h)") }
            cfg = c; formats = c.__frameSupportedPixelFormats.map(\.uint32Value); before = c.previousFrameCount ?? 0; after = c.nextFrameCount ?? 0
        case "flow":
            guard VTOpticalFlowConfiguration.isSupported, let c = VTOpticalFlowConfiguration(frameWidth: w, frameHeight: h, qualityPrioritization: best ? .quality : .normal, revision: .revision1) else { throw Fail("unsupported: optical flow at \(w)x\(h)") }
            cfg = c; formats = c.__frameSupportedPixelFormats.map(\.uint32Value)
        case "sr":
            guard VTSuperResolutionScalerConfiguration.isSupported, let c = FrameSession.srConfig(r, w, h) else { throw Fail("unsupported: super resolution at \(w)x\(h)") }
            guard c.configurationModelStatus == .ready else { throw Fail("model-missing: the super resolution model is not on this Mac yet") }
            cfg = c; formats = c.__frameSupportedPixelFormats.map(\.uint32Value)
        case "llsr":
            guard VTLowLatencySuperResolutionScalerConfiguration.isSupported, VTLowLatencySuperResolutionScalerConfiguration.supportedScaleFactors(frameWidth: w, frameHeight: h).contains(where: { abs(Double($0) - scale) < 0.01 }) else { throw Fail("unsupported: low latency super resolution \(scale)x at \(w)x\(h)") }
            let c = VTLowLatencySuperResolutionScalerConfiguration(frameWidth: w, frameHeight: h, scaleFactor: Float(scale))
            cfg = c; formats = c.__frameSupportedPixelFormats.map(\.uint32Value)
        default: throw Fail("unknown frame processor \(kind)")
        }
        srcFmt = formats.contains(wire) ? wire : (formats.first ?? wire)
        srcPool = try pool(cfg.sourcePixelBufferAttributes, srcFmt, w, h)
        let d = cfg.destinationPixelBufferAttributes
        let df = (d[kCVPixelBufferPixelFormatTypeKey as String] as? [NSNumber])?.map(\.uint32Value) ?? (d[kCVPixelBufferPixelFormatTypeKey as String] as? NSNumber).map { [$0.uint32Value] } ?? [srcFmt]
        dstFmt = kind == "flow" ? (df.first ?? kCVPixelFormatType_TwoComponent16Half) : (df.contains(wire) ? wire : (df.contains(srcFmt) ? srcFmt : df[0]))
        dstPool = kind == "flow" ? try pool(d, dstFmt, nil, nil) : try pool(d, dstFmt, ow, oh)
        let plain: [String: Any] = [kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any](), kCVPixelBufferMetalCompatibilityKey as String: true]
        if srcFmt != wire { wirePool = try pool(plain, wire, w, h) }
        if dstFmt != wire && kind != "flow" { wireOut = try pool(plain, wire, ow, oh) }
        if wirePool != nil || wireOut != nil { VTPixelTransferSessionCreate(allocator: nil, pixelTransferSessionOut: &transfer) }
        try proc.startSession(configuration: cfg)
    }

    static func srConfig(_ r: Obj, _ w: Int, _ h: Int) -> VTSuperResolutionScalerConfiguration? {
        VTSuperResolutionScalerConfiguration(frameWidth: w, frameHeight: h, scaleFactor: Int(num(r, "scale", 4)), inputType: r["still"] as? Bool ?? false ? .image : .video, usePrecomputedFlow: false, qualityPrioritization: .normal, revision: .revision1)
    }

    var info: Obj { ["in": fourcc(srcFmt), "out": fourcc(dstFmt), "wire": fourcc(wire), "before": before, "after": after, "size": [oh, ow]] }

    func pool(_ attrs: [String: Any], _ fmt: OSType, _ w: Int?, _ h: Int?) throws -> CVPixelBufferPool {
        var a = attrs
        a[kCVPixelBufferPixelFormatTypeKey as String] = fmt
        if let w, let h { a[kCVPixelBufferWidthKey as String] = w; a[kCVPixelBufferHeightKey as String] = h }
        if a[kCVPixelBufferIOSurfacePropertiesKey as String] == nil { a[kCVPixelBufferIOSurfacePropertiesKey as String] = [String: Any]() }
        var p: CVPixelBufferPool?
        CVPixelBufferPoolCreate(nil, nil, a as CFDictionary, &p)
        guard let p else { throw Fail("could not create a buffer pool") }
        return p
    }

    func buffer(_ p: CVPixelBufferPool?) throws -> CVPixelBuffer {
        var b: CVPixelBuffer?
        CVPixelBufferPoolCreatePixelBuffer(nil, p!, &b)
        guard let b else { throw Fail("out of video buffers") }
        return b
    }

    // The same tags on the way in and out make the RGB round trip neutral, whatever the file's real colour space is.
    func tag(_ b: CVPixelBuffer) {
        CVBufferSetAttachment(b, kCVImageBufferYCbCrMatrixKey, kCVImageBufferYCbCrMatrix_ITU_R_709_2, .shouldPropagate)
        CVBufferSetAttachment(b, kCVImageBufferColorPrimariesKey, kCVImageBufferColorPrimaries_ITU_R_709_2, .shouldPropagate)
        CVBufferSetAttachment(b, kCVImageBufferTransferFunctionKey, kCVImageBufferTransferFunction_ITU_R_709_2, .shouldPropagate)
    }

    func load(_ r: Obj, _ arena: Arena) throws -> VTFrameProcessorFrame {
        let y = try Arr(r["y"], arena), uv = try Arr(r["uv"], arena)
        guard y.shape == [h, w] else { throw Fail("frame is \(y.shape), expected \(h)x\(w)") }
        let b = try buffer(wirePool ?? srcPool)
        CVPixelBufferLockBaseAddress(b, [])
        for (i, a) in [y, uv].enumerated() {
            let row = a.shape.dropFirst().reduce(1, *) * bytesPer(a.dtype), st = CVPixelBufferGetBytesPerRowOfPlane(b, i)
            let dst = CVPixelBufferGetBaseAddressOfPlane(b, i)!
            for k in 0..<min(a.shape[0], CVPixelBufferGetHeightOfPlane(b, i)) { memcpy(dst + k * st, a.ptr + k * row, min(row, st)) }
        }
        CVPixelBufferUnlockBaseAddress(b, [])
        tag(b)
        var use = b
        if wirePool != nil {
            use = try buffer(srcPool)
            tag(use)
            guard VTPixelTransferSessionTransferImage(transfer!, from: b, to: use) == 0 else { throw Fail("pixel conversion failed") }
        }
        guard let f = VTFrameProcessorFrame(buffer: use, presentationTimeStamp: CMTime(seconds: num(r, "t", 0), preferredTimescale: 90000)) else { throw Fail("frame rejected") }
        return f
    }

    func store(_ f: VTFrameProcessorFrame, _ arena: Arena) throws -> Obj {
        var b = f.buffer
        if wireOut != nil {
            let c = try buffer(wireOut)
            tag(b)
            tag(c)
            guard VTPixelTransferSessionTransferImage(transfer!, from: b, to: c) == 0 else { throw Fail("pixel conversion failed") }
            b = c
        }
        CVPixelBufferLockBaseAddress(b, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(b, .readOnly) }
        let deep = wire == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange || wire == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange
        var res: Obj = [:]
        for i in 0..<2 {
            let ph = CVPixelBufferGetHeightOfPlane(b, i), pw = CVPixelBufferGetWidthOfPlane(b, i), st = CVPixelBufferGetBytesPerRowOfPlane(b, i)
            let row = pw * (deep ? 2 : 1) * (i + 1)
            let (dst, desc) = try arena.alloc(ph * row, shape: i == 0 ? [ph, pw] : [ph, pw, 2], dtype: deep ? "u16" : "u8")
            let src = CVPixelBufferGetBaseAddressOfPlane(b, i)!
            for k in 0..<ph { memcpy(dst + k * row, src + k * st, row) }
            res[i == 0 ? "y" : "uv"] = desc
        }
        return res
    }

    func flowPlane(_ b: CVPixelBuffer, _ arena: Arena) throws -> Obj {
        CVPixelBufferLockBaseAddress(b, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(b, .readOnly) }
        let fw = CVPixelBufferGetWidth(b), fh = CVPixelBufferGetHeight(b), st = CVPixelBufferGetBytesPerRow(b)
        let (dst, desc) = try arena.alloc(fw * fh * 4, shape: [fh, fw, 2], dtype: "f16")
        for k in 0..<fh { memcpy(dst + k * fw * 4, CVPixelBufferGetBaseAddress(b)! + k * st, fw * 4) }
        return desc
    }

    func run(_ p: any VTFrameProcessorParameters) throws {
        let sem = DispatchSemaphore(value: 0)
        nonisolated(unsafe) var err: Error?
        proc.process(parameters: p) { _, e in err = e; sem.signal() }
        sem.wait()
        if let err { throw err }
    }

    func out() throws -> VTFrameProcessorFrame {
        guard let f = VTFrameProcessorFrame(buffer: try buffer(dstPool), presentationTimeStamp: window.first?.presentationTimeStamp ?? .zero) else { throw Fail("output frame rejected") }
        return f
    }

    func bad() -> Fail { Fail("the frame processor rejected its parameters") }

    // One finished frame for kinds that look at neighbours.
    func finish(_ arena: Arena) throws -> Obj {
        let src = window[0], next = Array(window.dropFirst().prefix(after)), dst = try out()
        if kind == "blur" {
            guard let p = VTMotionBlurParameters(sourceFrame: src, nextFrame: next.first, previousFrame: past.last, nextOpticalFlow: nil, previousOpticalFlow: nil, motionBlurStrength: Int(strength), submissionMode: fresh ? .random : .sequential, destinationFrame: dst) else { throw bad() }
            try run(p)
        } else {
            guard let p = VTTemporalNoiseFilterParameters(sourceFrame: src, nextFrames: next, previousFrames: past, destinationFrame: dst, filterStrength: Float(strength), hasDiscontinuity: fresh) else { throw bad() }
            try run(p)
        }
        fresh = false
        let res = try store(dst, arena)
        past.append(src)
        if past.count > before { past.removeFirst(past.count - before) }
        window.removeFirst()
        return res
    }

    func push(_ r: Obj, _ arena: Arena) throws -> [Obj] {
        var res: [Obj] = []
        let cut = r["cut"] as? Bool ?? false
        if cut { res += try flush(arena) }
        let f = try load(r, arena)
        switch kind {
        case "blur", "denoise":
            window.append(f)
            while window.count > after { res.append(try finish(arena)) }
        case "frc":
            if let a = window.first {
                let phases = (r["phases"] as? [Double] ?? []).map { Float($0) }
                if !phases.isEmpty {
                    let dst = try phases.map { _ in try out() }
                    guard let p = VTFrameRateConversionParameters(sourceFrame: a, nextFrame: f, opticalFlow: nil, interpolationPhase: phases, submissionMode: fresh ? .random : .sequential, destinationFrames: dst) else { throw bad() }
                    try run(p)
                    fresh = false
                    res += try dst.map { try store($0, arena) }
                } else { fresh = true }
            }
            window = [f]
        case "flow":
            if let a = window.first {
                let fwd = try buffer(dstPool), back = try buffer(dstPool)
                guard let fl = VTFrameProcessorOpticalFlow(forwardFlow: fwd, backwardFlow: back), let p = VTOpticalFlowParameters(sourceFrame: a, nextFrame: f, submissionMode: fresh ? .random : .sequential, destinationOpticalFlow: fl) else { throw bad() }
                try run(p)
                fresh = false
                res.append(["forward": try flowPlane(fwd, arena), "backward": try flowPlane(back, arena)])
            }
            window = [f]
        case "sr":
            window = [f]
            let dst = try out()
            guard let p = VTSuperResolutionScalerParameters(sourceFrame: f, previousFrame: past.last, previousOutputFrame: lastOut, opticalFlow: nil, submissionMode: fresh ? .random : .sequential, destinationFrame: dst) else { throw bad() }
            try run(p)
            fresh = false
            past = [f]; lastOut = dst
            res.append(try store(dst, arena))
        case "llsr":
            window = [f]
            let dst = try out()
            try run(VTLowLatencySuperResolutionScalerParameters(sourceFrame: f, destinationFrame: dst))
            res.append(try store(dst, arena))
        default: break
        }
        return res
    }

    func flush(_ arena: Arena) throws -> [Obj] {
        var res: [Obj] = []
        if kind == "blur" || kind == "denoise" { while !window.isEmpty { res.append(try finish(arena)) } }
        window = []; past = []; lastOut = nil; fresh = true
        return res
    }
}

final class FrameOps {
    let arena: Arena
    var open: [String: FrameSession] = [:]

    init(_ a: Arena) { arena = a }

    func handle(_ op: String, _ r: Obj) throws -> Obj {
        let id = r["id"] as? String ?? ""
        switch op {
        case "vt.open":
            let s = try FrameSession(r)
            open[id] = s
            return s.info
        case "vt.push", "vt.flush":
            guard let s = open[id] else { throw Fail("no frame session \(id)") }
            return ["frames": op == "vt.push" ? try s.push(r, arena) : try s.flush(arena)]
        case "vt.close":
            open.removeValue(forKey: id)?.proc.endSession()
            return [:]
        case "vt.sr_model":
            guard let c = FrameSession.srConfig(r, Int(num(r, "w", 1280)), Int(num(r, "h", 720))) else { return ["status": "unsupported"] }
            if r["download"] as? Bool ?? false, c.configurationModelStatus != .ready {
                let sem = DispatchSemaphore(value: 0)
                nonisolated(unsafe) var err: Error?
                c.downloadConfigurationModel { err = $0; sem.signal() }
                if sem.wait(timeout: .now() + num(r, "timeout", 600)) == .timedOut { throw Fail("the model download did not finish in time") }
                if let err { throw err }
            }
            let st = switch c.configurationModelStatus { case .ready: "ready"; case .downloading: "downloading"; default: "missing" }
            return ["status": st, "available": Double(c.configurationModelPercentageAvailable)]
        default: throw Fail("unknown op \(op)")
        }
    }
}
