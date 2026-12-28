import CoreML
import CoreVideo
import Foundation

final class ModelOps {
    let arena: Arena
    var loaded: [String: MLModel] = [:]

    init(_ a: Arena) { arena = a }

    func handle(_ op: String, _ r: Obj) throws -> Obj {
        let id = r["id"] as? String ?? ""
        switch op {
        case "ml.load":
            guard let path = r["path"] as? String else { throw Fail("ml.load needs path") }
            let cfg = MLModelConfiguration()
            cfg.computeUnits = ["cpu": .cpuOnly, "gpu": .cpuAndGPU, "ane": .cpuAndNeuralEngine, "all": .all][r["units"] as? String ?? "all"] ?? .all
            cfg.allowLowPrecisionAccumulationOnGPU = true
            var url = URL(fileURLWithPath: path)
            if url.pathExtension != "mlmodelc" {
                let keep = url.deletingPathExtension().appendingPathExtension("mlmodelc")
                if !FileManager.default.fileExists(atPath: keep.path) {
                    let tmp = try compile(url)
                    try? FileManager.default.removeItem(at: keep)
                    try FileManager.default.moveItem(at: tmp, to: keep)
                }
                url = keep
            }
            let m = try MLModel(contentsOf: url, configuration: cfg)
            loaded[id] = m
            let d = m.modelDescription
            return ["inputs": d.inputDescriptionsByName.mapValues(describe), "outputs": d.outputDescriptionsByName.mapValues(describe)]
        case "ml.unload":
            loaded[id] = nil
            return [:]
        case "ml.run":
            guard let m = loaded[id] else { throw Fail("model \(id) is not loaded") }
            var feats: [String: MLFeatureValue] = [:]
            for (name, v) in r["inputs"] as? Obj ?? [:] {
                let a = try Arr(v, arena)
                let want = m.modelDescription.inputDescriptionsByName[name]
                if want?.type == .image { feats[name] = MLFeatureValue(pixelBuffer: a.shape.count == 2 ? try wrapGray(a) : try wrapBGRA(a)); continue }
                feats[name] = MLFeatureValue(multiArray: try multi(a))
            }
            let out = try m.prediction(from: MLDictionaryFeatureProvider(dictionary: feats))
            var res: Obj = [:]
            let keep = r["outputs"] as? [String]
            for n in out.featureNames where keep == nil || keep!.contains(n) {
                guard let v = out.featureValue(for: n) else { continue }
                if let pb = v.imageBufferValue { res[n] = try image(pb) } else if let ma = v.multiArrayValue { res[n] = try copy(ma) } else if v.type == .double || v.type == .int64 { res[n] = v.type == .double ? v.doubleValue : Double(v.int64Value) }
            }
            return ["outputs": res]
        default: throw Fail("unknown op \(op)")
        }
    }

    func compile(_ url: URL) throws -> URL {
        let sem = DispatchSemaphore(value: 0)
        nonisolated(unsafe) var res: Result<URL, Error>?
        MLModel.compileModel(at: url) { res = $0; sem.signal() }
        sem.wait()
        return try res!.get()
    }

    func describe(_ d: MLFeatureDescription) -> Any {
        if let c = d.multiArrayConstraint { return ["shape": c.shape.map(\.intValue), "dtype": c.dataType.rawValue] }
        if let c = d.imageConstraint { return ["image": [c.pixelsHigh, c.pixelsWide]] }
        return ["type": d.type.rawValue]
    }

    func multi(_ a: Arr) throws -> MLMultiArray {
        guard let t: MLMultiArrayDataType = ["f32": .float32, "f16": .float16, "i32": .int32][a.dtype] else { throw Fail("tensor type \(a.dtype) is not supported") }
        var strides = [Int](repeating: 1, count: a.shape.count)
        for i in stride(from: a.shape.count - 2, through: 0, by: -1) { strides[i] = strides[i + 1] * a.shape[i + 1] }
        return try MLMultiArray(dataPointer: a.ptr, shape: a.shape.map { NSNumber(value: $0) }, dataType: t, strides: strides.map { NSNumber(value: $0) })
    }

    func image(_ pb: CVPixelBuffer) throws -> Obj {
        if CVPixelBufferGetPixelFormatType(pb) != kCVPixelFormatType_32BGRA { return try copyMask(pb, arena) }
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        let w = CVPixelBufferGetWidth(pb), h = CVPixelBufferGetHeight(pb), st = CVPixelBufferGetBytesPerRow(pb)
        let (dst, desc) = try arena.alloc(w * h * 4, shape: [h, w, 4], dtype: "u8")
        let src = CVPixelBufferGetBaseAddress(pb)!
        for y in 0..<h { memcpy(dst + y * w * 4, src + y * st, w * 4) }
        return desc
    }

    // Core ML may pad rows, so copy with its strides into a packed array.
    func copy(_ ma: MLMultiArray) throws -> Obj {
        let shape = ma.shape.map(\.intValue)
        let n = shape.reduce(1, *)
        let (d, bpp): (String, Int) = switch ma.dataType {
        case .float32: ("f32", 4)
        case .float16: ("f16", 2)
        case .int32: ("i32", 4)
        default: throw Fail("model output type is not supported")
        }
        let (dst, desc) = try arena.alloc(n * bpp, shape: shape, dtype: d)
        ma.withUnsafeBytes { src in
            let st = ma.strides.map(\.intValue)
            var packed = 1
            var tight = true
            for i in stride(from: shape.count - 1, through: 0, by: -1) {
                if shape[i] > 1 && st[i] != packed { tight = false }
                packed *= shape[i]
            }
            if tight { memcpy(dst, src.baseAddress!, n * bpp); return }
            // innermost dimension that is contiguous is copied row by row
            let last = shape.count - 1
            let row = shape[last], rowStride = st[last]
            var idx = [Int](repeating: 0, count: max(0, last))
            var o = 0
            while o < n {
                var s = 0
                for i in 0..<last { s += idx[i] * st[i] }
                if rowStride == 1 { memcpy(dst + o * bpp, src.baseAddress! + s * bpp, row * bpp) } else { for k in 0..<row { memcpy(dst + (o + k) * bpp, src.baseAddress! + (s + k * rowStride) * bpp, bpp) } }
                o += row
                var i = last - 1
                while i >= 0 { idx[i] += 1; if idx[i] < shape[i] { break }; idx[i] = 0; i -= 1 }
            }
        }
        return desc
    }
}
