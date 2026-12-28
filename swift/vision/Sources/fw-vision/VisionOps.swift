import CoreMedia
import CoreVideo
import Foundation
import Vision

final class VisionOps {
    let arena: Arena
    var person: [String: VNGeneratePersonSegmentationRequest] = [:]
    var track: [String: (VNSequenceRequestHandler, VNTrackObjectRequest)] = [:]
    var clock = 0

    init(_ a: Arena) { arena = a }

    func handle(_ op: String, _ r: Obj) throws -> Obj {
        switch op {
        case "vision": return try analyse(r)
        case "langs":
            let q = VNRecognizeTextRequest()
            q.recognitionLevel = .accurate
            return ["langs": try q.supportedRecognitionLanguages()]
        case "person": return try personMask(r)
        case "person.end":
            person[r["sid"] as? String ?? ""] = nil
            return [:]
        case "instances": return try instances(r)
        case "track": return try trackBox(r)
        case "track.end":
            track[r["sid"] as? String ?? ""] = nil
            return [:]
        default: throw Fail("unknown op \(op)")
        }
    }

    func box(_ b: CGRect) -> [Double] { [b.minX, 1 - b.maxY, b.maxX, 1 - b.minY].map { Double($0) } }

    func analyse(_ r: Obj) throws -> Obj {
        let img = try wrapBGRA(Arr(r["img"], arena))
        let size = CGSize(width: CVPixelBufferGetWidth(img), height: CVPixelBufferGetHeight(img))
        let h = VNImageRequestHandler(cvPixelBuffer: img, options: [:])
        let todo = Set(r["do"] as? [String] ?? [])
        var reqs: [VNRequest] = []
        let marks = VNDetectFaceLandmarksRequest(), quality = VNDetectFaceCaptureQualityRequest(), text = VNRecognizeTextRequest()
        let att = VNGenerateAttentionBasedSaliencyImageRequest(), obj = VNGenerateObjectnessBasedSaliencyImageRequest()
        let aes = VNCalculateImageAestheticsScoresRequest(), hum = VNDetectHumanRectanglesRequest(), cls = VNClassifyImageRequest()
        hum.upperBodyOnly = false
        var out: Obj = [:]
        if todo.contains("faces") {
            let rects = VNDetectFaceRectanglesRequest()
            var found: [VNFaceObservation] = []
            // tiles find faces that are too small in the whole frame
            for t in r["tiles"] as? [[Double]] ?? [[0, 0, 1, 1]] {
                rects.regionOfInterest = CGRect(x: t[0], y: 1 - t[3], width: t[2] - t[0], height: t[3] - t[1])
                try h.perform([rects])
                for f in rects.results ?? [] {
                    let b = f.boundingBox
                    let full = CGRect(x: rects.regionOfInterest.minX + b.minX * rects.regionOfInterest.width, y: rects.regionOfInterest.minY + b.minY * rects.regionOfInterest.height, width: b.width * rects.regionOfInterest.width, height: b.height * rects.regionOfInterest.height)
                    let o = VNFaceObservation(requestRevision: f.requestRevision, boundingBox: full, roll: f.roll, yaw: f.yaw, pitch: f.pitch)
                    let clash = found.firstIndex { g in
                        let i = g.boundingBox.intersection(full)
                        return !i.isNull && i.width * i.height > 0.4 * min(g.boundingBox.width * g.boundingBox.height, full.width * full.height)
                    }
                    if clash == nil { found.append(o) }
                }
            }
            if !found.isEmpty {
                marks.inputFaceObservations = found
                quality.inputFaceObservations = found
                reqs += [marks, quality]
            } else { out["faces"] = [Any]() }
        }
        if todo.contains("text") {
            text.recognitionLevel = (r["fast"] as? Bool ?? false) ? .fast : .accurate
            if let l = r["langs"] as? [String], !l.isEmpty { text.recognitionLanguages = l } else { text.automaticallyDetectsLanguage = true }
            text.usesLanguageCorrection = r["correct"] as? Bool ?? true
            text.minimumTextHeight = Float(num(r, "min_height", 0))
            reqs.append(text)
        }
        if todo.contains("attention") { reqs.append(att) }
        if todo.contains("objects") { reqs.append(obj) }
        if todo.contains("aesthetics") { reqs.append(aes) }
        if todo.contains("humans") { reqs.append(hum) }
        if todo.contains("classify") { reqs.append(cls) }
        if !reqs.isEmpty { try h.perform(reqs) }

        if todo.contains("faces"), out["faces"] == nil {
            let q = (quality as VNRequest).results as? [VNFaceObservation] ?? []
            let faces = (marks as VNRequest).results as? [VNFaceObservation] ?? []
            // the two requests may return the faces in different orders
            func apart(_ a: CGRect, _ b: CGRect) -> CGFloat { abs(a.midX - b.midX) + abs(a.midY - b.midY) + abs(a.width - b.width) }
            out["faces"] = faces.map { f -> Obj in
                var o: Obj = ["box": box(f.boundingBox), "conf": Double(f.confidence), "roll": f.roll?.doubleValue ?? 0, "yaw": f.yaw?.doubleValue ?? 0, "pitch": f.pitch?.doubleValue ?? 0]
                let same = q.min { apart($0.boundingBox, f.boundingBox) < apart($1.boundingBox, f.boundingBox) }
                if let same, apart(same.boundingBox, f.boundingBox) < 0.5 * f.boundingBox.width, let c = same.faceCaptureQuality { o["quality"] = Double(c) }
                if let l = f.landmarks {
                    var m: Obj = [:]
                    for (k, reg) in [("left_eye", l.leftEye), ("right_eye", l.rightEye), ("left_brow", l.leftEyebrow), ("right_brow", l.rightEyebrow), ("nose", l.nose), ("nose_crest", l.noseCrest), ("outer_lips", l.outerLips), ("inner_lips", l.innerLips), ("contour", l.faceContour), ("left_pupil", l.leftPupil), ("right_pupil", l.rightPupil)] {
                        guard let reg else { continue }
                        m[k] = reg.pointsInImage(imageSize: size).map { [Double($0.x / size.width), Double(1 - $0.y / size.height)] }
                    }
                    o["marks"] = m
                    o["marks_conf"] = Double(l.confidence)
                }
                return o
            }
        }
        if todo.contains("text") {
            out["text"] = (text.results ?? []).compactMap { o -> Obj? in
                guard let c = o.topCandidates(1).first else { return nil }
                let q = [o.topLeft, o.topRight, o.bottomRight, o.bottomLeft].map { [Double($0.x), Double(1 - $0.y)] }
                var words: [Any] = []
                if r["words"] as? Bool ?? false {
                    c.string.enumerateSubstrings(in: c.string.startIndex..., options: .byWords) { w, range, _, _ in
                        if let w, let b = try? c.boundingBox(for: range) { words.append([w, self.box(b.boundingBox)]) }
                    }
                }
                return ["text": c.string, "conf": Double(c.confidence), "box": box(o.boundingBox), "quad": q, "words": words]
            }
        }
        for (k, q) in [("attention", att.results?.first), ("objects", obj.results?.first)] where todo.contains(k) {
            if let s = q { out[k] = ["map": try copyMask(s.pixelBuffer, arena), "boxes": (s.salientObjects ?? []).map { box($0.boundingBox) }] as Obj }
        }
        if todo.contains("aesthetics"), let a = aes.results?.first { out["aesthetics"] = ["score": Double(a.overallScore), "utility": a.isUtility] as Obj }
        if todo.contains("humans") { out["humans"] = (hum.results ?? []).map { ["box": box($0.boundingBox), "conf": Double($0.confidence)] as Obj } }
        if todo.contains("classify") { out["classes"] = (cls.results ?? []).filter { $0.confidence > 0.2 }.prefix(12).map { [$0.identifier, Double($0.confidence)] as [Any] } }
        return out
    }

    func personMask(_ r: Obj) throws -> Obj {
        let sid = r["sid"] as? String ?? ""
        let q: VNGeneratePersonSegmentationRequest
        if let old = person[sid] { q = old } else {
            q = VNGeneratePersonSegmentationRequest()
            q.qualityLevel = ["fast": .fast, "balanced": .balanced, "accurate": .accurate][r["quality"] as? String ?? "accurate"] ?? .accurate
            q.outputPixelFormat = kCVPixelFormatType_OneComponent8
            if !sid.isEmpty { person[sid] = q }
        }
        let img = try wrapBGRA(Arr(r["img"], arena))
        clock += 1
        // the stateful request smooths over time, which needs presentation times
        var sb: CMSampleBuffer?
        var fd: CMFormatDescription?
        CMVideoFormatDescriptionCreateForImageBuffer(allocator: nil, imageBuffer: img, formatDescriptionOut: &fd)
        var ti = CMSampleTimingInfo(duration: .invalid, presentationTimeStamp: CMTime(seconds: num(r, "t", Double(clock) / 30), preferredTimescale: 90000), decodeTimeStamp: .invalid)
        CMSampleBufferCreateReadyWithImageBuffer(allocator: nil, imageBuffer: img, formatDescription: fd!, sampleTiming: &ti, sampleBufferOut: &sb)
        guard let sb else { throw Fail("could not time the frame") }
        try VNImageRequestHandler(cmSampleBuffer: sb, options: [:]).perform([q])
        guard let m = q.results?.first else { throw Fail("no segmentation result") }
        return ["mask": try copyMask(m.pixelBuffer, arena)]
    }

    func instances(_ r: Obj) throws -> Obj {
        let img = try wrapBGRA(Arr(r["img"], arena))
        let h = VNImageRequestHandler(cvPixelBuffer: img, options: [:])
        let res: VNInstanceMaskObservation?
        if r["people"] as? Bool ?? false {
            let q = VNGeneratePersonInstanceMaskRequest()
            try h.perform([q])
            res = q.results?.first
        } else {
            let q = VNGenerateForegroundInstanceMaskRequest()
            try h.perform([q])
            res = q.results?.first
        }
        guard let o = res else { return ["masks": [Any]()] }
        var masks: [Any] = []
        for i in o.allInstances { masks.append(try copyMask(try o.generateScaledMaskForImage(forInstances: IndexSet(integer: i), from: h), arena)) }
        return ["masks": masks]
    }

    func trackBox(_ r: Obj) throws -> Obj {
        let sid = r["sid"] as? String ?? ""
        let img = try wrapBGRA(Arr(r["img"], arena))
        if let b = r["box"] as? [Double] {
            let o = VNDetectedObjectObservation(boundingBox: CGRect(x: b[0], y: 1 - b[3], width: b[2] - b[0], height: b[3] - b[1]))
            let q = VNTrackObjectRequest(detectedObjectObservation: o)
            q.trackingLevel = .accurate
            track[sid] = (VNSequenceRequestHandler(), q)
        }
        guard let (h, q) = track[sid] else { throw Fail("start tracking with a box") }
        try h.perform([q], on: img)
        guard let o = q.results?.first as? VNDetectedObjectObservation else { return ["conf": 0.0] }
        q.inputObservation = o
        return ["box": box(o.boundingBox), "conf": Double(o.confidence)]
    }
}
