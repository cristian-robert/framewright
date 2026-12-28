import AVFoundation
import SoundAnalysis

private final class Observer: NSObject, SNResultsObserving {
    let minimum: Double
    let duration: Double
    var problem: Error?
    var shown = 0.0

    init(minimum: Double, duration: Double) {
        self.minimum = minimum
        self.duration = duration
    }

    func request(_ request: SNRequest, didProduce result: SNResult) {
        guard let r = result as? SNClassificationResult else { return }
        var scores: [String: Double] = [:]
        for c in r.classifications where c.confidence >= minimum { scores[c.identifier] = (c.confidence * 1000).rounded() / 1000 }
        emit(["t0": r.timeRange.start.seconds, "t1": r.timeRange.end.seconds, "scores": scores])
        if r.timeRange.end.seconds > shown + duration / 50 {
            shown = r.timeRange.end.seconds
            emit(["progress": min(1, shown / max(duration, 0.01))])
        }
    }

    func request(_ request: SNRequest, didFailWithError error: Error) { problem = error }
}

func classify(input: URL, window: Double, overlap: Double, minimum: Double) throws {
    let request = try SNClassifySoundRequest(classifierIdentifier: .version1)
    request.windowDuration = CMTime(seconds: window, preferredTimescale: 48000)
    request.overlapFactor = overlap
    let analyzer = try SNAudioFileAnalyzer(url: input)
    let f = try AVAudioFile(forReading: input)
    let watch = Observer(minimum: minimum, duration: Double(f.length) / f.processingFormat.sampleRate)
    try analyzer.add(request, withObserver: watch)
    analyzer.analyze()
    if let e = watch.problem { throw e }
    emit(["done": true])
}

func labels() throws {
    emit(["labels": try SNClassifySoundRequest(classifierIdentifier: .version1).knownClassifications.sorted()])
}
