// fw-audio: Apple audio frameworks for Framewright. Every line on stdout is one JSON object.
//   fw-audio isolate in.wav out.wav [--mode voice|high_quality] [--amount 0..100]
//   fw-audio classify in.wav [--window 1.0] [--overlap 0.5] [--min 0.2]
//   fw-audio labels
import Foundation

setvbuf(stdout, nil, _IOLBF, 0)

func emit(_ d: [String: Any]) {
    let data = try! JSONSerialization.data(withJSONObject: d, options: [.sortedKeys, .withoutEscapingSlashes])
    print(String(data: data, encoding: .utf8)!)
}

func fail(_ m: String) -> Never {
    emit(["error": m])
    exit(1)
}

var args = Array(CommandLine.arguments.dropFirst())
guard !args.isEmpty else { fail("usage: fw-audio isolate|classify|labels ...") }
let command = args.removeFirst()
var options: [String: String] = [:]
var files: [String] = []
var i = 0
while i < args.count {
    if args[i].hasPrefix("--"), i + 1 < args.count {
        options[String(args[i].dropFirst(2))] = args[i + 1]
        i += 2
    } else {
        files.append(args[i])
        i += 1
    }
}

func number(_ key: String, _ fallback: Double) -> Double {
    guard let s = options[key] else { return fallback }
    guard let v = Double(s) else { fail("--\(key) needs a number") }
    return v
}

func file(_ n: Int) -> URL {
    guard files.count > n else { fail("missing file argument") }
    return URL(fileURLWithPath: files[n])
}

do {
    switch command {
    case "isolate": try isolate(input: file(0), output: file(1), highQuality: options["mode"] == "high_quality", amount: Float(number("amount", 100)))
    case "classify": try classify(input: file(0), window: number("window", 1), overlap: number("overlap", 0.5), minimum: number("min", 0.2))
    case "labels": try labels()
    default: fail("unknown command \(command)")
    }
} catch {
    fail("\(error.localizedDescription) (\((error as NSError).domain) \((error as NSError).code))")
}
