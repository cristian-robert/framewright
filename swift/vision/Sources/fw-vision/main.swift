// fw-vision: Apple Vision, Core ML and VTFrameProcessor for the Python tools.
// Protocol: one JSON object per line on stdin and stdout. Pixels and tensors travel through one shared-memory arena
// whose file descriptor the parent passes in; arrays are described as {off, shape, dtype}.

import CoreML
import CoreVideo
import Foundation

struct Fail: Error { let msg: String; init(_ m: String) { msg = m } }

typealias Obj = [String: Any]

final class Arena {
    let base: UnsafeMutableRawPointer
    let size: Int
    let outStart: Int
    var cursor = 0

    init(fd: Int32, size: Int) throws {
        guard let p = mmap(nil, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0), p != MAP_FAILED else { throw Fail("mmap failed: \(errno)") }
        base = p
        self.size = size
        outStart = size / 2
        cursor = outStart
    }

    func reset() { cursor = outStart }

    func alloc(_ bytes: Int, shape: [Int], dtype: String) throws -> (UnsafeMutableRawPointer, Obj) {
        let off = (cursor + 4095) & ~4095
        guard off + bytes <= size else { throw Fail("result too large for the shared buffer") }
        cursor = off + bytes
        return (base + off, ["off": off, "shape": shape, "dtype": dtype])
    }
}

struct Arr {
    let ptr: UnsafeMutableRawPointer
    let shape: [Int]
    let dtype: String

    init(_ a: Any?, _ arena: Arena) throws {
        guard let o = a as? Obj, let off = o["off"] as? Int, let s = o["shape"] as? [Int], let d = o["dtype"] as? String else { throw Fail("bad array") }
        guard off >= 0, off + s.reduce(1, *) * bytesPer(d) <= arena.size else { throw Fail("array outside the shared buffer") }
        ptr = arena.base + off
        shape = s
        dtype = d
    }

    var count: Int { shape.reduce(1, *) }
}

func bytesPer(_ d: String) -> Int { ["u8": 1, "u16": 2, "f16": 2, "i32": 4, "f32": 4][d] ?? 4 }

func num(_ o: Obj, _ k: String, _ d: Double) -> Double { (o[k] as? NSNumber)?.doubleValue ?? d }

// BGRA pixels wrapped without a copy; valid only while the request is handled.
func wrapBGRA(_ a: Arr) throws -> CVPixelBuffer {
    guard a.shape.count == 3, a.shape[2] == 4 else { throw Fail("image must be H x W x 4") }
    var pb: CVPixelBuffer?
    CVPixelBufferCreateWithBytes(nil, a.shape[1], a.shape[0], kCVPixelFormatType_32BGRA, a.ptr, a.shape[1] * 4, nil, nil, nil, &pb)
    guard let b = pb else { throw Fail("could not wrap image") }
    CVBufferSetAttachment(b, kCVImageBufferColorPrimariesKey, kCVImageBufferColorPrimaries_ITU_R_709_2, .shouldPropagate)
    CVBufferSetAttachment(b, kCVImageBufferTransferFunctionKey, kCVImageBufferTransferFunction_sRGB, .shouldPropagate)
    return b
}

func wrapGray(_ a: Arr) throws -> CVPixelBuffer {
    guard a.shape.count == 2, a.dtype == "u8" else { throw Fail("mask must be H x W bytes") }
    var pb: CVPixelBuffer?
    CVPixelBufferCreateWithBytes(nil, a.shape[1], a.shape[0], kCVPixelFormatType_OneComponent8, a.ptr, a.shape[1], nil, nil, nil, &pb)
    guard let b = pb else { throw Fail("could not wrap mask") }
    return b
}

func copyMask(_ pb: CVPixelBuffer, _ arena: Arena) throws -> Obj {
    CVPixelBufferLockBaseAddress(pb, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
    let w = CVPixelBufferGetWidth(pb), h = CVPixelBufferGetHeight(pb), stride = CVPixelBufferGetBytesPerRow(pb)
    let fmt = CVPixelBufferGetPixelFormatType(pb)
    guard let src = CVPixelBufferGetBaseAddress(pb) else { throw Fail("empty mask") }
    let (d, bpp): (String, Int) = switch fmt {
    case kCVPixelFormatType_OneComponent8: ("u8", 1)
    case kCVPixelFormatType_OneComponent16Half: ("f16", 2)
    case kCVPixelFormatType_OneComponent32Float: ("f32", 4)
    default: throw Fail("unexpected mask format \(fmt)")
    }
    let (dst, desc) = try arena.alloc(w * h * bpp, shape: [h, w], dtype: d)
    for y in 0..<h { memcpy(dst + y * w * bpp, src + y * stride, w * bpp) }
    return desc
}

setvbuf(stdout, nil, _IOFBF, 1 << 16)
signal(SIGPIPE, SIG_IGN)
guard CommandLine.arguments.count >= 3, let fd = Int32(CommandLine.arguments[1]), let size = Int(CommandLine.arguments[2]) else {
    FileHandle.standardError.write("usage: fw-vision <shared memory fd> <bytes>   (started by framewright)\n".data(using: .utf8)!)
    exit(2)
}

let arena: Arena
do { arena = try Arena(fd: fd, size: size) } catch { print("{\"error\":\"\(error)\"}"); exit(1) }
let vision = VisionOps(arena)
let models = ModelOps(arena)
let frames = FrameOps(arena)

func handle(_ r: Obj) throws -> Obj {
    let op = r["op"] as? String ?? ""
    if op == "ping" { return ["pid": Int(getpid())] }
    if op.hasPrefix("ml.") { return try models.handle(op, r) }
    if op.hasPrefix("vt.") { return try frames.handle(op, r) }
    return try vision.handle(op, r)
}

while let line = readLine(strippingNewline: true) {
    autoreleasepool {
        arena.reset()
        var out: Obj
        do {
            guard let r = try JSONSerialization.jsonObject(with: Data(line.utf8)) as? Obj else { throw Fail("bad request") }
            out = try handle(r)
        } catch let e as Fail {
            out = ["error": e.msg]
        } catch {
            let n = error as NSError
            let under = (n.userInfo[NSUnderlyingErrorKey] as? NSError).map { " (\($0.localizedDescription))" } ?? ""
            out = ["error": "\(n.localizedDescription) [\(n.domain) \(n.code)]\(under)"]
        }
        let d = (try? JSONSerialization.data(withJSONObject: out)) ?? Data("{\"error\":\"unserialisable result\"}".utf8)
        d.withUnsafeBytes { _ = fwrite($0.baseAddress, 1, d.count, stdout) }
        fputc(10, stdout)
        fflush(stdout)
    }
}
