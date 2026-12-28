// swift-tools-version:6.0
import PackageDescription

let package = Package(
    name: "fw-vision",
    platforms: [.macOS("26.0")],
    targets: [
        .executableTarget(name: "fw-vision", path: "Sources/fw-vision", swiftSettings: [.swiftLanguageMode(.v5)])
    ]
)
