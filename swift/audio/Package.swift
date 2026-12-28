// swift-tools-version:6.0
import PackageDescription

let package = Package(
    name: "fw-audio",
    platforms: [.macOS("15.0")],
    targets: [
        .executableTarget(name: "fw-audio", path: "Sources/fw-audio", swiftSettings: [.swiftLanguageMode(.v5)])
    ]
)
