// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "BenchworkClaimParser",
    platforms: [.macOS(.v13), .iOS(.v16)],
    products: [
        .library(name: "BenchworkClaimParser", targets: ["BenchworkClaimParser"]),
    ],
    targets: [
        .target(name: "BenchworkClaimParser"),
        .testTarget(
            name: "BenchworkClaimParserTests",
            dependencies: ["BenchworkClaimParser"]
        ),
    ]
)
