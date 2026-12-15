import Foundation
import XCTest
@testable import BenchworkClaimParser

final class ClaimParserTests: XCTestCase {
    private func repoRoot() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    func testCoreMLParseClaim() throws {
        let coremlDir = repoRoot().appendingPathComponent("weights/coreml")
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: coremlDir.appendingPathComponent("manifest.json").path),
            "weights/coreml not staged"
        )
        let parser = try ClaimParser(directory: coremlDir)
        let words = ["A", "method", "comprising", ":", "receiving", "a", "signal", "at", "a", "processor", "."]
        let tokens = try parser.parse(words, decode: .cle)
        XCTAssertEqual(tokens.count, words.count)
        XCTAssertEqual(tokens.filter { $0.head == 0 }.count, 1)
        XCTAssertEqual(tokens[1].pos, "NN")
        XCTAssertTrue(tokens[1].bio.hasSuffix("NP"))

        // Determinism check
        let tokens2 = try parser.parse(words, decode: .cle)
        XCTAssertEqual(tokens, tokens2)
    }
}
