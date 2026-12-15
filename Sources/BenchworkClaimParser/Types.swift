import Foundation

public enum ClaimParserDecodeMode: String, Codable, Equatable, Sendable {
    case cle
    case argmax
}

public struct ClaimParserError: Error, CustomStringConvertible, Sendable {
    public let description: String
    public init(_ description: String) { self.description = description }
}

public struct ParsedToken: Codable, Equatable, Sendable {
    /// 1-based token index inside the claim.
    public let index: Int
    public let word: String
    public let pos: String
    public let bio: String
    /// 0 for root, otherwise 1-based head token index.
    public let head: Int
    public let rel: String

    public init(index: Int, word: String, pos: String, bio: String, head: Int, rel: String) {
        self.index = index
        self.word = word
        self.pos = pos
        self.bio = bio
        self.head = head
        self.rel = rel
    }
}

public struct ClaimParserManifest: Codable, Equatable, Sendable {
    public var modelID: String
    public var schemaVersion: String
    public var model: String
    public var buckets: [Int]
    public var clsID: Int32
    public var sepID: Int32
    public var padID: Int32
    public var unkID: Int32
    public var files: [String: String]
}

public struct ClaimParserLabels: Codable, Equatable, Sendable {
    public var schemaVersion: String
    public var penn_tags: [String]
    public var bio_tags: [String]
    public var dep_rels: [String]
}
