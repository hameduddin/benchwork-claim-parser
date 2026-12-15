// PTNLP — Impl/RoBERTaTokenizerImpl.swift — exact byte-level RoBERTa/GPT-2 BPE tokenizer.
//
// Mirrors HuggingFace `RobertaTokenizerFast` (`pre_tokenizer: ByteLevel(use_regex=true, add_prefix_space=false)`,
// `normalizer: null`) and `train_c2.py:encode_claim_windows` (`(" " + w) if idx > 0 else w` per `ClaimToken`).

import Foundation

struct RoBERTaTokenizerError: Error, CustomStringConvertible {
    let description: String
    init(_ description: String) { self.description = description }
}

final class RoBERTaTokenizerImpl {
    private struct MergePair: Hashable {
        let left: String
        let right: String
    }

    let clsID: Int32
    let sepID: Int32
    let padID: Int32
    let unkID: Int32
    let vocabSize: Int

    private let vocab: [String: Int32]
    private let mergeRanks: [MergePair: Int]
    private let byteToUnicode: [String]
    private let preTokenizer: NSRegularExpression
    private let cacheLock = NSLock()
    private var bpeCache: [String: [Int32]] = [:]
    private let cacheLimit = 8192

    // Exact GPT-2 / RoBERTa ByteLevel pre-tokenizer pattern (`use_regex=true`).
    private static let gpt2Pattern =
        #"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"#

    init(vocabText: String, mergesText: String, clsID: Int32, sepID: Int32, padID: Int32, unkID: Int32) throws {
        var map: [String: Int32] = [:]
        let lines = vocabText.split(separator: "\n", omittingEmptySubsequences: false)
        var count = 0
        for line in lines {
            if count == lines.count - 1 && line.isEmpty { break }
            let token = String(line)
            if map[token] == nil {
                map[token] = Int32(count)
            }
            count += 1
        }
        guard count > 0 else { throw RoBERTaTokenizerError("vocab.txt is empty") }
        guard Int(clsID) < count, Int(sepID) < count, Int(padID) < count, Int(unkID) < count,
            clsID >= 0, sepID >= 0, padID >= 0, unkID >= 0
        else {
            throw RoBERTaTokenizerError("special token IDs out of range for vocab size \(count)")
        }

        var ranks: [MergePair: Int] = [:]
        var rank = 0
        for (lineIdx, rawLine) in mergesText.split(separator: "\n", omittingEmptySubsequences: true).enumerated() {
            let line = rawLine.hasSuffix("\r") ? rawLine.dropLast() : rawLine
            if line.isEmpty { continue }
            // Skip only the optional `#version:` header line; real BPE merges can start with `#` (e.g. `# #`).
            if lineIdx == 0 && line.hasPrefix("#version:") { continue }
            guard let space = line.firstIndex(of: " ") else { continue }
            let left = String(line[..<space])
            let rightStart = line.index(after: space)
            guard rightStart < line.endIndex else { continue }
            let right = String(line[rightStart...])
            let pair = MergePair(left: left, right: right)
            if ranks[pair] == nil {
                ranks[pair] = rank
                rank += 1
            }
        }

        self.vocab = map
        self.vocabSize = count
        self.mergeRanks = ranks
        self.clsID = clsID
        self.sepID = sepID
        self.padID = padID
        self.unkID = unkID
        self.byteToUnicode = Self.makeByteToUnicodeTable()
        do {
            self.preTokenizer = try NSRegularExpression(pattern: Self.gpt2Pattern, options: [])
        } catch {
            throw RoBERTaTokenizerError("failed to compile GPT-2 pre-tokenizer regex: \(error)")
        }
    }

    /// Encodes a sequence of `ClaimToken` surface strings using the exact `train_c2.py:encode_claim_windows`
    /// prefix-space rule: `(" " + w) if idx > 0 else w`, with fallback to `w` and `[unkID]`, capped at `maxWordSubs`.
    func encodeWords(_ words: [String], maxWordSubs: Int) -> [[Int32]] {
        let cap = max(1, maxWordSubs)
        var out: [[Int32]] = []
        out.reserveCapacity(words.count)
        for idx in words.indices {
            let w = words[idx]
            let tokStr = idx > 0 ? (" " + w) : w
            var pieces = encode(tokStr)
            if pieces.isEmpty {
                pieces = encode(w)
                if pieces.isEmpty { pieces = [unkID] }
            }
            if pieces.count > cap {
                pieces = Array(pieces.prefix(cap))
            }
            out.append(pieces)
        }
        return out
    }

    /// Encodes a single string without adding special tokens (`add_special_tokens=False`).
    func encode(_ text: String) -> [Int32] {
        guard !text.isEmpty else { return [] }
        let ns = text as NSString
        let matches = preTokenizer.matches(in: text, options: [], range: NSRange(location: 0, length: ns.length))
        guard !matches.isEmpty else { return [] }

        var ids: [Int32] = []
        ids.reserveCapacity(matches.count * 2)
        for m in matches {
            let piece = ns.substring(with: m.range)
            ids.append(contentsOf: encodePiece(piece))
        }
        return ids
    }

    private func encodePiece(_ piece: String) -> [Int32] {
        cacheLock.lock()
        if let hit = bpeCache[piece] {
            cacheLock.unlock()
            return hit
        }
        cacheLock.unlock()

        var word: [String] = []
        word.reserveCapacity(piece.utf8.count)
        for b in piece.utf8 {
            word.append(byteToUnicode[Int(b)])
        }

        if word.count > 1 {
            word = applyBPE(word)
        }

        let ids = word.map { vocab[$0] ?? unkID }
        cacheLock.lock()
        if bpeCache.count >= cacheLimit {
            bpeCache.removeAll(keepingCapacity: true)
        }
        bpeCache[piece] = ids
        cacheLock.unlock()
        return ids
    }

    private func applyBPE(_ initial: [String]) -> [String] {
        var word = initial
        while word.count > 1 {
            var bestRank = Int.max
            var bestLeft = ""
            var bestRight = ""
            for i in 0..<(word.count - 1) {
                let pair = MergePair(left: word[i], right: word[i + 1])
                if let r = mergeRanks[pair], r < bestRank {
                    bestRank = r
                    bestLeft = pair.left
                    bestRight = pair.right
                }
            }
            if bestRank == Int.max { break }

            var merged: [String] = []
            merged.reserveCapacity(word.count)
            var i = 0
            while i < word.count {
                if i + 1 < word.count && word[i] == bestLeft && word[i + 1] == bestRight {
                    merged.append(bestLeft + bestRight)
                    i += 2
                } else {
                    merged.append(word[i])
                    i += 1
                }
            }
            word = merged
        }
        return word
    }

    /// Standard GPT-2 / RoBERTa reversible byte-to-Unicode-scalar table (256 entries).
    private static func makeByteToUnicodeTable() -> [String] {
        var direct = [Bool](repeating: false, count: 256)
        for b in 33...126 { direct[b] = true }
        for b in 161...172 { direct[b] = true }
        for b in 174...255 { direct[b] = true }

        var table = [String](repeating: "", count: 256)
        var extra = 0
        for b in 0..<256 {
            let scalarValue = direct[b] ? b : (256 + extra)
            if !direct[b] { extra += 1 }
            table[b] = String(UnicodeScalar(scalarValue)!)
        }
        return table
    }
}
