// PTNLP — Impl/C2WindowingImpl.swift — `(preamble + element)` claim window builder & single-root stitcher.
//
// Mirrors `tools/c2-parser/schema.py:split_claim_elements` and `tools/c2-parser/train_c2.py:encode_claim_windows`
// so claims exceeding `maxSubwords` (512) are segmented identically to training and stitched into a single-root,
// cycle-free claim parse.

import Foundation

struct C2ClaimWindow: Equatable {
    /// Subword token IDs including leading `clsID` and trailing `sepID`.
    let inputIDs: [Int32]
    /// Subword index of each word slot (`wordFirst[0] == 0` for ROOT, `wordFirst[1...]` for each word in `origIndices`).
    let wordFirst: [Int32]
    /// Original 0-based claim token indices corresponding to word slots `1...origIndices.count`.
    let origIndices: [Int]
    /// Parallel to `origIndices`: `true` iff this window is the first window scoring that claim token.
    let isScored: [Bool]
}

struct C2WindowPrediction {
    let posIDs: [Int]
    let bioIDs: [Int]
    /// 0 = ROOT, `1...window.origIndices.count` = local 1-based word slot within this window.
    let localHeads: [Int]
    let relIDs: [Int]
}

struct C2StitchedToken: Equatable {
    let pos: String
    let bio: String
    /// 0 = ROOT, `1...N` = 1-based global claim token index.
    let head: Int
    let rel: String
}

enum C2WindowingImpl {
    static let overlapTokens = 24
    private static let transitions: Set<String> = ["comprising", "consisting", "including", "having"]

    /// Mirrors `tools/c2-parser/schema.py:split_claim_elements` verbatim.
    static func splitClaimElements(_ words: [String]) -> (preamble: [Int], elements: [[Int]]) {
        let n = words.count
        if n == 0 { return ([], []) }
        let low = words.map { $0.lowercased() }
        var preambleEnd = 0
        let scanCap = min(n, 80)
        for i in 0..<scanCap {
            if words[i] == ":" {
                preambleEnd = i + 1
                break
            }
            if transitions.contains(low[i]) {
                if i + 1 < n && (words[i + 1] == ":" || words[i + 1] == ",") {
                    preambleEnd = i + 2
                } else {
                    preambleEnd = i + 1
                }
                break
            }
        }
        let preamble = Array(0..<preambleEnd)
        if preambleEnd >= n { return (preamble, []) }

        var elements: [[Int]] = []
        var cur: [Int] = []
        for i in preambleEnd..<n {
            cur.append(i)
            if words[i] == ";" {
                elements.append(cur)
                cur = []
            }
        }
        if !cur.isEmpty {
            elements.append(cur)
        }
        return (preamble, elements)
    }

    /// Mirrors `tools/c2-parser/train_c2.py:encode_claim_windows` verbatim.
    static func encodeClaimWindows(
        words: [String], tokenizer: RoBERTaTokenizerImpl, maxSubwords: Int
    ) -> [C2ClaimWindow] {
        guard !words.isEmpty else { return [] }
        let budget = max(4, maxSubwords - 2)
        let preCap = min(budget - 1, max(1, budget / 3))
        let maxWordSubs = max(1, budget - preCap)

        let piecesPerWord = tokenizer.encodeWords(words, maxWordSubs: maxWordSubs)
        let totalSubs = piecesPerWord.reduce(0) { $0 + $1.count }
        if totalSubs <= budget {
            let allIdx = Array(0..<words.count)
            let allScored = Array(repeating: true, count: words.count)
            return [
                buildWindow(
                    piecesPerWord: piecesPerWord, origIndices: allIdx, isScored: allScored, tokenizer: tokenizer)
            ]
        }

        let (preamble, rawElements) = splitClaimElements(words)
        var elements = rawElements
        var preKept: [Int] = []
        var preSubs = 0
        for idx in preamble {
            let plen = piecesPerWord[idx].count
            if preSubs + plen > preCap { break }
            preKept.append(idx)
            preSubs += plen
        }
        if preKept.count < preamble.count {
            let tail = Array(preamble[preKept.count...])
            elements.insert(tail, at: 0)
        }

        var windows: [C2ClaimWindow] = []
        var scoredSoFar = [Bool](repeating: false, count: words.count)

        func emit(_ winIndices: [Int]) {
            var scoredFlags: [Bool] = []
            scoredFlags.reserveCapacity(winIndices.count)
            var anyNew = false
            for idx in winIndices {
                if !scoredSoFar[idx] {
                    scoredSoFar[idx] = true
                    scoredFlags.append(true)
                    anyNew = true
                } else {
                    scoredFlags.append(false)
                }
            }
            guard anyNew else { return }
            windows.append(
                buildWindow(
                    piecesPerWord: piecesPerWord, origIndices: winIndices, isScored: scoredFlags, tokenizer: tokenizer))
        }

        var curBody: [Int] = []
        var curSubs = preSubs
        for elem in elements {
            let esubs = elem.reduce(0) { $0 + piecesPerWord[$1].count }
            if !curBody.isEmpty && curSubs + esubs > budget {
                emit(preKept + curBody)
                curBody = []
                curSubs = preSubs
            }
            if preSubs + esubs <= budget {
                curBody.append(contentsOf: elem)
                curSubs += esubs
            } else {
                // Single element exceeds remaining budget: slice with overlapTokens context (matching train_c2.py:344-352).
                var pos = 0
                while pos < elem.count {
                    var start = pos
                    var overlapSubs = 0
                    let posSubs = piecesPerWord[elem[pos]].count
                    let targetFloor = max(0, pos - overlapTokens)
                    var back = pos - 1
                    while back >= targetFloor {
                        let blen = piecesPerWord[elem[back]].count
                        if preSubs + overlapSubs + blen + posSubs > budget { break }
                        overlapSubs += blen
                        start = back
                        back -= 1
                    }
                    var chunk: [Int] = []
                    var csubs = preSubs
                    var j = start
                    while j < elem.count {
                        let plen = piecesPerWord[elem[j]].count
                        if csubs + plen > budget && !chunk.isEmpty { break }
                        chunk.append(elem[j])
                        csubs += plen
                        j += 1
                    }
                    if j <= pos {
                        chunk = [elem[pos]]
                        j = pos + 1
                    }
                    emit(preKept + chunk)
                    pos = j
                }
            }
        }
        if !curBody.isEmpty {
            emit(preKept + curBody)
        }
        return windows
    }

    private static func buildWindow(
        piecesPerWord: [[Int32]], origIndices: [Int], isScored: [Bool], tokenizer: RoBERTaTokenizerImpl
    ) -> C2ClaimWindow {
        var subIDs: [Int32] = [tokenizer.clsID]
        var wordFirst: [Int32] = [0]
        wordFirst.reserveCapacity(origIndices.count + 1)

        for idx in origIndices {
            wordFirst.append(Int32(subIDs.count))
            subIDs.append(contentsOf: piecesPerWord[idx])
        }
        subIDs.append(tokenizer.sepID)
        return C2ClaimWindow(inputIDs: subIDs, wordFirst: wordFirst, origIndices: origIndices, isScored: isScored)
    }

    /// Stitches per-window predictions back into global 1-based claim token indices (`0 = ROOT`, `1...N`).
    /// Guarantees single-root acyclicity across multi-window claims when `enforceSingleRoot == true`.
    static func stitchWindows(
        tokenCount: Int,
        windows: [C2ClaimWindow],
        predictions: [C2WindowPrediction],
        pennTags: [String],
        bioTags: [String],
        depRels: [String],
        enforceSingleRoot: Bool
    ) -> [C2StitchedToken] {
        guard tokenCount > 0 else { return [] }
        var posOut = [String](repeating: "NN", count: tokenCount)
        var bioOut = [String](repeating: "O", count: tokenCount)
        var headOut = [Int](repeating: 0, count: tokenCount)
        var relOut = [String](repeating: "dep", count: tokenCount)
        var filled = [Bool](repeating: false, count: tokenCount)
        var globalRoot = 0  // 1-based index of the claim's single root established by window 0

        for wIdx in windows.indices where wIdx < predictions.count {
            let win = windows[wIdx]
            let pred = predictions[wIdx]
            for localIdx in win.origIndices.indices {
                guard win.isScored[localIdx] else { continue }
                let orig = win.origIndices[localIdx]
                guard orig >= 0 && orig < tokenCount && !filled[orig] else { continue }

                let pID = localIdx < pred.posIDs.count ? pred.posIDs[localIdx] : 0
                let bID = localIdx < pred.bioIDs.count ? pred.bioIDs[localIdx] : 0
                let rID = localIdx < pred.relIDs.count ? pred.relIDs[localIdx] : 0
                let localH = localIdx < pred.localHeads.count ? pred.localHeads[localIdx] : 0

                posOut[orig] = (pID >= 0 && pID < pennTags.count) ? pennTags[pID] : "NN"
                bioOut[orig] = (bID >= 0 && bID < bioTags.count) ? bioTags[bID] : "O"
                var rel = (rID >= 0 && rID < depRels.count) ? depRels[rID] : "dep"

                var globalH = 0
                if localH > 0 && localH <= win.origIndices.count {
                    globalH = win.origIndices[localH - 1] + 1
                }
                if globalH == orig + 1 {
                    globalH = globalRoot > 0 ? globalRoot : 0
                }
                if enforceSingleRoot {
                    if globalH == 0 {
                        if globalRoot == 0 {
                            globalRoot = orig + 1
                            rel = "root"
                        } else {
                            // Extra root in a later disjoint window: attach cleanly to globalRoot.
                            globalH = globalRoot
                            if rel == "root" { rel = "parataxis" }
                        }
                    }
                }
                headOut[orig] = globalH
                relOut[orig] = rel
                filled[orig] = true
            }
        }

        var result: [C2StitchedToken] = []
        result.reserveCapacity(tokenCount)
        for i in 0..<tokenCount {
            result.append(C2StitchedToken(pos: posOut[i], bio: bioOut[i], head: headOut[i], rel: relOut[i]))
        }
        return result
    }
}
