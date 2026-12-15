import CoreML
import Foundation

/// Deterministic CPU-only Core ML multi-task shallow & dependency parser for patent claims.
public final class ClaimParser: @unchecked Sendable {
    public let manifest: ClaimParserManifest
    public let labels: ClaimParserLabels
    public let sortedBuckets: [Int]
    public let maxSubwords: Int

    private let tokenizer: RoBERTaTokenizerImpl
    private let model: MLModel
    private let lock = NSLock()

    public init(directory dir: URL) throws {
        func read(_ name: String) throws -> Data {
            do {
                return try Data(contentsOf: dir.appendingPathComponent(name))
            } catch {
                throw ClaimParserError("cannot read c2-parser/\(name)")
            }
        }
        manifest = try JSONDecoder().decode(ClaimParserManifest.self, from: read("manifest.json"))
        labels = try JSONDecoder().decode(ClaimParserLabels.self, from: read("labels.json"))
        let buckets = Array(Set(manifest.buckets)).sorted()
        guard !buckets.isEmpty, buckets.allSatisfy({ $0 >= 16 }),
            !labels.penn_tags.isEmpty, !labels.bio_tags.isEmpty, !labels.dep_rels.isEmpty
        else {
            throw ClaimParserError("manifest.json or labels.json is invalid")
        }
        sortedBuckets = buckets
        maxSubwords = buckets.last ?? 512

        guard let vocabText = String(data: try read("vocab.txt"), encoding: .utf8),
            let mergesText = String(data: try read("merges.txt"), encoding: .utf8)
        else {
            throw ClaimParserError("vocab.txt or merges.txt is not UTF-8")
        }
        tokenizer = try RoBERTaTokenizerImpl(
            vocabText: vocabText, mergesText: mergesText,
            clsID: manifest.clsID, sepID: manifest.sepID, padID: manifest.padID, unkID: manifest.unkID)

        let config = MLModelConfiguration()
        config.computeUnits = .cpuOnly
        do {
            model = try MLModel(contentsOf: dir.appendingPathComponent(manifest.model), configuration: config)
        } catch {
            throw ClaimParserError("Core ML could not load \(manifest.model): \(error.localizedDescription)")
        }
    }

    /// Parses pre-tokenized claim words into POS tags, BIO phrase chunks, and UD dependency arcs.
    public func parse(_ words: [String], decode: ClaimParserDecodeMode = .cle) throws -> [ParsedToken] {
        guard !words.isEmpty else { return [] }
        let windows = C2WindowingImpl.encodeClaimWindows(words: words, tokenizer: tokenizer, maxSubwords: maxSubwords)
        var predictions: [C2WindowPrediction] = []
        predictions.reserveCapacity(windows.count)

        for (wIdx, win) in windows.enumerated() {
            predictions.append(try predictWindow(win, windowIndex: wIdx, decode: decode))
        }
        let stitched = C2WindowingImpl.stitchWindows(
            tokenCount: words.count,
            windows: windows,
            predictions: predictions,
            pennTags: labels.penn_tags,
            bioTags: labels.bio_tags,
            depRels: labels.dep_rels,
            enforceSingleRoot: decode == .cle)

        return stitched.enumerated().map { idx, st in
            ParsedToken(index: idx + 1, word: words[idx], pos: st.pos, bio: st.bio, head: st.head, rel: st.rel)
        }
    }

    private func selectBucket(subwords: Int, words: Int) -> Int {
        let needed = max(subwords, words)
        for b in sortedBuckets where needed <= b { return b }
        return maxSubwords
    }

    private func predictWindow(
        _ win: C2ClaimWindow, windowIndex: Int, decode: ClaimParserDecodeMode
    ) throws -> C2WindowPrediction {
        let validS = min(win.inputIDs.count, maxSubwords)
        let validW = min(win.wordFirst.count, maxSubwords)
        let nTok = max(0, validW - 1)
        guard nTok > 0 else {
            return C2WindowPrediction(posIDs: [], bioIDs: [], localHeads: [], relIDs: [])
        }
        let seqLen = selectBucket(subwords: validS, words: validW)

        let packed = try MLMultiArray(shape: [4, NSNumber(value: seqLen)], dataType: .int32)
        let stride0 = packed.strides[0].intValue
        let stride1 = packed.strides[1].intValue
        let ptr = packed.dataPointer.bindMemory(to: Int32.self, capacity: 4 * stride0)
        for i in 0..<seqLen {
            let off = i * stride1
            ptr[0 * stride0 + off] = i < validS ? win.inputIDs[i] : manifest.padID
            ptr[1 * stride0 + off] = i < validS ? 1 : 0
            ptr[2 * stride0 + off] = i < validW ? win.wordFirst[i] : 0
            ptr[3 * stride0 + off] = i < validW ? 1 : 0
        }

        let out: MLFeatureProvider
        lock.lock()
        do {
            out = try model.prediction(
                from: MLDictionaryFeatureProvider(dictionary: ["packed_inputs": MLFeatureValue(multiArray: packed)]))
            lock.unlock()
        } catch {
            lock.unlock()
            throw ClaimParserError("Core ML prediction failed: \(error.localizedDescription)")
        }

        guard let posArr = out.featureValue(for: "pos_logits")?.multiArrayValue,
            let bioArr = out.featureValue(for: "bio_logits")?.multiArrayValue,
            let arcArr = out.featureValue(for: "arc_logits")?.multiArrayValue,
            let relDepArr = out.featureValue(for: "rel_dep_proj")?.multiArrayValue,
            let relHeadArr = out.featureValue(for: "rel_head_vec")?.multiArrayValue
        else {
            throw ClaimParserError("Core ML output missing expected parser tensors")
        }

        let posReader = try FloatArrayReader(posArr, expectedRank: 3)
        let bioReader = try FloatArrayReader(bioArr, expectedRank: 3)
        let arcReader = try FloatArrayReader(arcArr, expectedRank: 3)
        let relDepReader = try FloatArrayReader(relDepArr, expectedRank: 4)
        let relHeadReader = try FloatArrayReader(relHeadArr, expectedRank: 3)

        let nPos = labels.penn_tags.count
        let nBio = labels.bio_tags.count
        let nRel = labels.dep_rels.count
        let dRel = relHeadReader.shape[2]
        guard dRel > 0,
            posReader.shape[0] >= 1, posReader.shape[1] >= validW, posReader.shape[2] >= nPos,
            bioReader.shape[0] >= 1, bioReader.shape[1] >= validW, bioReader.shape[2] >= nBio,
            arcReader.shape[0] >= 1, arcReader.shape[1] >= validW, arcReader.shape[2] >= validW,
            relDepReader.shape[0] >= 1, relDepReader.shape[1] >= validW,
            relDepReader.shape[2] >= nRel, relDepReader.shape[3] >= dRel,
            relHeadReader.shape[0] >= 1, relHeadReader.shape[1] >= validW
        else {
            throw ClaimParserError("Core ML output tensor shapes do not match labels or window length")
        }

        var posIDs = [Int](repeating: 0, count: nTok)
        var bioIDs = [Int](repeating: 0, count: nTok)
        for i in 0..<nTok {
            let slot = i + 1
            posIDs[i] = posReader.argmax3D(b: 0, i: slot, count: nPos)
            bioIDs[i] = bioReader.argmax3D(b: 0, i: slot, count: nBio)
        }

        let localHeads: [Int]
        if decode == .argmax {
            var heads = [Int](repeating: 0, count: nTok)
            for i in 0..<nTok {
                heads[i] = arcReader.argmax3D(b: 0, i: i + 1, count: validW)
            }
            localHeads = heads
        } else {
            var scoreMatrix = Array(repeating: Array(repeating: -Double.infinity, count: validW), count: validW)
            let hasContext = windowIndex > 0 && win.isScored.contains(false)
            for dep in 1..<validW {
                for hd in 0..<validW where hd != dep {
                    if hasContext && hd == 0 && win.isScored[dep - 1] { continue }
                    scoreMatrix[dep][hd] = arcReader.value3D(0, dep, hd)
                }
            }
            let tree = ChuLiuEdmondsImpl.decodeOneRoot(scoreMatrix)
            localHeads = Array(tree[1..<validW])
        }

        var relIDs = [Int](repeating: 0, count: nTok)
        for i in 0..<nTok {
            let depSlot = i + 1
            let hdSlot = max(0, min(validW - 1, localHeads[i]))
            var bestR = 0
            var bestScore = -Double.infinity
            for r in 0..<nRel {
                var dot = 0.0
                for d in 0..<dRel {
                    dot += relDepReader.value4D(0, depSlot, r, d) * relHeadReader.value3D(0, hdSlot, d)
                }
                if dot > bestScore {
                    bestScore = dot
                    bestR = r
                }
            }
            relIDs[i] = bestR
        }
        return C2WindowPrediction(posIDs: posIDs, bioIDs: bioIDs, localHeads: localHeads, relIDs: relIDs)
    }
}

private struct FloatArrayReader {
    private enum Storage {
        case f16(UnsafePointer<UInt16>)
        case f32(UnsafePointer<Float>)
    }

    private let owner: MLMultiArray
    private let storage: Storage
    let shape: [Int]
    private let strides: [Int]

    init(_ array: MLMultiArray, expectedRank: Int) throws {
        let shape = array.shape.map(\.intValue)
        let strides = array.strides.map(\.intValue)
        guard shape.count == expectedRank, strides.count == expectedRank else {
            throw ClaimParserError("unexpected MLMultiArray rank \(shape.count), expected \(expectedRank)")
        }
        self.owner = array
        self.shape = shape
        self.strides = strides
        switch array.dataType {
        case .float16:
            self.storage = .f16(array.dataPointer.assumingMemoryBound(to: UInt16.self))
        case .float32:
            self.storage = .f32(array.dataPointer.assumingMemoryBound(to: Float.self))
        default:
            throw ClaimParserError("unsupported MLMultiArray dataType \(array.dataType.rawValue)")
        }
    }

    @inline(__always)
    private static func halfToDouble(_ bits: UInt16) -> Double {
        let sign = (bits & 0x8000) != 0 ? -1.0 : 1.0
        let exp = Int((bits >> 10) & 0x1F)
        let frac = Int(bits & 0x03FF)
        if exp == 0 {
            return frac == 0 ? (sign < 0 ? -0.0 : 0.0) : sign * Double(frac) * (1.0 / 16_777_216.0)
        }
        if exp == 31 {
            return frac == 0 ? (sign < 0 ? -.infinity : .infinity) : .nan
        }
        return sign * scalbn(1.0 + Double(frac) / 1024.0, exp - 15)
    }

    @inline(__always)
    private func at(_ offset: Int) -> Double {
        switch storage {
        case .f16(let p): return Self.halfToDouble(p[offset])
        case .f32(let p): return Double(p[offset])
        }
    }

    @inline(__always)
    func value3D(_ d0: Int, _ d1: Int, _ d2: Int) -> Double {
        at(d0 * strides[0] + d1 * strides[1] + d2 * strides[2])
    }

    @inline(__always)
    func value4D(_ d0: Int, _ d1: Int, _ d2: Int, _ d3: Int) -> Double {
        at(d0 * strides[0] + d1 * strides[1] + d2 * strides[2] + d3 * strides[3])
    }

    func argmax3D(b: Int, i: Int, count: Int) -> Int {
        let base = b * strides[0] + i * strides[1]
        let step = strides[2]
        var bestIdx = 0
        var bestVal = at(base)
        for k in 1..<count {
            let v = at(base + k * step)
            if v > bestVal {
                bestVal = v
                bestIdx = k
            }
        }
        return bestIdx
    }
}
