// PTNLP — Impl/ChuLiuEdmondsImpl.swift — deterministic single-root Chu-Liu-Edmonds MST decoder.
//
// Operates on a dense `(n + 1) x (n + 1)` score matrix where index `0` is dummy ROOT and `1...n` are tokens,
// and `scores[dep][head]` is the log-score of directed arc `head -> dep`.
// Never iterates Swift `Set` or `Dictionary` so tie-breaking is 100% deterministic across runs.

import Foundation

enum ChuLiuEdmondsImpl {
    /// Decodes a maximum-weight cycle-free arborescence rooted at `0` with **exactly one** child of `0`
    /// (`out-degree(0) == 1`). Returns `[Int]` of length `n + 1` where `result[0] == 0` and `result[i]` is the
    /// parent of token `i` (`0...n`, `result[i] != i`).
    static func decodeOneRoot(_ rawScores: [[Double]]) -> [Int] {
        let size = rawScores.count
        guard size > 1 else { return Array(repeating: 0, count: size) }
        let n = size - 1
        if n == 1 { return [0, 0] }

        var scores = Array(repeating: Array(repeating: -Double.infinity, count: size), count: size)
        for i in 1..<size {
            let row = rawScores[i]
            for j in 0..<size where j != i && j < row.count {
                let v = row[j]
                scores[i][j] = v.isFinite ? v : -Double.infinity
            }
        }

        let unconstrained = solveCLE(scores)
        let roots = (1...n).filter { unconstrained[$0] == 0 }
        if roots.count == 1 {
            return unconstrained
        }

        // Collect candidate single roots deterministically: all unconstrained roots plus top-16 by root margin.
        var isCandidate = [Bool](repeating: false, count: size)
        var candidates: [Int] = []
        for r in roots where scores[r][0].isFinite {
            isCandidate[r] = true
            candidates.append(r)
        }
        var margins: [(idx: Int, margin: Double)] = []
        margins.reserveCapacity(n)
        for i in 1...n where scores[i][0].isFinite {
            var bestNonRoot = -Double.infinity
            for h in 1...n where h != i {
                if scores[i][h] > bestNonRoot { bestNonRoot = scores[i][h] }
            }
            let margin = bestNonRoot.isFinite ? (scores[i][0] - bestNonRoot) : scores[i][0]
            margins.append((i, margin))
        }
        margins.sort { a, b in
            if a.margin != b.margin { return a.margin > b.margin }
            return a.idx < b.idx
        }
        let extraCap = n <= 64 ? n : 16
        for entry in margins.prefix(extraCap) where !isCandidate[entry.idx] {
            isCandidate[entry.idx] = true
            candidates.append(entry.idx)
        }
        candidates.sort()

        if candidates.isEmpty {
            // Degenerate all-(-inf) root column: inject finite root edge for token 1 and validate via the same loop.
            scores[1][0] = 0.0
            candidates = [1]
        }

        var bestTree = unconstrained
        var bestTotal = -Double.infinity
        for r in candidates {
            var forced = scores
            for j in 1...n {
                if j == r {
                    for h in 1...n { forced[r][h] = -Double.infinity }
                } else {
                    forced[j][0] = -Double.infinity
                }
            }
            let tree = solveCLE(forced)
            var total = 0.0
            var valid = tree[r] == 0
            for i in 1...n {
                let h = tree[i]
                if h < 0 || h >= size || h == i || (i != r && h == 0) {
                    valid = false
                    break
                }
                let w = scores[i][h]
                if !w.isFinite {
                    valid = false
                    break
                }
                total += w
            }
            if valid && total > bestTotal {
                bestTotal = total
                bestTree = tree
            }
        }
        if bestTotal.isFinite {
            return bestTree
        }
        // Final deterministic single-root chain fallback if finite spanning tree did not exist.
        var chain = [Int](repeating: 0, count: size)
        let r = candidates[0]
        chain[r] = 0
        for i in 1...n where i != r {
            chain[i] = r
        }
        return chain
    }

    /// Standard recursive Chu-Liu-Edmonds maximum spanning arborescence rooted at `0`.
    /// Assumes `scores[0][*] == -Double.infinity` and `scores[i][i] == -Double.infinity`.
    static func solveCLE(_ scores: [[Double]]) -> [Int] {
        let size = scores.count
        guard size > 1 else { return Array(repeating: 0, count: size) }
        let n = size - 1

        var parent = [Int](repeating: 0, count: size)
        for i in 1...n {
            var bestH = 0
            var bestW = scores[i][0]
            for h in 1...n where h != i {
                let w = scores[i][h]
                if w > bestW {
                    bestW = w
                    bestH = h
                }
            }
            parent[i] = bestH
        }

        // Detect first directed cycle among 1...n deterministically.
        var state = [Int](repeating: 0, count: size)  // 0=unvisited, 1=visiting, 2=done
        var cycle: [Int] = []
        for start in 1...n where state[start] == 0 {
            var path: [Int] = []
            var cur = start
            while cur != 0 && state[cur] == 0 {
                state[cur] = 1
                path.append(cur)
                cur = parent[cur]
            }
            if cur != 0 && state[cur] == 1, let idx = path.firstIndex(of: cur) {
                cycle = Array(path[idx...])
                break
            }
            for node in path { state[node] = 2 }
        }

        if cycle.isEmpty {
            return parent
        }

        var inCycle = [Bool](repeating: false, count: size)
        for v in cycle { inCycle[v] = true }

        // Map nodes outside cycle to 1...(n - k), and the contracted cycle to superID = n - k + 1.
        var toSub = [Int](repeating: 0, count: size)
        var toOrig: [Int] = [0]
        toOrig.reserveCapacity(size - cycle.count + 1)
        for i in 1...n where !inCycle[i] {
            toSub[i] = toOrig.count
            toOrig.append(i)
        }
        let superID = toOrig.count
        for v in cycle { toSub[v] = superID }
        let subSize = superID + 1

        var subScores = Array(repeating: Array(repeating: -Double.infinity, count: subSize), count: subSize)
        var bestInNode = [Int](repeating: cycle[0], count: subSize)
        var bestOutHead = [Int](repeating: cycle[0], count: subSize)

        // 1. Edges between non-cycle nodes.
        for v in 1...n where !inCycle[v] {
            let sv = toSub[v]
            subScores[sv][0] = scores[v][0]
            for u in 1...n where !inCycle[u] && u != v {
                subScores[sv][toSub[u]] = scores[v][u]
            }
        }

        // 2. Edges entering the cycle from outside (including ROOT=0).
        for u in 0...n where u == 0 || !inCycle[u] {
            let su = u == 0 ? 0 : toSub[u]
            var bestDelta = -Double.infinity
            var chosenV = cycle[0]
            for v in cycle {
                let w = scores[v][u]
                let pw = scores[v][parent[v]]
                let delta = (w.isFinite && pw.isFinite) ? (w - pw) : w
                if delta > bestDelta {
                    bestDelta = delta
                    chosenV = v
                }
            }
            subScores[superID][su] = bestDelta
            bestInNode[su] = chosenV
        }

        // 3. Edges leaving the cycle to outside nodes.
        for v in 1...n where !inCycle[v] {
            let sv = toSub[v]
            var bestW = -Double.infinity
            var chosenU = cycle[0]
            for u in cycle {
                let w = scores[v][u]
                if w > bestW {
                    bestW = w
                    chosenU = u
                }
            }
            subScores[sv][superID] = bestW
            bestOutHead[sv] = chosenU
        }

        let subParent = solveCLE(subScores)

        // Expand contracted arborescence back to original indices.
        var expanded = parent
        let inHeadSub = subParent[superID]
        let entryNode = bestInNode[inHeadSub]
        expanded[entryNode] = inHeadSub == 0 ? 0 : toOrig[inHeadSub]

        for v in 1...n where !inCycle[v] {
            let sv = toSub[v]
            let sh = subParent[sv]
            if sh == superID {
                expanded[v] = bestOutHead[sv]
            } else if sh == 0 {
                expanded[v] = 0
            } else {
                expanded[v] = toOrig[sh]
            }
        }
        return expanded
    }
}
