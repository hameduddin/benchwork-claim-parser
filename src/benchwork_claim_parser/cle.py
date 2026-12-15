"""Deterministic single-root Chu-Liu-Edmonds MST decoder (exact port of ChuLiuEdmonds.swift)."""

from __future__ import annotations

import math
from typing import List, Sequence

NEG_INF = float("-inf")


def solve_cle(scores: Sequence[Sequence[float]]) -> List[int]:
    """Standard recursive Chu-Liu-Edmonds maximum spanning arborescence rooted at 0."""
    size = len(scores)
    if size <= 1:
        return [0] * size
    n = size - 1

    parent = [0] * size
    for i in range(1, n + 1):
        best_h = 0
        best_w = scores[i][0]
        for h in range(1, n + 1):
            if h == i:
                continue
            w = scores[i][h]
            if w > best_w:
                best_w = w
                best_h = h
        parent[i] = best_h

    # Detect first directed cycle deterministically
    state = [0] * size  # 0=unvisited, 1=visiting, 2=done
    cycle: List[int] = []
    for start in range(1, n + 1):
        if state[start] != 0:
            continue
        path: List[int] = []
        cur = start
        while cur != 0 and state[cur] == 0:
            state[cur] = 1
            path.append(cur)
            cur = parent[cur]
        if cur != 0 and state[cur] == 1 and cur in path:
            idx = path.index(cur)
            cycle = path[idx:]
            break
        for node in path:
            state[node] = 2

    if not cycle:
        return parent

    in_cycle = [False] * size
    for v in cycle:
        in_cycle[v] = True

    to_sub = [0] * size
    to_orig = [0]
    for i in range(1, n + 1):
        if not in_cycle[i]:
            to_sub[i] = len(to_orig)
            to_orig.append(i)
    super_id = len(to_orig)
    for v in cycle:
        to_sub[v] = super_id
    sub_size = super_id + 1

    sub_scores = [[NEG_INF] * sub_size for _ in range(sub_size)]
    best_in_node = [cycle[0]] * sub_size
    best_out_head = [cycle[0]] * sub_size

    # 1. Edges between non-cycle nodes
    for v in range(1, n + 1):
        if in_cycle[v]:
            continue
        sv = to_sub[v]
        sub_scores[sv][0] = scores[v][0]
        for u in range(1, n + 1):
            if not in_cycle[u] and u != v:
                sub_scores[sv][to_sub[u]] = scores[v][u]

    # 2. Edges entering the cycle from outside (including ROOT=0)
    for u in range(0, n + 1):
        if u != 0 and in_cycle[u]:
            continue
        su = 0 if u == 0 else to_sub[u]
        best_delta = NEG_INF
        chosen_v = cycle[0]
        for v in cycle:
            w = scores[v][u]
            pw = scores[v][parent[v]]
            delta = (w - pw) if (math.isfinite(w) and math.isfinite(pw)) else w
            if delta > best_delta:
                best_delta = delta
                chosen_v = v
        sub_scores[super_id][su] = best_delta
        best_in_node[su] = chosen_v

    # 3. Edges leaving the cycle to outside nodes
    for v in range(1, n + 1):
        if in_cycle[v]:
            continue
        sv = to_sub[v]
        best_w = NEG_INF
        chosen_u = cycle[0]
        for u in cycle:
            w = scores[v][u]
            if w > best_w:
                best_w = w
                chosen_u = u
        sub_scores[sv][super_id] = best_w
        best_out_head[sv] = chosen_u

    sub_parent = solve_cle(sub_scores)

    expanded = list(parent)
    in_head_sub = sub_parent[super_id]
    entry_node = best_in_node[in_head_sub]
    expanded[entry_node] = 0 if in_head_sub == 0 else to_orig[in_head_sub]

    for v in range(1, n + 1):
        if in_cycle[v]:
            continue
        sv = to_sub[v]
        sh = sub_parent[sv]
        if sh == super_id:
            expanded[v] = best_out_head[sv]
        elif sh == 0:
            expanded[v] = 0
        else:
            expanded[v] = to_orig[sh]
    return expanded


def decode_one_root(raw_scores: Sequence[Sequence[float]]) -> List[int]:
    """Decode maximum-weight cycle-free arborescence rooted at 0 with exactly one child of 0."""
    size = len(raw_scores)
    if size <= 1:
        return [0] * size
    n = size - 1
    if n == 1:
        return [0, 0]

    scores = [[NEG_INF] * size for _ in range(size)]
    for i in range(1, size):
        row = raw_scores[i]
        for j in range(0, min(size, len(row))):
            if j == i:
                continue
            v = float(row[j])
            scores[i][j] = v if math.isfinite(v) else NEG_INF

    unconstrained = solve_cle(scores)
    roots = [i for i in range(1, n + 1) if unconstrained[i] == 0]
    if len(roots) == 1:
        return unconstrained

    is_cand = [False] * size
    candidates: List[int] = []
    for r in roots:
        if math.isfinite(scores[r][0]):
            is_cand[r] = True
            candidates.append(r)

    margins = []
    for i in range(1, n + 1):
        if not math.isfinite(scores[i][0]):
            continue
        best_non_root = max((scores[i][h] for h in range(1, n + 1) if h != i), default=NEG_INF)
        margin = (scores[i][0] - best_non_root) if math.isfinite(best_non_root) else scores[i][0]
        margins.append((i, margin))
    margins.sort(key=lambda item: (-item[1], item[0]))

    extra_cap = n if n <= 64 else 16
    for idx, _ in margins[:extra_cap]:
        if not is_cand[idx]:
            is_cand[idx] = True
            candidates.append(idx)
    candidates.sort()

    if not candidates:
        scores[1][0] = 0.0
        candidates = [1]

    best_tree = unconstrained
    best_total = NEG_INF
    for r in candidates:
        forced = [list(row) for row in scores]
        for j in range(1, n + 1):
            if j == r:
                for h in range(1, n + 1):
                    forced[r][h] = NEG_INF
            else:
                forced[j][0] = NEG_INF
        tree = solve_cle(forced)
        total = 0.0
        valid = tree[r] == 0
        for i in range(1, n + 1):
            h = tree[i]
            if h < 0 or h >= size or h == i or (i != r and h == 0):
                valid = False
                break
            w = scores[i][h]
            if not math.isfinite(w):
                valid = False
                break
            total += w
        if valid and total > best_total:
            best_total = total
            best_tree = tree

    if math.isfinite(best_total):
        return best_tree

    chain = [0] * size
    r = candidates[0]
    chain[r] = 0
    for i in range(1, n + 1):
        if i != r:
            chain[i] = r
    return chain
