#!/usr/bin/env python3
"""Family-disjoint dataset split builder for Stage S2 (Cascaded C2) and Stage S3 (C3).

Builds strictly family-disjoint splits from ~/Developer/uspto-data (never touching any hold-out directory):
  1. test4/           300 complete `-i -d` patent claim families (FROZEN; includes >=50 long-bearing families)
  2. recall150.jsonl  150 length-stratified target claims drawn FROM test4 (50 short / 50 medium / 50 long),
                      each carrying its full parent claim chain (`context_claims`) so dependent claims have
                      complete antecedent context
  3. gold_test.jsonl  150 unbiased length-stratified claims (53 short / 52 medium / 45 long; FROZEN)
  4. gold_train.jsonl (750) + gold_dev.jsonl (100) + gold_pool_extra.jsonl (active-learning reserve, default
                      500/500/500 = 1,500 extra claims for teacher-disagreement selection without touching gold_test)
  5. silver_train.jsonl (250,000) + silver_dev.jsonl (5,000) modern 2005-2025 claims for GPU silver parsing

Deduplication firewall prevents leakage across:
  - exact pat_no (normalized, stripping kind codes like B2/A1)
  - multi-hop patent family graph from frontpage.sqlite (`appl_no`, `related.parent_no`,
    `related.parent_patent`, `related.child_no`, `priority.(country, doc_no)`)
  - normalized patent title (catches unlinked continuations/divisionals/CIPs)
  - normalized claim-text SHA-256 fingerprint (including existing EVAL_DIRS claim texts)

Usage:
  python3 tools/c2-parser/prep_splits.py --selftest
  python3 tools/c2-parser/prep_splits.py --out ~/Developer/np-experiments/c2-data
"""
import argparse
import collections
import glob
import hashlib
import json
import os
import pathlib
import random
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import schema  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
DEFAULT_USPTO = pathlib.Path.home() / "Developer" / "uspto-data"
DEFAULT_OUT = pathlib.Path.home() / "Developer" / "np-experiments" / "c2-data"
EVAL_DIRS = [
    ROOT / ".work/eval/np/corpus",
    ROOT / ".work/eval/np/heldout",
    ROOT / ".work/eval/np/dev2-1123",
    ROOT / ".work/eval/np/test-1123",
    ROOT / ".work/eval/np/test2-1123",
    ROOT / ".work/eval/np/test3-1124",
]
TAGGER_EVAL_DIR = ROOT / ".work/eval/tagger"

_PN_RE = re.compile(r"^(RE|PP|RX|AI|D|H|T|X)?0*(\d+)(?:[A-Z]\d?)?$")
_APP_STRIP_RE = re.compile(r"[^A-Z0-9]+")
_FIXTURE_PAT_RE = re.compile(r"US(\d{7,11})(?:[A-Z]\d?)?", re.IGNORECASE)
_CLAIM_START_RE = re.compile(r"(?m)^\s*\d+\.\s+")

# Exact stratified partition of gold1000 (350 short / 350 medium / 300 long) -> 750 train / 100 dev / 150 test.
GOLD_PARTITION = {
    "short": (262, 35, 53),   # sum = 350
    "medium": (263, 35, 52),  # sum = 350
    "long": (225, 30, 45),    # sum = 300
}


def norm_patno(raw):
    """Normalize US patent/publication numbers, stripping US prefix, kind codes (B2/A1/E1/S1), and leading zeros."""
    s = (raw or "").strip().upper().replace(",", "").replace(" ", "").replace("-", "")
    s = re.sub(r"^US", "", s)
    s = re.sub(r"^DES\.?", "D", s)
    s = re.sub(r"^PLT\.?", "PP", s)
    s = re.sub(r"^RE\.?", "RE", s)
    m = _PN_RE.match(s)
    if m:
        return (m.group(1) or "") + str(int(m.group(2)))
    return s


def norm_appno(raw):
    """Normalize US application / serial numbers (`14/000,001`, `US14-000-001`, `09/123,456` -> canonical digits)."""
    s = (raw or "").strip().upper()
    s = re.sub(r"^US", "", s)
    s = _APP_STRIP_RE.sub("", s)
    if s.isdigit():
        return str(int(s))
    return s


def norm_priority_doc(country, doc_no):
    """Normalize priority document identifiers; US priority docs link to `app:<norm_appno>` as well."""
    c = (country or "").strip().upper()
    raw = (doc_no or "").strip().upper()
    if not c or not raw:
        return []
    cleaned = _APP_STRIP_RE.sub("", raw)
    if not cleaned:
        return []
    anchors = [f"pri:{c}:{cleaned}"]
    if c == "US":
        app = norm_appno(raw)
        if app:
            anchors.append(f"app:{app}")
            anchors.append(f"pri:US:{app}")
    return anchors


def collect_existing_eval_firewall():
    """Collect every patent number and claim-text fingerprint from existing eval dirs, tagger evals, and fixtures."""
    pats = set()
    fps = set()
    for d in EVAL_DIRS:
        if not d.is_dir():
            continue
        for mf in glob.glob(str(d / "*.meta.json")):
            try:
                pats.add(norm_patno(json.load(open(mf, encoding="utf-8")).get("pat_no", "")))
            except Exception:
                pass
        for tf in glob.glob(str(d / "*.txt")):
            try:
                body = pathlib.Path(tf).read_text(encoding="utf-8", errors="replace")
                fps.add(schema.text_fingerprint(body))
                starts = [m.start() for m in _CLAIM_START_RE.finditer(body)]
                for idx, st in enumerate(starts):
                    end = starts[idx + 1] if idx + 1 < len(starts) else len(body)
                    seg = body[st:end].strip()
                    if len(seg) >= 20:
                        fps.add(schema.text_fingerprint(seg))
            except Exception:
                pass
    if TAGGER_EVAL_DIR.is_dir():
        for jf in glob.glob(str(TAGGER_EVAL_DIR / "*.jsonl")):
            try:
                with open(jf, encoding="utf-8") as fh:
                    for line in fh:
                        line = line.strip()
                        if not line:
                            continue
                        obj = json.loads(line)
                        if isinstance(obj, dict):
                            if obj.get("pat_no"):
                                pats.add(norm_patno(str(obj["pat_no"])))
                            if obj.get("text"):
                                fps.add(schema.text_fingerprint(str(obj["text"])))
            except Exception:
                pass
    for p in (ROOT / "tests/fixtures").rglob("*"):
        if "confidential" in p.parts:
            continue
        m = _FIXTURE_PAT_RE.search(p.name)
        if m:
            pats.add(norm_patno(m.group(1)))
    pats.discard("")
    return pats, fps


class FamilyIndex:
    """Computes multi-hop conservative family anchors using indexed key lookups in frontpage.sqlite."""

    def __init__(self, fp_db, allow_missing=False):
        self.fp_db = pathlib.Path(fp_db) if fp_db else None
        if self.fp_db is None or not self.fp_db.exists():
            if allow_missing:
                self.con = None
                return
            raise FileNotFoundError(
                f"frontpage.sqlite not found at {self.fp_db}; pass --no-frontpage only for synthetic tests"
            )
        self.con = sqlite3.connect(f"file:{self.fp_db}?mode=ro", uri=True)

    def close(self):
        if self.con is not None:
            self.con.close()

    def _query_keys(self, keys, out):
        """Fetch patent/related/priority rows for `keys` (indexed PK/key lookups) and return discovered parent keys."""
        discovered = set()
        chunk = 800
        key_list = sorted(keys)
        for i in range(0, len(key_list), chunk):
            batch = key_list[i : i + chunk]
            ph = ",".join("?" * len(batch))
            for key, appl_no, title in self.con.execute(
                f"SELECT key, appl_no, title FROM patent WHERE key IN ({ph})", batch
            ):
                rec = out.setdefault(key, {"title_norm": "", "anchors": {f"pat:{key}"}})
                tn = schema.norm_title(title)
                if tn and len(tn) >= 12:
                    rec["title_norm"] = tn
                    rec["anchors"].add(f"title:{tn}")
                app = norm_appno(appl_no)
                if app:
                    rec["anchors"].add(f"app:{app}")
            for key, parent_no, parent_pat, child_no in self.con.execute(
                f"SELECT key, parent_no, parent_patent, child_no FROM related WHERE key IN ({ph})", batch
            ):
                anc = out.setdefault(key, {"title_norm": "", "anchors": {f"pat:{key}"}})["anchors"]
                pno = norm_appno(parent_no)
                if pno:
                    anc.add(f"app:{pno}")
                cno = norm_appno(child_no)
                if cno:
                    anc.add(f"app:{cno}")
                if parent_pat:
                    pp = norm_patno(parent_pat)
                    if pp:
                        anc.add(f"pat:{pp}")
                        if pp not in out:
                            discovered.add(pp)
            for key, country, doc_no in self.con.execute(
                f"SELECT key, country, doc_no FROM priority WHERE key IN ({ph})", batch
            ):
                anc = out.setdefault(key, {"title_norm": "", "anchors": {f"pat:{key}"}})["anchors"]
                for token in norm_priority_doc(country, doc_no):
                    anc.add(token)
        return discovered

    def metadata_for(self, pat_keys, max_hops=5):
        """Return dict pat_key -> {title_norm, anchors: set[str]} with multi-hop ancestor expansion."""
        seed_keys = {norm_patno(k) for k in pat_keys if norm_patno(k)}
        out = {k: {"title_norm": "", "anchors": {f"pat:{k}"}} for k in seed_keys}
        if self.con is None or not seed_keys:
            return out
        frontier = set(seed_keys)
        visited = set()
        for _ in range(max_hops):
            to_query = frontier - visited
            if not to_query:
                break
            visited.update(to_query)
            frontier = self._query_keys(to_query, out)
        return out


def assign_family_components(meta_by_pat):
    """Union-Find over all shared family anchors (including intermediate ancestors discovered during expansion)."""
    parent = {}

    def find(x):
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    anchor_owner = {}
    for pat, info in sorted(meta_by_pat.items()):
        parent.setdefault(pat, pat)
        for anc in sorted(info["anchors"]):
            if anc in anchor_owner:
                union(pat, anchor_owner[anc])
            else:
                anchor_owner[anc] = pat
    return {pat: find(pat) for pat in meta_by_pat}


def verify_disjoint(splits, blocked_fams=None, blocked_fps=None, subset_of=None):
    """Assert zero overlap in pat_no, family_id, and claim text fingerprint across mutually disjoint splits.

    `subset_of`: optional dict `{child_split: parent_split}` for splits intentionally drawn as a subset of a
    frozen evaluation split (e.g. `recall150` drawn from `test4` with full parent claim chains).
    """
    subset_of = subset_of or {}
    seen_pat, seen_fam, seen_fp = {}, {}, {}
    errors = []
    b_fams = blocked_fams or set()
    b_fps = blocked_fps or set()
    parent_fams = {
        parent: {r["family_id"] for r in splits.get(parent, [])}
        for parent in set(subset_of.values())
    }
    for name, rows in splits.items():
        if name in subset_of:
            parent = subset_of[name]
            for r in rows:
                if r["family_id"] not in parent_fams[parent]:
                    errors.append(f"subset split {name} family {r['family_id']} not in parent {parent}")
                if r["family_id"] in b_fams:
                    errors.append(f"blocked family {r['family_id']} leaked into {name}")
            continue
        for r in rows:
            p = norm_patno(r["pat_no"])
            f = r["family_id"]
            fp = schema.text_fingerprint(r["text"])
            if f in b_fams:
                errors.append(f"blocked family {f} leaked into {name}")
            if fp in b_fps:
                errors.append(f"blocked text {fp} leaked into {name}")
            if p in seen_pat and seen_pat[p] != name:
                errors.append(f"pat_no overlap {p}: {seen_pat[p]} vs {name}")
            if f in seen_fam and seen_fam[f] != name:
                errors.append(f"family overlap {f}: {seen_fam[f]} vs {name}")
            if fp in seen_fp and seen_fp[fp] != name:
                errors.append(f"text overlap {fp}: {seen_fp[fp]} vs {name}")
            seen_pat[p] = name
            seen_fam[f] = name
            seen_fp[fp] = name
    return errors


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(65536)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sample_families_via_claimsample(uspto_dir, n_groups, seed, years="2005-2025"):
    sampler = uspto_dir / "claimsample.py"
    out = subprocess.run(
        [sys.executable, "-I", str(sampler), "-i", "-d", "-n", str(n_groups), "--years", years, "--seed", str(seed),
         "-f", "jsonl"],
        check=True, capture_output=True, text=True,
    ).stdout
    groups = collections.OrderedDict()
    for line in out.splitlines():
        r = json.loads(line)
        groups.setdefault(r["group"], []).append(r)
    return list(groups.values())


def sample_claims_via_claimsample(uspto_dir, n_claims, seed, years="2005-2025"):
    sampler = uspto_dir / "claimsample.py"
    cmd = [sys.executable, "-I", str(sampler), "-n", str(n_claims), "--seed", str(seed), "-f", "jsonl"]
    if years:
        cmd.extend(["--years", years])
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True)
    rows = []
    for line in p.stdout:
        rows.append(json.loads(line))
    rc = p.wait()
    if rc != 0:
        raise RuntimeError(f"claimsample exited {rc}")
    return rows


def _group_has_stratum(group, target_stratum):
    return any(schema.length_stratum(len(schema.tokenize_claim(r["text"]))) == target_stratum for r in group)


def _select_recall_from_test4(test4_docs, recall_quotas):
    """Select stratified recall target claims FROM test4 complete `-i -d` families (with full parent context)."""
    rem = dict(recall_quotas)
    recall_rows = []
    used_docs = set()
    # Pass 1: prioritize long claims first so families with a long claim satisfy the rarest stratum cleanly.
    for target_st in ("long", "medium", "short"):
        for doc_idx, (p, f, g) in enumerate(test4_docs, 1):
            if rem.get(target_st, 0) <= 0:
                break
            if doc_idx in used_docs:
                continue
            matches = []
            for r in g:
                toks = schema.tokenize_claim(r["text"])
                if schema.length_stratum(len(toks)) == target_st:
                    matches.append((r, len(toks)))
            if not matches:
                continue
            target_r, tok_len = matches[0]
            # Include all claims from the same test4 family as parent/context claims so antecedent checks work!
            context = [{"claim_no": c["claim_no"], "text": c["text"]} for c in g]
            recall_rows.append({
                "doc_id": f"doc{doc_idx:03d}",
                "pat_no": p,
                "family_id": f,
                "claim_no": target_r["claim_no"],
                "grant_date": target_r.get("grant_date"),
                "tokens": tok_len,
                "stratum": target_st,
                "text": target_r["text"],
                "context_claims": context,
            })
            rem[target_st] -= 1
            used_docs.add(doc_idx)
    if sum(rem.values()) > 0:
        raise RuntimeError(f"recall150 quota shortfall inside test4: remaining={rem}; increase --test4-cand")
    return recall_rows


def partition_splits(
    test4_cand, strat_cand, silver_cand, fam_of, blocked_fams, blocked_fps,
    seed=20261204, test4_n=300, recall_quotas=None, gold_partition=None,
    gold_pool_extra_quotas=None, silver_train_n=250000, silver_dev_n=5000,
):
    """Pure, testable split partitioner enforcing family disjointness, test4-grounded recall, and hard quotas."""
    r_quotas = dict(recall_quotas or {"short": 50, "medium": 50, "long": 50})
    g_part = dict(gold_partition or GOLD_PARTITION)
    g_quotas = {st: sum(counts) for st, counts in g_part.items()}
    pool_extra_q = dict(
        {"short": 500, "medium": 500, "long": 500} if gold_pool_extra_quotas is None else gold_pool_extra_quotas
    )

    used_fams = set(blocked_fams)
    used_fps = set(blocked_fps)

    # 1. Frozen test4: N complete `-i -d` patent claim families, guaranteed to contain enough long-bearing
    # families to satisfy recall150's long quota.
    long_needed = r_quotas.get("long", 0)
    test4_docs = []
    test4_rows = []
    long_cands, other_cands = [], []
    for g in test4_cand:
        if _group_has_stratum(g, "long"):
            long_cands.append(g)
        else:
            other_cands.append(g)
    ordered_t4 = long_cands[: max(long_needed * 2, long_needed)] + other_cands + long_cands[max(long_needed * 2, long_needed) :]

    for g in ordered_t4:
        p = norm_patno(g[0]["pat_no"])
        f = fam_of.get(p, p)
        fps = [schema.text_fingerprint(r["text"]) for r in g]
        if f in used_fams or any(x in used_fps for x in fps):
            continue
        used_fams.add(f)
        used_fps.update(fps)
        test4_docs.append((p, f, g))
        for r in g:
            toks = schema.tokenize_claim(r["text"])
            test4_rows.append({
                "pat_no": p, "family_id": f, "claim_no": r["claim_no"],
                "grant_date": r.get("grant_date"), "tokens": len(toks),
                "stratum": schema.length_stratum(len(toks)), "text": r["text"],
            })
        if len(test4_docs) == test4_n:
            break
    if len(test4_docs) < test4_n:
        raise RuntimeError(f"test4 quota shortfall: got {len(test4_docs)} < {test4_n} families; increase --test4-cand")

    # 2. recall150: drawn FROM test4 complete claim families (each dependent claim carries its parent chain).
    recall_rows = _select_recall_from_test4(test4_docs, r_quotas)

    # 3. gold1000 (750 train / 100 dev / 150 unbiased test) + gold_pool_extra (active-learning reserve).
    rng = random.Random(seed + 10)
    cand_shuffled = list(strat_cand)
    rng.shuffle(cand_shuffled)
    gold_rows, gold_pool_extra = [], []

    for r in cand_shuffled:
        p = norm_patno(r["pat_no"])
        f = fam_of.get(p, p)
        tfp = schema.text_fingerprint(r["text"])
        if f in used_fams or tfp in used_fps:
            continue
        toks = schema.tokenize_claim(r["text"])
        st = schema.length_stratum(len(toks))
        rec = {
            "pat_no": p, "family_id": f, "claim_no": r["claim_no"], "grant_date": r.get("grant_date"),
            "tokens": len(toks), "stratum": st, "text": r["text"],
        }
        if g_quotas.get(st, 0) > 0:
            gold_rows.append(rec)
            g_quotas[st] -= 1
            used_fams.add(f)
            used_fps.add(tfp)
        elif pool_extra_q.get(st, 0) > 0:
            gold_pool_extra.append(rec)
            pool_extra_q[st] -= 1
            used_fams.add(f)
            used_fps.add(tfp)
        if sum(g_quotas.values()) == 0 and sum(pool_extra_q.values()) == 0:
            break

    if sum(g_quotas.values()) > 0 or sum(pool_extra_q.values()) > 0:
        raise RuntimeError(
            f"Gold/pool quota shortfall: remaining gold={g_quotas}, pool_extra={pool_extra_q}; increase --strat-n"
        )

    gold_by_st = collections.defaultdict(list)
    for r in gold_rows:
        gold_by_st[r["stratum"]].append(r)
    gold_train, gold_dev, gold_test = [], [], []
    for st in sorted(g_part.keys()):
        n_train, n_dev, n_test = g_part[st]
        rows = gold_by_st[st]
        assert len(rows) == n_train + n_dev + n_test
        gold_test.extend(rows[:n_test])
        gold_dev.extend(rows[n_test : n_test + n_dev])
        gold_train.extend(rows[n_test + n_dev :])

    # 4. silver_train & silver_dev, strictly disjoint by family from all eval/gold splits AND from each other.
    silver_train, silver_dev = [], []
    silver_dev_fams, silver_train_fams = set(), set()
    dev_pct = max(1, min(50, int(round(100.0 * silver_dev_n / max(1, silver_train_n + silver_dev_n)))))
    for r in silver_cand:
        p = norm_patno(r["pat_no"])
        f = fam_of.get(p, p)
        tfp = schema.text_fingerprint(r["text"])
        if f in used_fams or tfp in used_fps:
            continue
        toks = schema.tokenize_claim(r["text"])
        rec = {
            "pat_no": p, "family_id": f, "claim_no": r["claim_no"], "grant_date": r.get("grant_date"),
            "tokens": len(toks), "stratum": schema.length_stratum(len(toks)), "text": r["text"],
        }
        if f in silver_dev_fams:
            if len(silver_dev) < silver_dev_n:
                used_fps.add(tfp)
                silver_dev.append(rec)
        elif f in silver_train_fams:
            if len(silver_train) < silver_train_n:
                used_fps.add(tfp)
                silver_train.append(rec)
        else:
            h = int(hashlib.sha256(f.encode("utf-8")).hexdigest(), 16) % 100
            if h < dev_pct and len(silver_dev) < silver_dev_n:
                silver_dev_fams.add(f)
                used_fps.add(tfp)
                silver_dev.append(rec)
            elif len(silver_train) < silver_train_n:
                silver_train_fams.add(f)
                used_fps.add(tfp)
                silver_train.append(rec)
            elif len(silver_dev) < silver_dev_n:
                silver_dev_fams.add(f)
                used_fps.add(tfp)
                silver_dev.append(rec)
        if len(silver_train) >= silver_train_n and len(silver_dev) >= silver_dev_n:
            break

    if len(silver_train) < silver_train_n or len(silver_dev) < silver_dev_n:
        raise RuntimeError(
            f"Silver quota shortfall: train={len(silver_train)}/{silver_train_n}, "
            f"dev={len(silver_dev)}/{silver_dev_n}; increase candidate oversampling"
        )

    splits = {
        "test4": test4_rows,
        "recall150": recall_rows,
        "gold_train": gold_train,
        "gold_dev": gold_dev,
        "gold_test": gold_test,
        "gold_pool_extra": gold_pool_extra,
        "silver_dev": silver_dev,
        "silver_train": silver_train,
    }
    errs = verify_disjoint(
        splits, blocked_fams=blocked_fams, blocked_fps=blocked_fps, subset_of={"recall150": "test4"}
    )
    if errs:
        raise AssertionError("Split leakage detected: " + "; ".join(errs[:5]))
    return test4_docs, splits


def build_splits(uspto_dir, out_dir, seed=20261204, silver_n=255000, strat_n=50000, test4_cand_n=900,
                 silver_years="2005-2025", pool_extra_per_stratum=500, allow_missing_fp=False):
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fp = FamilyIndex(uspto_dir / "frontpage.sqlite", allow_missing=allow_missing_fp)
    try:
        blocked_pats, blocked_fps = collect_existing_eval_firewall()
        silver_dev_n = min(5000, max(1, int(round(silver_n * 5000.0 / 255000.0))))
        silver_train_n = silver_n - silver_dev_n

        test4_cand = sample_families_via_claimsample(uspto_dir, test4_cand_n, seed=seed, years="2005-2025")
        strat_cand = sample_claims_via_claimsample(uspto_dir, strat_n, seed=seed + 1, years="2005-2025")
        silver_cand = sample_claims_via_claimsample(uspto_dir, int(silver_n * 1.25), seed=seed + 2, years=silver_years)

        all_pats = set(blocked_pats)
        for g in test4_cand:
            all_pats.add(norm_patno(g[0]["pat_no"]))
        for r in strat_cand:
            all_pats.add(norm_patno(r["pat_no"]))
        for r in silver_cand:
            all_pats.add(norm_patno(r["pat_no"]))

        meta = fp.metadata_for(all_pats)
        fam_of = assign_family_components(meta)
        blocked_fams = {fam_of[p] for p in blocked_pats if p in fam_of}

        pool_q = {"short": pool_extra_per_stratum, "medium": pool_extra_per_stratum, "long": pool_extra_per_stratum}
        test4_docs, splits = partition_splits(
            test4_cand, strat_cand, silver_cand, fam_of, blocked_fams, blocked_fps,
            seed=seed, test4_n=300, gold_pool_extra_quotas=pool_q,
            silver_train_n=silver_train_n, silver_dev_n=silver_dev_n,
        )

        # Write test4 in npeval docNNN.txt format + all splits as JSONL + SHA-256 manifest with stratum counts.
        t4_dir = out_dir / "test4"
        t4_dir.mkdir(exist_ok=True)
        for idx, (p, f, g) in enumerate(test4_docs, 1):
            text = "What is claimed is:\n\n" + "\n\n".join(r["text"].strip() for r in g) + "\n"
            (t4_dir / f"doc{idx:03d}.txt").write_text(text, encoding="utf-8")
            (t4_dir / f"doc{idx:03d}.meta.json").write_text(
                json.dumps({"pat_no": p, "family_id": f, "claims": [r["claim_no"] for r in g]}, sort_keys=True) + "\n",
                encoding="utf-8",
            )

        manifest = {
            "schemaVersion": schema.SCHEMA_VERSION,
            "seed": seed,
            "silverYears": silver_years,
            "blockedExistingPatents": len(blocked_pats),
            "blockedExistingFamilies": len(blocked_fams),
            "blockedExistingFingerprints": len(blocked_fps),
            "files": {},
        }
        for name, rows in splits.items():
            path = out_dir / f"{name}.jsonl"
            st_counts = collections.Counter(r.get("stratum", "unknown") for r in rows)
            with open(path, "w", encoding="utf-8") as fh:
                for r in rows:
                    fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
            manifest["files"][f"{name}.jsonl"] = {
                "rows": len(rows),
                "families": len({r["family_id"] for r in rows}),
                "strata": dict(sorted(st_counts.items())),
                "sha256": sha256_file(path),
            }
        (out_dir / "MANIFEST.json").write_text(
            json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(json.dumps(manifest, indent=2, sort_keys=True))
    finally:
        fp.close()


def selftest():
    """Verify multi-hop family union-find, ID normalization, fail-closed DB, tokenizer parity, and partitioning."""
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="c2-prep-selftest-"))
    try:
        try:
            FamilyIndex(tmp / "missing.sqlite")
            raise AssertionError("Expected FileNotFoundError for missing frontpage.sqlite")
        except FileNotFoundError:
            pass

        assert norm_patno("US11613896B2") == "11613896"
        assert norm_patno("US20220325529A1") == "20220325529"
        assert norm_patno("RE045254E1") == "RE45254"
        assert norm_patno("D0712345S1") == "D712345"
        assert norm_appno("14/000,001") == "14000001"
        assert norm_appno("US 14-000-001") == "14000001"

        db = tmp / "fp.sqlite"
        con = sqlite3.connect(db)
        con.executescript("""
            CREATE TABLE patent(key TEXT PRIMARY KEY, appl_no TEXT, title TEXT);
            CREATE TABLE related(key TEXT, parent_no TEXT, parent_patent TEXT, child_no TEXT);
            CREATE TABLE priority(key TEXT, country TEXT, doc_no TEXT);
            INSERT INTO patent VALUES ('2000001', '14/000,001', 'Widget Latch Alpha');
            INSERT INTO patent VALUES ('2000002', '15/000,002', 'Intermediate Unsampled Patent');
            INSERT INTO patent VALUES ('2000003', '16/000,003', 'Grandchild Continuation Beta');
            INSERT INTO related VALUES ('2000002', '14000001', '2000001', '15/000,002');
            INSERT INTO related VALUES ('2000003', '15000002', '2000002', '16/000,003');
            INSERT INTO patent VALUES ('3000001', '17/111,111', 'Distinct Title One Foo');
            INSERT INTO patent VALUES ('3000002', '17/222,222', 'Distinct Title Two Bar');
            INSERT INTO patent VALUES ('3000003', '17/333,333', 'Distinct Title Three Baz');
            INSERT INTO priority VALUES ('3000001', 'EP', '19/123456');
            INSERT INTO priority VALUES ('3000002', 'EP', '19123456');
            INSERT INTO priority VALUES ('3000003', 'US', '14/000,001');
            INSERT INTO patent VALUES ('4000001', '18/999,999', 'Unrelated Optical Sensor Array');
        """)
        con.commit()
        con.close()

        fp = FamilyIndex(db)
        meta = fp.metadata_for(["2000001", "2000003", "3000001", "3000002", "3000003", "4000001"])
        fam = assign_family_components(meta)
        fp.close()
        assert fam["2000001"] == fam["2000003"] == fam["3000003"], fam
        assert fam["3000001"] == fam["3000002"], fam
        assert len({fam["2000001"], fam["3000001"], fam["4000001"]}) == 3, fam

        toks = [t["text"] for t in schema.tokenize_claim(
            "1. A bore of 2.5 mm, a light - emitting diode, a light\u2013emitting bar, "
            "a light -emitting tip, claims 1 -3, range 10 - 20, state - of - the - art, "
            "a lid - and a base, vitamin - A, and R1 is -OH (10\u201320)."
        )]
        for expected in ("2.5", "light-emitting", "1-3", "10-20", "state-of-the-art", "vitamin-A"):
            assert expected in toks, (expected, toks)
        assert "lid-and" not in toks and "is-OH" not in toks and "\u2013" in toks, toks

        seg_words = [t["text"] for t in schema.tokenize_claim(
            "1. An apparatus comprising: a first housing; a second housing coupled to the first housing; and a lid."
        )]
        pre, elems = schema.split_claim_elements(seg_words)
        assert [seg_words[i] for i in pre] == ["1", ".", "An", "apparatus", "comprising", ":"], pre
        assert len(elems) == 3, elems

        # End-to-end partition_splits: test4-grounded recall150 (with context_claims), gold1000, gold_pool_extra, silver
        def make_claim(idx, n_words, cno=1):
            return f"{cno}. An apparatus {idx} comprising: " + " ".join(f"member{idx}_{j}" for j in range(n_words)) + "."

        test4_cand = [
            [{"pat_no": "2000003", "claim_no": 1, "text": make_claim(0, 20)}],  # blocked family
            [{"pat_no": "5000001", "claim_no": 1, "text": "1. Blocked verbatim claim."}],  # blocked text
            [{"pat_no": "5000002", "claim_no": 1, "text": make_claim(2, 20)},
             {"pat_no": "5000002", "claim_no": 2, "text": make_claim(202, 25, cno=2)}],
            [{"pat_no": "5000003", "claim_no": 1, "text": make_claim(3, 130)},
             {"pat_no": "5000003", "claim_no": 2, "text": make_claim(203, 20, cno=2)}],
            [{"pat_no": "5000004", "claim_no": 1, "text": make_claim(4, 270)},
             {"pat_no": "5000004", "claim_no": 2, "text": make_claim(204, 20, cno=2)}],
            [{"pat_no": "5000005", "claim_no": 1, "text": make_claim(5, 25)}],
        ]
        strat_cand = (
            [{"pat_no": f"6000{i:03d}", "claim_no": 1, "text": make_claim(100 + i, 20)} for i in range(12)]
            + [{"pat_no": f"6100{i:03d}", "claim_no": 1, "text": make_claim(200 + i, 130)} for i in range(12)]
            + [{"pat_no": f"6200{i:03d}", "claim_no": 1, "text": make_claim(300 + i, 270)} for i in range(12)]
        )
        silver_cand = [
            {"pat_no": f"7000{i // 2:03d}", "claim_no": (i % 2) + 1, "text": make_claim(400 + i, 25)}
            for i in range(40)
        ]
        synth_fam = {**fam}
        for pool in ([g[0] for g in test4_cand], strat_cand, silver_cand):
            for r in pool:
                p = norm_patno(r["pat_no"])
                synth_fam.setdefault(p, p)
        b_fams = {fam["2000001"]}
        b_fps = {schema.text_fingerprint("1. Blocked verbatim claim.")}
        t4_docs, splits = partition_splits(
            test4_cand, strat_cand, silver_cand, synth_fam, b_fams, b_fps,
            test4_n=4,
            recall_quotas={"short": 1, "medium": 1, "long": 1},
            gold_partition={"short": (3, 1, 1), "medium": (3, 1, 1), "long": (3, 1, 1)},
            gold_pool_extra_quotas={"short": 2, "medium": 2, "long": 2},
            silver_train_n=12, silver_dev_n=4,
        )
        assert len(t4_docs) == 4 and len(splits["recall150"]) == 3
        assert all(len(r["context_claims"]) >= 1 for r in splits["recall150"])
        assert len(splits["gold_train"]) == 9 and len(splits["gold_dev"]) == 3 and len(splits["gold_test"]) == 3
        assert len(splits["gold_pool_extra"]) == 6
        assert len(splits["silver_train"]) == 12 and len(splits["silver_dev"]) == 4

        try:
            partition_splits(
                test4_cand[:1], strat_cand, silver_cand, synth_fam, b_fams, b_fps,
                test4_n=3, recall_quotas={"short": 1, "medium": 1, "long": 1},
                gold_partition={"short": (1, 1, 1), "medium": (1, 1, 1), "long": (1, 1, 1)},
                gold_pool_extra_quotas={"short": 0, "medium": 0, "long": 0},
                silver_train_n=2, silver_dev_n=1,
            )
            raise AssertionError("Expected RuntimeError on quota shortfall")
        except RuntimeError:
            pass

        print("prep_splits selftest: ok")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description="Build family-disjoint splits for C2/C3 training & evaluation.")
    ap.add_argument("--uspto", type=pathlib.Path, default=DEFAULT_USPTO)
    ap.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT)
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--silver-n", type=int, default=255000)
    ap.add_argument("--silver-years", default="2005-2025")
    ap.add_argument("--strat-n", type=int, default=50000)
    ap.add_argument("--test4-cand", type=int, default=900)
    ap.add_argument("--pool-extra-per-stratum", type=int, default=500)
    ap.add_argument("--no-frontpage", action="store_true", help="Allow running without frontpage.sqlite (testing only)")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    build_splits(
        args.uspto, args.out, seed=args.seed, silver_n=args.silver_n, strat_n=args.strat_n,
        test4_cand_n=args.test4_cand, silver_years=args.silver_years,
        pool_extra_per_stratum=args.pool_extra_per_stratum, allow_missing_fp=args.no_frontpage,
    )


if __name__ == "__main__":
    main()
