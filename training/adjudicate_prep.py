#!/usr/bin/env python3
"""tools/c2-parser/adjudicate_prep.py — Prepare compact owner-review adjudication packets and apply gold decisions.

Two subcommands (stdlib only):
  1. `prepare --in <gold_test_parsed.jsonl> --out-dir <dir> [--max-claims 150]`
     Surfaces only actionable token disagreements (filtering known patent-convention wins like `said`=DT and
     `wherein/whereby`=WRB) into:
       - `<stem>_review.md`: concise human-readable spot-check worksheet with local context windows
       - `<stem>_decisions.jsonl`: editable JSONL decision table (pre-filled with current labels; edit `gold_pos`,
         `gold_head`, `gold_rel`, or set `status: "ok"` to accept as-is)
       - `<stem>_summary.json`: counts by disagreement category and stratum

  2. `apply --parsed <gold_test_parsed.jsonl> --decisions <stem>_decisions.jsonl --out <gold_test_adjudicated.jsonl>`
     Applies owner/adjudicator edits to POS/head/rel, validates single-root acyclicity and label vocabularies against
     `schema.py`, and records `adjudicated: true` + edit counts so `train_c2.py --init-from ... --skip-silver --device mps`
     can fine-tune and evaluate cleanly.
"""
import argparse
import collections
import json
import pathlib
import shutil
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import schema  # noqa: E402

# Known patent-convention POS wins where PTTagger is authoritative over stock news-trained Stanza/spaCy.
KNOWN_PATENT_POS_WINS = {
    ("said", "DT"),
    ("wherein", "WRB"),
    ("whereby", "WRB"),
    ("thereof", "RB"),
    ("therein", "RB"),
    ("thereto", "RB"),
    ("thereon", "RB"),
    ("thereby", "RB"),
    ("comprising", "VBG"),
    ("consisting", "VBG"),
    ("means", "NNS"),
}


def _context_snippet(tokens, idx, radius=6):
    lo = max(0, idx - radius)
    hi = min(len(tokens), idx + radius + 1)
    parts = []
    for k in range(lo, hi):
        parts.append(f"**[{tokens[k]}]**" if k == idx else tokens[k])
    prefix = "... " if lo > 0 else ""
    suffix = " ..." if hi < len(tokens) else ""
    return prefix + " ".join(parts) + suffix


def _is_verb_tag(tag):
    return bool(tag) and tag.startswith("VB")


def _classify_pos_disagreement(word, pt_tag, st_tag, sp_tag):
    low = word.lower()
    if (low, pt_tag) in KNOWN_PATENT_POS_WINS:
        return None
    if pt_tag in schema.PUNCT_PENN_TAGS and st_tag in schema.PUNCT_PENN_TAGS:
        return None
    if st_tag and sp_tag and st_tag == sp_tag and pt_tag != st_tag:
        return "tri_pos_agree_against_pt"
    if st_tag and pt_tag != st_tag and (_is_verb_tag(pt_tag) != _is_verb_tag(st_tag)):
        return "verb_vs_nonverb"
    if sp_tag and pt_tag != sp_tag and (_is_verb_tag(pt_tag) != _is_verb_tag(sp_tag)):
        return "verb_vs_nonverb"
    return None


def _is_single_root_tree(heads):
    n = len(heads)
    if n == 0:
        return True, "empty"
    roots = []
    for i, h in enumerate(heads):
        if type(h) is not int or h < 0 or h > n or h == i + 1:
            return False, f"invalid head {h!r} at token {i + 1}"
        if h == 0:
            roots.append(i + 1)
    if len(roots) != 1:
        return False, f"expected 1 root, found {len(roots)} ({roots[:5]})"
    for i in range(n):
        cur, steps = i + 1, 0
        while cur != 0 and steps <= n:
            cur = heads[cur - 1]
            steps += 1
        if cur != 0:
            return False, f"cycle detected starting at token {i + 1}"
    return True, "ok"


def _md_cell(text):
    return str(text).replace("|", "\\|").replace("\n", " ")


def prepare_packet(in_path, out_dir, max_claims=None):
    in_path = pathlib.Path(in_path)
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = in_path.stem.replace("_parsed", "")

    claims = []
    with open(in_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            claims.append(json.loads(line))
            if max_claims and len(claims) >= max_claims:
                break

    cat_counts = collections.Counter()
    stratum_counts = collections.Counter()
    decision_rows = []
    md_lines = [
        f"# Gold Adjudication Spot-Check Packet: `{stem}`",
        "",
        f"Claims: **{len(claims)}** · Guideline: `docs/models/claim-dependency-guideline.md`",
        "",
        "Each item below is a non-trivial POS disagreement (known patent wins like `said/DT`, `wherein/WRB`, `comprising/VBG` are already filtered out).",
        "Edit corresponding rows in `" + f"{stem}_decisions.jsonl" + "` (`gold_pos`, `gold_head`, `gold_rel`) and run `adjudicate_prep.py apply`.",
        "",
    ]

    claims_with_items = 0
    total_tokens = 0
    for c_idx, rec in enumerate(claims):
        toks = rec["tokens"]
        total_tokens += len(toks)
        stratum_counts[rec.get("stratum", schema.length_stratum(len(toks)))] += 1
        pt = rec.get("pttagger_pos") or rec["pos"]
        st = rec.get("stanza_xpos") or [""] * len(toks)
        sp = rec.get("spacy_pos") or [""] * len(toks)
        heads = rec["heads"]
        rels = rec["rels"]
        if not (len(pt) == len(st) == len(sp) == len(heads) == len(rels) == len(toks)):
            raise ValueError(f"claim {c_idx}: mismatched field lengths vs tokens ({len(toks)})")

        items = []
        for i, w in enumerate(toks):
            cat = _classify_pos_disagreement(w, pt[i], st[i], sp[i])
            if not cat:
                continue
            cat_counts[cat] += 1
            h_val = heads[i]
            head_tok = "ROOT" if h_val == 0 else (f"{h_val}:{toks[h_val - 1]}" if 1 <= h_val <= len(toks) else f"INVALID:{h_val}")
            item = {
                "claim_index": c_idx,
                "pat_no": rec.get("pat_no", ""),
                "claim_no": rec.get("claim_no", 0),
                "stratum": rec.get("stratum", schema.length_stratum(len(toks))),
                "tok_index": i + 1,
                "token": w,
                "category": cat,
                "pttagger_pos": pt[i],
                "stanza_pos": st[i],
                "spacy_pos": sp[i],
                "current_pos": rec["pos"][i],
                "current_head": heads[i],
                "current_head_token": head_tok,
                "current_rel": rels[i],
                "gold_pos": rec["pos"][i],
                "gold_head": heads[i],
                "gold_rel": rels[i],
                "status": "pending",
                "context": _context_snippet(toks, i),
            }
            items.append(item)
            decision_rows.append(item)

        if items:
            claims_with_items += 1
            md_lines.append(
                f"## Claim {c_idx + 1} — US{rec.get('pat_no', '?')} cl.{rec.get('claim_no', '?')} "
                f"({rec.get('stratum', '?')}, {len(toks)} tok, {len(items)} items)"
            )
            md_lines.append("")
            md_lines.append("| Tok | Word | Cat | PTTagger | Stanza | spaCy | Head (`rel`) | Context |")
            md_lines.append("|---:|---|---|---|---|---|---|---|")
            for it in items:
                md_lines.append(
                    f"| {it['tok_index']} | `{_md_cell(it['token'])}` | `{it['category']}` | `{_md_cell(it['pttagger_pos'])}` | "
                    f"`{_md_cell(it['stanza_pos'])}` | `{_md_cell(it['spacy_pos'])}` | `{_md_cell(it['current_head_token'])}` (`{it['current_rel']}`) | "
                    f"{_md_cell(it['context'])} |"
                )
            md_lines.append("")

    md_path = out_dir / f"{stem}_review.md"
    dec_path = out_dir / f"{stem}_decisions.jsonl"
    sum_path = out_dir / f"{stem}_summary.json"

    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    with open(dec_path, "w", encoding="utf-8") as f:
        for row in decision_rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    summary = {
        "source": str(in_path),
        "claims": len(claims),
        "claimsWithItems": claims_with_items,
        "totalTokens": total_tokens,
        "actionableItems": len(decision_rows),
        "actionablePpm": int(round(1_000_000.0 * len(decision_rows) / max(1, total_tokens))),
        "categories": dict(sorted(cat_counts.items())),
        "strata": dict(sorted(stratum_counts.items())),
    }
    sum_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary, md_path, dec_path, sum_path


def apply_decisions(parsed_path, decisions_path, out_path):
    decisions_by_claim = collections.defaultdict(list)
    with open(decisions_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            ci = row.get("claim_index")
            if type(ci) is not int or ci < 0:
                raise ValueError(f"invalid claim_index: {ci!r}")
            decisions_by_claim[ci].append(row)

    pos_edits = head_edits = rel_edits = 0
    out_records = []
    consumed_claims = set()
    c_idx = 0
    with open(parsed_path, encoding="utf-8") as fin:
        for raw_line in fin:
            line = raw_line.strip()
            if not line:
                continue
            rec = json.loads(line)
            toks = rec["tokens"]
            n = len(toks)
            pos = list(rec["pos"])
            heads = list(rec["heads"])
            rels = list(rec["rels"])

            if c_idx in decisions_by_claim:
                consumed_claims.add(c_idx)
                for dec in decisions_by_claim[c_idx]:
                    raw_ti = dec.get("tok_index")
                    if type(raw_ti) is not int or raw_ti < 1 or raw_ti > n:
                        raise ValueError(f"claim {c_idx}: tok_index {raw_ti!r} out of range 1..{n}")
                    ti = raw_ti - 1
                    if "token" in dec and dec["token"] != toks[ti]:
                        raise ValueError(
                            f"claim {c_idx} tok {raw_ti}: decision token {dec['token']!r} != parsed token {toks[ti]!r}"
                        )
                    g_pos = dec.get("gold_pos")
                    g_head = dec.get("gold_head")
                    g_rel = dec.get("gold_rel")
                    if not isinstance(g_pos, str) or g_pos not in schema.PENN_TO_ID:
                        raise ValueError(f"claim {c_idx} tok {raw_ti}: unknown gold_pos {g_pos!r}")
                    if type(g_head) is not int:
                        raise ValueError(f"claim {c_idx} tok {raw_ti}: gold_head must be int, got {g_head!r}")
                    if not isinstance(g_rel, str) or g_rel not in schema.DEP_TO_ID:
                        raise ValueError(f"claim {c_idx} tok {raw_ti}: unknown gold_rel {g_rel!r}")
                    if g_pos != pos[ti]:
                        pos[ti] = g_pos
                        pos_edits += 1
                    if g_head != heads[ti]:
                        heads[ti] = g_head
                        head_edits += 1
                    if g_rel != rels[ti]:
                        rels[ti] = g_rel
                        rel_edits += 1

            ok, reason = _is_single_root_tree(heads)
            if not ok:
                raise ValueError(f"claim {c_idx} (US{rec.get('pat_no', '?')}): invalid tree after adjudication: {reason}")

            rec["pos"] = pos
            rec["heads"] = heads
            rec["rels"] = rels
            rec["adjudicated"] = True
            out_records.append(rec)
            c_idx += 1

    unconsumed = sorted(set(decisions_by_claim.keys()) - consumed_claims)
    if unconsumed:
        raise ValueError(f"decision file references out-of-range claim_index: {unconsumed[:5]}")

    out_path = pathlib.Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".adjudicate-", dir=str(out_path.parent))
    tmp_path = pathlib.Path(tmp_name)
    try:
        with open(fd, "w", encoding="utf-8") as fout:
            for rec in out_records:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
        tmp_path.replace(out_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    return {"claims": len(out_records), "posEdits": pos_edits, "headEdits": head_edits, "relEdits": rel_edits}


def selftest():
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="c2-adj-selftest-"))
    try:
        parsed = tmp / "sample_parsed.jsonl"
        rec = {
            "schema_version": schema.SCHEMA_VERSION,
            "pat_no": "12345678",
            "claim_no": 1,
            "stratum": "short",
            "tokens": ["1", ".", "A", "housing", "wherein", "said", "sensor", "detects", "motion", "."],
            "pos": ["CD", ".", "DT", "NN", "WRB", "DT", "NN", "NNS", "NN", "."],
            "bio": ["O", "O", "B-NP", "I-NP", "O", "B-NP", "I-NP", "B-VP", "B-NP", "O"],
            "heads": [4, 1, 4, 0, 8, 7, 8, 4, 8, 4],
            "rels": ["nummod", "punct", "det", "root", "advmod", "det", "nsubj", "relcl", "obj", "punct"],
            "pttagger_pos": ["CD", ".", "DT", "NN", "WRB", "DT", "NN", "NNS", "NN", "."],
            "stanza_xpos": ["CD", ".", "DT", "NN", "IN", "VBN", "NN", "VBZ", "NN", "."],
            "spacy_pos": ["CD", ".", "DT", "NN", "IN", "VBD", "NN", "VBZ", "NN", "."],
        }
        parsed.write_text(json.dumps(rec) + "\n", encoding="utf-8")
        summary, md_p, dec_p, _ = prepare_packet(parsed, tmp / "out")
        # `wherein/WRB` and `said/DT` are filtered patent wins; only `detects` (NNS vs VBZ/VBZ) surfaces!
        assert summary["actionableItems"] == 1, summary
        assert summary["categories"] == {"tri_pos_agree_against_pt": 1}, summary
        assert md_p.is_file() and dec_p.is_file()

        # Simulate owner fixing `detects` NNS -> VBZ and applying.
        row = json.loads(dec_p.read_text(encoding="utf-8").strip())
        assert row["token"] == "detects"
        row["gold_pos"] = "VBZ"
        row["status"] = "fixed"
        dec_p.write_text(json.dumps(row) + "\n", encoding="utf-8")

        adj_out = tmp / "sample_adjudicated.jsonl"
        # Blank line in parsed input must not shift claim_index!
        parsed.write_text("\n" + json.dumps(rec) + "\n\n", encoding="utf-8")
        stats = apply_decisions(parsed, dec_p, adj_out)
        assert stats == {"claims": 1, "posEdits": 1, "headEdits": 0, "relEdits": 0}, stats
        patched = json.loads(adj_out.read_text(encoding="utf-8").strip())
        assert patched["pos"][7] == "VBZ" and patched["adjudicated"] is True

        # Tree validation rejection checks: cycle, multi-root, zero-root, self-loop, forward OOB, bool-as-int.
        for bad_heads in ([0, 3, 2], [0, 0, 1], [2, 3, 1], [1, 1], [0, 3, 99], [False, 1]):
            ok, _ = _is_single_root_tree(bad_heads)
            assert not ok, f"expected invalid tree for {bad_heads}"

        # apply_decisions error checks (must raise ValueError and leave existing adj_out intact!).
        orig_bytes = adj_out.read_bytes()
        for bad_patch in (
            {"gold_pos": "BOGUS"},
            {"gold_rel": "bogus_rel"},
            {"gold_head": False},
            {"token": "WRONG"},
            {"claim_index": 5},
        ):
            bad_row = dict(row, **bad_patch)
            bad_dec = tmp / "bad_dec.jsonl"
            bad_dec.write_text(json.dumps(bad_row) + "\n", encoding="utf-8")
            try:
                apply_decisions(parsed, bad_dec, adj_out)
                raise AssertionError(f"Expected ValueError for {bad_patch}")
            except ValueError:
                pass
        assert adj_out.read_bytes() == orig_bytes, "atomic write must not corrupt output on error"
        print("adjudicate_prep selftest: ok")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description="Prepare and apply gold adjudication packets for Stage S2 C2 training.")
    sub = ap.add_subparsers(dest="cmd")

    p_prep = sub.add_parser("prepare", help="Generate review worksheet and editable decisions JSONL")
    p_prep.add_argument("--in", dest="in_path", required=True)
    p_prep.add_argument("--out-dir", required=True)
    p_prep.add_argument("--max-claims", type=int)

    p_apply = sub.add_parser("apply", help="Apply edited decisions JSONL to produce adjudicated JSONL")
    p_apply.add_argument("--parsed", required=True)
    p_apply.add_argument("--decisions", required=True)
    p_apply.add_argument("--out", required=True)

    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    if args.cmd == "prepare":
        summary, md_p, dec_p, sum_p = prepare_packet(args.in_path, args.out_dir, max_claims=args.max_claims)
        print(json.dumps(summary, indent=2, sort_keys=True))
        print(f"wrote: {md_p}\n       {dec_p}\n       {sum_p}")
    elif args.cmd == "apply":
        stats = apply_decisions(args.parsed, args.decisions, args.out)
        print(json.dumps(stats, indent=2, sort_keys=True))
    else:
        ap.print_help()
        sys.exit(2)


if __name__ == "__main__":
    main()
