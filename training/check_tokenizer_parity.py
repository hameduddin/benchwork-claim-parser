#!/usr/bin/env python3
"""Verify 100% UTF-8 token & span parity between Swift `ClaimTokenizer` (`pt nlp pretag`) and Python `schema.py`.

Usage:
  python3 tools/c2-parser/check_tokenizer_parity.py --input ~/Developer/np-experiments/c2-data/silver_dev_pretagged.jsonl
  python3 tools/c2-parser/check_tokenizer_parity.py --selftest
"""
import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import schema  # noqa: E402


def check_file(path, max_examples=10):
    total = 0
    mismatches = 0
    examples = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if "swift_tokens" not in r or "swift_spans" not in r:
                raise ValueError(f"{path}: row {total + 1} missing swift_tokens/swift_spans (run `pt nlp pretag` first)")
            py_toks = schema.tokenize_claim(r["text"])
            py_words = [t["text"] for t in py_toks]
            py_spans = [[t["start"], t["end"]] for t in py_toks]
            total += 1
            if py_words != r["swift_tokens"] or py_spans != r["swift_spans"]:
                mismatches += 1
                if len(examples) < max_examples:
                    examples.append({
                        "pat_no": r.get("pat_no"),
                        "claim_no": r.get("claim_no"),
                        "swift_len": len(r["swift_tokens"]),
                        "py_len": len(py_words),
                        "first_diff": next(
                            (
                                (i, a, b, sa, sb)
                                for i, (a, b, sa, sb) in enumerate(
                                    zip(r["swift_tokens"], py_words, r["swift_spans"], py_spans)
                                )
                                if a != b or sa != sb
                            ),
                            None,
                        ),
                    })
    return total, mismatches, examples


def selftest():
    import tempfile  # noqa: PLC0415

    text = "1. An apparatus comprising: a light - emitting diode (2.5 mm) and claims 1 -3."
    toks = schema.tokenize_claim(text)
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as fh:
        p = pathlib.Path(fh.name)
        fh.write(json.dumps({
            "pat_no": "1", "claim_no": 1, "text": text,
            "swift_tokens": [t["text"] for t in toks],
            "swift_spans": [[t["start"], t["end"]] for t in toks],
        }) + "\n")
    try:
        tot, mis, _ = check_file(p)
        assert tot == 1 and mis == 0
        print("check_tokenizer_parity selftest: ok")
    finally:
        p.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser(description="Verify Swift vs Python ClaimTokenizer parity on pretagged JSONL.")
    ap.add_argument("--input", nargs="+", help="One or more pretagged JSONL files from `pt nlp pretag`")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    if not args.input:
        ap.error("--input is required unless --selftest is specified")
    grand_total = 0
    grand_mis = 0
    for path in args.input:
        tot, mis, ex = check_file(path)
        grand_total += tot
        grand_mis += mis
        print(f"{path}: {tot} claims checked, {mis} mismatches")
        for e in ex:
            print("  MISMATCH:", json.dumps(e))
    if grand_mis > 0:
        sys.exit(1)
    print(f"tokenizer parity: 100.0% exact match across {grand_total} claims")


if __name__ == "__main__":
    main()
