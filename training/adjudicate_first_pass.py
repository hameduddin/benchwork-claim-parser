#!/usr/bin/env python3
"""tools/c2-parser/adjudicate_first_pass.py — Populate plain-English first-pass judgements for owner confirm/flip.

Reads `<split>_decisions.jsonl` + `<split>_parsed.jsonl`, attaches:
  - `suggested_pos` / `alt_pos`: primary recommendation + single main alternative tag
  - `suggested_label` / `alt_label`: plain-English role ("Part of noun phrase", "Action / Verb", etc.)
  - `suggested_reason`: concise 1-line explanation grounded in the claim context
  - `priority`: "high" (Verb vs Non-Verb boundary that affects chunking/antecedents) or "low" (style-only non-verb split)
and pre-fills `gold_pos = suggested_pos` on rows still in `status == "pending"` (never overwrites already-reviewed rows).
"""

import argparse
import collections
import json
import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import schema  # noqa: E402

PARTICIPIAL_ADJECTIVES = {
    "adjacent",
    "corresponding",
    "existing",
    "extending",
    "following",
    "governing",
    "interlocking",
    "leading",
    "limiting",
    "matching",
    "missing",
    "moving",
    "operating",
    "opposing",
    "overlapping",
    "pending",
    "preceding",
    "protruding",
    "remaining",
    "resulting",
    "rotating",
    "sliding",
    "supporting",
    "surrounding",
    "trailing",
    "underlying",
    "working",
}

DETERMINERS = {"a", "an", "the", "said", "each", "this", "that", "these", "those", "every", "such", "another"}
BE_AUX = {"is", "are", "be", "being", "been", "was", "were"}
PREPOSITIONS_AFTER_NOUN = {"of", "in", "on", "at", "by", "from", "for", "with", "between", "within", "into", "through"}
CLAUSE_RELS = {"root", "acl", "relcl", "advcl", "ccomp", "xcomp", "parataxis"}
PRE_NOUN_RELS = {"compound", "amod", "nmod"}
IRREGULAR_VBN = {
    "become", "been", "begun", "bent", "blown", "born", "bound", "brought", "built", "burst",
    "bought", "cast", "caught", "clad", "come", "cut", "dealt", "done", "drawn", "driven", "fed",
    "felt", "fit", "fought", "found", "given", "gone", "got", "ground", "grown", "held", "hit",
    "hung", "input", "kept", "known", "laid", "led", "left", "lit", "lost", "made", "meant", "met",
    "offset", "output", "overcome", "overlaid", "paid", "preset", "put", "read", "reset", "run",
    "said", "sat", "seen", "sent", "set", "shed", "shot", "shown", "shut", "slid", "slit", "sold",
    "sought", "spent", "spit", "split", "spread", "spun", "stood", "struck", "stuck", "swung",
    "taken", "taught", "thought", "thrown", "thrust", "told", "torn", "understood", "withdrawn",
    "withheld", "worn", "wound", "written", "wrung",
}


def _can_be_vbg(low):
    return low.endswith("ing") or low.endswith("ing'")


def _can_be_vbn(low):
    if low.endswith("ed") or low.endswith("en") or low in IRREGULAR_VBN:
        return True
    if "/" in low and low.rsplit("/", 1)[-1] in IRREGULAR_VBN:
        return True
    if "-" in low and low.rsplit("-", 1)[-1] in IRREGULAR_VBN:
        return True
    return False


def is_verb(tag):
    return bool(tag) and tag.startswith("VB")


def plain_role(tag):
    if not tag:
        return "Other"
    if tag.startswith("VB"):
        if tag == "VBG":
            return "Action / Verb (-ing)"
        if tag == "VBN":
            return "Action / Verb (-ed participle)"
        return "Action / Verb"
    if tag.startswith("NN"):
        return "Part of noun phrase (Noun)"
    if tag.startswith("JJ"):
        return "Part of noun phrase (Modifier)"
    if tag.startswith("RB"):
        return "Adverb"
    if tag in ("IN", "TO"):
        return "Preposition / connector"
    if tag in ("DT", "WDT", "PDT"):
        return "Determiner"
    if tag == "CD":
        return "Number"
    return f"Other ({tag})"


def _pick_verb_tag(tags, word):
    low = word.lower()
    for t in tags:
        if is_verb(t):
            return t
    if low.endswith("ing"):
        return "VBG"
    if low.endswith("ed"):
        return "VBN"
    if low.endswith("s"):
        return "VBZ"
    return "VB"


def _pick_nonverb_tag(tags, word):
    low = word.lower()
    for pref in ("NN", "NNS", "JJ", "NNP", "RB"):
        if pref in tags:
            return pref
    for t in tags:
        if t and not is_verb(t):
            return t
    return "NNS" if low.endswith("s") and not low.endswith("ss") else "NN"


def judge_item(row, tokens, heads=None, rels=None):
    """Returns (suggested_pos, alt_pos, suggested_reason, priority)."""
    ti = row["tok_index"] - 1
    word = row["token"]
    low = word.lower()
    pt = row.get("pttagger_pos", "")
    st = row.get("stanza_pos", "")
    sp = row.get("spacy_pos", "")
    cur = row.get("current_pos", pt or st)
    rel = row.get("current_rel", "")
    head = row.get("current_head", 0)
    head_tok = tokens[head - 1] if 1 <= head <= len(tokens) else ""
    prev_tok = tokens[ti - 1].lower() if ti > 0 else ""
    next_tok = tokens[ti + 1].lower() if ti + 1 < len(tokens) else ""
    prev2_tok = tokens[ti - 2].lower() if ti > 1 else ""

    cand_tags = [t for t in (pt, st, sp, cur) if t in schema.PENN_TO_ID]
    has_verb = any(is_verb(t) for t in cand_tags)
    has_nonverb = any(not is_verb(t) for t in cand_tags)
    verb_tag = _pick_verb_tag(cand_tags, word)
    nonverb_tag = _pick_nonverb_tag(cand_tags, word)

    # 1. Non-verb vs Non-verb disagreements -> low impact on chunking.
    if not (has_verb and has_nonverb):
        if st and sp and st == sp and st in schema.PENN_TO_ID:
            sug = st
            alt = pt if pt in schema.PENN_TO_ID and pt != sug else cur
            reason = f"Stanza + spaCy agree on {plain_role(sug).lower()} (minor non-verb difference)"
        else:
            sug = cur if cur in schema.PENN_TO_ID else cand_tags[0]
            alt = next((t for t in cand_tags if t != sug), sug)
            reason = "Minor non-verb tag difference (does not change phrase boundaries)"
        return sug, alt, reason, "low"

    # 2. Pre-noun `-ed`/`-en` participle (`JJ`/`NN` vs `VBN` directly before the noun it modifies):
    is_prenoun_ed_conj = False
    if rel == "conj" and low.endswith("ed"):
        if head > ti + 1:
            is_prenoun_ed_conj = True
        elif heads and rels and 1 <= head <= len(rels):
            is_prenoun_ed_conj = rels[head - 1] in ("amod", "compound") and heads[head - 1] > ti + 1
    if verb_tag == "VBN" and ((head > ti + 1 and rel in ("amod", "compound")) or is_prenoun_ed_conj):
        sug = "JJ"
        alt = "VBN"
        prio = "low" if set(cand_tags) <= {"JJ", "VBN"} else "high"
        mod_head = heads[head - 1] if (is_prenoun_ed_conj and head <= ti + 1 and heads and 1 <= head <= len(heads)) else head
        mod_tok = tokens[mod_head - 1] if 1 <= mod_head <= len(tokens) else head_tok
        reason = f"Describes following noun '{mod_tok}' inside the noun phrase"
        return sug, alt, reason, prio

    # 3. Pre-noun `-ing` compound/modifier (`computing system`, `measuring device`, `determining unit`, `corresponding TxFIFO`):
    if low.endswith("ing") and head > ti + 1 and rel in ("compound", "amod"):
        if low in PARTICIPIAL_ADJECTIVES and "JJ" in cand_tags:
            sug = "JJ"
        else:
            sug = "NN" if "NN" in cand_tags else nonverb_tag
        reason = f"Modifies following noun '{head_tok}' inside the noun phrase"
        return sug, verb_tag, reason, "high"

    # 4. `-ing` noun head right after a determiner / ordinal (`the weighting is`, `the classifying the sample`, `a first weighting`)
    if low.endswith("ing") and (
        prev_tok in DETERMINERS or (prev2_tok in DETERMINERS and prev_tok in ("first", "second", "third", "fourth"))
    ):
        if (
            prev_tok in ("the", "said", "such")
            or next_tok in BE_AUX
            or next_tok in PREPOSITIONS_AFTER_NOUN
            or next_tok in (",", ";", ".", "that", "which", "and", "or")
        ):
            sug = "NN"
            reason = f"Noun after '{prev_tok}' (not an action verb)"
            return sug, verb_tag, reason, "high"

    # 5. Pre-noun compound where a base/finite verb was mistaken (`a resume workflow request`, `move commands`, `read/write head`, `flow service settings`)
    if rel == "compound" and head > ti + 1 and verb_tag in ("VB", "VBP", "VBZ", "VBD"):
        sug = "NN" if "NN" in cand_tags else nonverb_tag
        reason = f"Modifies following noun '{head_tok}' inside the noun phrase"
        return sug, verb_tag, reason, "high"

    # 6. `to <word>` disambiguation (`to cache responsive to` vs `to compare the packets`)
    if prev_tok == "to" and verb_tag == "VB":
        if st == "NN" and sp == "NN":
            reason = "Noun object after preposition 'to' (Stanza + spaCy agree)"
            return "NN", "VB", reason, "high"
        if next_tok in DETERMINERS or next_tok in ("a", "an", "the", "said", "each"):
            reason = f"Infinitive verb 'to {word} {next_tok}…'"
            return "VB", nonverb_tag, reason, "high"

    # 7. Passive or post-noun `-ed` participle (`coupled to`, `received from`, `is configured`, `defined by`)
    if verb_tag == "VBN" and _can_be_vbn(low) and (
        prev_tok in BE_AUX
        or next_tok in ("by", "to", "from", "in", "into", "onto", "on", "with", "at", "through", "between", "for")
        or (head < ti + 1 and rel in CLAUSE_RELS | {"conj"})
    ):
        reason = f"Passive or post-noun participle ('{word} {next_tok}…')" if next_tok else "Passive/participle verb"
        return "VBN", nonverb_tag, reason, "high"

    # 7b. Morphologically impossible VBG/VBN (`adjacent`, `operable`, `viewable`, `proximate`, `relative`, `output`)
    if (verb_tag == "VBG" and not _can_be_vbg(low)) or (verb_tag == "VBN" and not _can_be_vbn(low)):
        sug = "JJ" if (low.endswith(("able", "ible", "ent", "ant", "ive", "ate")) and "JJ" in cand_tags) else nonverb_tag
        reason = f"Not a participle form — {plain_role(sug).lower()}"
        return sug, verb_tag, reason, "high"

    # 8. `-s` word (`NNS` vs `VBZ`): e.g. `device controls said generator` vs `changes in resistance`
    if verb_tag == "VBZ" and nonverb_tag in ("NNS", "NN"):
        if prev_tok in DETERMINERS or next_tok in ("of", "in", "between", "for", "with", ",", ";", "."):
            if not (st == "VBZ" and sp == "VBZ" and rel in CLAUSE_RELS | {"conj"}):
                reason = f"Plural noun ('{prev_tok} {word} {next_tok}')"
                return "NNS", "VBZ", reason, "high"
        if st == "VBZ" and sp == "VBZ":
            reason = f"Main/clause action verb ('{word} {next_tok}…')"
            return "VBZ", "NNS", reason, "high"

    # 9. `imagewise` / `-wise` / `-ly` adverbs mis-tagged as verbs
    if (low.endswith("wise") or low.endswith("ly")) and "RB" in cand_tags:
        return "RB", verb_tag, f"Adverb modifying '{next_tok or head_tok}'", "high"

    # 10. Strong dual-parser agreement on clause verb (`dip into`, `compares`, `controls`, `storing data`)
    if st == sp and is_verb(st) and rel in CLAUSE_RELS | {"conj"}:
        if not ((st == "VBG" and not _can_be_vbg(low)) or (st == "VBN" and not _can_be_vbn(low))):
            reason = f"Clause action verb (Stanza + spaCy agree on {st})"
            return st, nonverb_tag, reason, "high"

    # 11. Strong dual-parser agreement on noun/modifier (`and process (A2)`, `and changes in`)
    if st == sp and not is_verb(st):
        reason = f"Part of noun phrase (Stanza + spaCy agree on {st})"
        return st, verb_tag, reason, "high"

    # 12. Clause `-ing` participle with object/prep (`storing`, `executing`, `comprising`)
    if verb_tag == "VBG" and _can_be_vbg(low) and rel in CLAUSE_RELS | {"conj"} and prev_tok not in DETERMINERS:
        reason = f"Participle action verb in clause ('{word} {next_tok}…')"
        return "VBG", nonverb_tag, reason, "high"

    # 13. Fallback: keep current tag if 2 of 3 taggers agree, otherwise prefer nonverb inside NP / verb in clause
    votes = collections.Counter(t for t in (pt, st, sp) if t in schema.PENN_TO_ID)
    top_tag, top_cnt = votes.most_common(1)[0]
    if top_cnt >= 2:
        alt = nonverb_tag if is_verb(top_tag) else verb_tag
        reason = f"Majority tagger consensus ({top_cnt}/3 agree on {top_tag})"
        return top_tag, alt, reason, "high"
    sug = cur if cur in schema.PENN_TO_ID else top_tag
    alt = nonverb_tag if is_verb(sug) else verb_tag
    return sug, alt, "Ambiguous — please verify in claim context", "high"


def process_split(dec_path, parsed_path):
    dec_path = pathlib.Path(dec_path)
    parsed_path = pathlib.Path(parsed_path)
    claims = {}
    c_idx = 0
    with open(parsed_path, encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            rec = json.loads(line)
            claims[c_idx] = (rec["tokens"], rec.get("heads"), rec.get("rels"))
            c_idx += 1

    rows = []
    stats = collections.Counter()
    with open(dec_path, encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            row = json.loads(line)
            toks, heads, rels = claims.get(row["claim_index"], ([], None, None))
            sug, alt, reason, prio = judge_item(row, toks, heads=heads, rels=rels)
            row["suggested_pos"] = sug
            row["alt_pos"] = alt
            row["suggested_label"] = plain_role(sug)
            row["alt_label"] = plain_role(alt)
            row["suggested_reason"] = reason
            row["priority"] = prio
            if row.get("status", "pending") == "pending":
                row["gold_pos"] = sug
            stats[f"prio_{prio}"] += 1
            if sug != row.get("current_pos"):
                stats[f"changed_{prio}"] += 1
            rows.append(row)

    fd, tmp_name = tempfile.mkstemp(prefix=".adj-fp-", dir=str(dec_path.parent))
    tmp_path = pathlib.Path(tmp_name)
    try:
        with open(fd, "w", encoding="utf-8") as fout:
            for r in rows:
                fout.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
        tmp_path.replace(dec_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return dict(stats)


def main():
    ap = argparse.ArgumentParser(description="Run first-pass patent linguistics judgements on adjudication packets.")
    ap.add_argument("--adjudicate-dir", default="/Users/ismail/Developer/np-experiments/c2-data/adjudicate")
    ap.add_argument("--parsed-dir", default="/Users/ismail/Developer/np-experiments/c2-data/parsed")
    ap.add_argument("--splits", nargs="+", help="Optional split stems to process (e.g. gold_dev gold_train)")
    args = ap.parse_args()
    adj_dir = pathlib.Path(args.adjudicate_dir)
    parsed_dir = pathlib.Path(args.parsed_dir)
    want_splits = set(args.splits) if args.splits else None
    for dec in sorted(adj_dir.glob("*_decisions.jsonl")):
        stem = dec.name[: -len("_decisions.jsonl")]
        if want_splits is not None and stem not in want_splits:
            continue
        parsed = parsed_dir / f"{stem}_parsed.jsonl"
        if not parsed.is_file():
            continue
        st = process_split(dec, parsed)
        print(f"{stem}: {st}")


if __name__ == "__main__":
    main()
