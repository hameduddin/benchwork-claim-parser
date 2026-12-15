#!/usr/bin/env python3
"""GPU multi-teacher silver parser for Stage S2 (Cascaded C2, schema c2-v2).

Recommended pipeline (per Opus 5.5 review P0-1 / P0-2):
  1. On Mac, pre-tag claims with Swift `pt nlp pretag <in.jsonl> -o <pretagged.jsonl>` (uses exact Swift
     `ClaimTokenizer` spans + 96.1% `PTTagger` POS tags).
  2. On GPU, run Stanza (`package=default_accurate`, `lemma_pretagged=True, depparse_pretagged=True`) so the
     accurate transformer dependency parser consumes `PTTagger`'s 96.1% patent POS tags instead of Stanza's
     89.5% EWT POS tags.
  3. Persist ALL raw teacher fields (`raw_heads`, `raw_ud_rels`, `raw_upos`, `raw_lemma`, `pttagger_pos`,
     `stanza_xpos`, `repairs_fired`, `teacher_meta`, plus full spaCy parse when `--spacy-crosscheck` is set)
     and write `<output>.stats.json` with exact per-stratum drop counters so Rental #1 is zero-regret.

Resumable: truncates any incomplete trailing line from an interrupted run and skips already-processed
`(pat_no, claim_no)` pairs on restart.
"""
import argparse
import collections
import json
import os
import pathlib
import shutil
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import schema  # noqa: E402

TRANSITIONS = {"comprising", "consisting", "including", "having"}
PURPOSE_VERBS = {"configured", "adapted", "operable", "arranged", "designed", "constructed"}
NOUN_TAGS = {"NN", "NNS", "NNP", "NNPS"}
MULTI_PP_PHRASES = {
    ("in", "accordance", "with"),
    ("with", "respect", "to"),
    ("in", "response", "to"),
    ("in", "addition", "to"),
    ("in", "relation", "to"),
    ("prior", "to"),
    ("according", "to"),
    ("based", "on"),
    ("at", "least"),
    ("such", "as"),
    ("instead", "of"),
    ("out", "of"),
    ("up", "to"),
    ("due", "to"),
    ("along", "with"),
    ("together", "with"),
}
MULTI_CLAUSE_PHRASES = {
    ("in", "order", "that"),
    ("in", "order", "to"),
    ("as", "long", "as"),
    ("as", "well", "as"),
    ("so", "that"),
    ("such", "that"),
    ("even", "though"),
    ("provided", "that"),
}


def load_compounds(path):
    if not path or not os.path.exists(path):
        return set()
    data = json.load(open(path, encoding="utf-8"))
    if isinstance(data, dict):
        pairs = data.get("pairs") or data.get("compounds") or []
    else:
        pairs = data
    return set(pairs)


def has_cycle_or_invalid(heads):
    """Validate 1-indexed dependency head array: every head in 0..n, at least one root (0), and acyclic."""
    n = len(heads)
    if n == 0:
        return False
    has_root = False
    for i, h in enumerate(heads):
        if not isinstance(h, int) or h < 0 or h > n or h == i + 1:
            return True
        if h == 0:
            has_root = True
    if not has_root:
        return True
    state = [0] * n
    for start in range(n):
        cur = start
        path = []
        while state[cur] == 0:
            state[cur] = 1
            path.append(cur)
            h = heads[cur]
            if h == 0:
                break
            cur = h - 1
            if state[cur] == 1:
                return True
        for node in path:
            state[node] = 2
    return False


def _is_ancestor(heads, anc_idx, desc_idx):
    cur = desc_idx
    steps = 0
    n = len(heads)
    while steps <= n:
        if cur == anc_idx:
            return True
        h = heads[cur]
        if h <= 0 or h > n:
            return False
        cur = h - 1
        steps += 1
    return False


def _safe_promote_child_to_parent(heads, rels, parent_idx, child_idx, new_parent_rel):
    n = len(heads)
    if heads[child_idx] != parent_idx + 1:
        return False
    old_head = heads[parent_idx]
    old_rel = rels[parent_idx]
    heads[child_idx] = old_head
    rels[child_idx] = old_rel
    for k in range(n):
        if k != child_idx and heads[k] == parent_idx + 1:
            heads[k] = child_idx + 1
    heads[parent_idx] = child_idx + 1
    rels[parent_idx] = new_parent_rel
    return True


def _safe_set_head(heads, child_idx, new_head_1idx):
    if new_head_1idx == child_idx + 1:
        return False
    if new_head_1idx > 0 and _is_ancestor(heads, child_idx, new_head_1idx - 1):
        return False
    if heads[child_idx] == 0 and new_head_1idx != 0:
        if sum(1 for h in heads if h == 0) <= 1:
            return False
    heads[child_idx] = new_head_1idx
    return True


def _match_multi_phrases(low, phrases):
    n = len(low)
    spans = []
    i = 0
    max_len = max(len(p) for p in phrases)
    while i < n:
        matched = 0
        for L in range(min(max_len, n - i), 1, -1):
            if tuple(low[i : i + L]) in phrases:
                matched = L
                break
        if matched:
            spans.append((i, i + matched))
            i += matched
        else:
            i += 1
    return spans


def derive_bio(words, pos_tags, heads, rels):
    """Derive all 9 BIO shallow chunk tags (O, B/I-NP, B/I-VP, B/I-PP, B/I-CLAUSE) per guideline v1."""
    n = len(words)
    low = [w.lower() for w in words]
    bio = ["O"] * n

    reserved = [False] * n
    for s, e in _match_multi_phrases(low, MULTI_CLAUSE_PHRASES):
        bio[s] = "B-CLAUSE"
        for k in range(s + 1, e):
            bio[k] = "I-CLAUSE"
        for k in range(s, e):
            reserved[k] = True
    for s, e in _match_multi_phrases(low, MULTI_PP_PHRASES):
        if any(reserved[k] for k in range(s, e)):
            continue
        bio[s] = "B-PP"
        for k in range(s + 1, e):
            bio[k] = "I-PP"
        for k in range(s, e):
            reserved[k] = True

    np_left_rels = {"det", "amod", "compound", "nummod", "nmod:poss"}
    is_np_head = [pos_tags[i] in ("NN", "NNS", "NNP", "NNPS", "PRP") and not reserved[i] for i in range(n)]
    in_np = list(is_np_head)
    changed = True
    while changed:
        changed = False
        for i in range(n):
            if reserved[i] or in_np[i]:
                continue
            h = heads[i] - 1
            if 0 <= h < n and in_np[h] and i < h and rels[i] in np_left_rels:
                if all(
                    (not reserved[k]) and (in_np[k] or rels[k] in np_left_rels or pos_tags[k] in ("HYPH", "POS"))
                    for k in range(i + 1, h)
                ):
                    in_np[i] = True
                    changed = True

    for i in range(n):
        if reserved[i] or in_np[i]:
            continue
        if pos_tags[i] == "HYPH" and i > 0 and i + 1 < n and in_np[i - 1] and in_np[i + 1]:
            in_np[i] = True
        elif pos_tags[i] == "POS" and i > 0 and in_np[i - 1]:
            in_np[i] = True

    for i in range(n):
        if reserved[i]:
            continue
        if in_np[i]:
            starts_det = pos_tags[i] in ("DT", "PDT", "WDT", "PRP$") and not (
                i > 0 and pos_tags[i] == "DT" and pos_tags[i - 1] == "PDT"
            )
            if i == 0 or not in_np[i - 1] or starts_det:
                bio[i] = "B-NP"
            else:
                bio[i] = "I-NP"
        elif pos_tags[i] == "TO" and rels[i] == "mark" and 0 <= heads[i] - 1 < n and pos_tags[heads[i] - 1].startswith("VB"):
            # Infinitival "to" modifying a verb belongs to VP, not CLAUSE (claim-dependency-guideline.md §1).
            bio[i] = "I-VP" if (i > 0 and bio[i - 1].endswith("-VP")) else "B-VP"
        elif pos_tags[i] in ("IN", "TO") and rels[i] in ("case", "neg"):
            bio[i] = "I-PP" if (i > 0 and bio[i - 1].endswith("-PP")) else "B-PP"
        elif pos_tags[i] in ("WRB", "WDT") or rels[i] == "mark":
            bio[i] = "I-CLAUSE" if (i > 0 and bio[i - 1].endswith("-CLAUSE")) else "B-CLAUSE"
        elif pos_tags[i].startswith("VB") or pos_tags[i] == "MD":
            bio[i] = "I-VP" if (i > 0 and bio[i - 1].endswith("-VP")) else "B-VP"
    return bio


def map_ud_rel(deprel):
    if deprel in schema.UD_TO_PATENT_DEP:
        return schema.UD_TO_PATENT_DEP[deprel]
    base = deprel.split(":")[0]
    return schema.UD_TO_PATENT_DEP.get(base, "dep")


def apply_patent_l3_repairs(words, pos_tags, heads, rels, compounds, raw_ud_rels=None, pretagged_pos=False):
    """Cycle-safe deterministic patent L3 repair rules (R1-R13 + nmod:of + neg) returning `(pos, heads, rels, fired)`.

    When `pretagged_pos=True` (tags came from 96.1% Swift `PTTagger`), POS tags are treated as authoritative
    except on hard closed-class guards (R1/R2/R4/R7/R10) while structural dependency repairs still run cleanly.
    """
    n = len(words)
    pos_tags = list(pos_tags)
    heads = list(heads)
    rels = list(rels)
    raw = list(raw_ud_rels) if raw_ud_rels is not None else list(rels)
    low = [w.lower() for w in words]
    fired = set()

    for i in range(n):
        next_pos = pos_tags[i + 1] if i + 1 < n else ""
        prev_pos = pos_tags[i - 1] if i > 0 else ""

        # R1 / R1b: leading claim number + period
        if i == 0 and words[0].isdigit() and n > 1 and words[1] == ".":
            if pos_tags[0] != "LS" or pos_tags[1] != ".":
                fired.add("R1")
            pos_tags[0] = "LS"
            pos_tags[1] = "."

        # R2: claim reference ("claim 1", "claims 1-3")
        if low[i] in ("claim", "claims") and i + 1 < n and words[i + 1] and words[i + 1][0].isdigit():
            want = "NN" if low[i] == "claim" else "NNS"
            if pos_tags[i] != want or pos_tags[i + 1] != "CD":
                fired.add("R2")
            pos_tags[i] = want
            pos_tags[i + 1] = "CD"

        # R11: word before an inner hyphen of a compound noun ("start - up") -> NN
        if not pretagged_pos and pos_tags[i] == "VB" and i + 2 < n and words[i + 1] == "-":
            pos_tags[i] = "NN"
            fired.add("R11")

        # R10: inner hyphen -> HYPH
        if words[i] == "-" and 0 < i < n - 1:
            if pos_tags[i] != "HYPH":
                fired.add("R10")
            pos_tags[i] = "HYPH"

        # R12: singular/patent "means" ("means for", "said cover means", "a carrier means") -> NN
        if low[i] == "means":
            if (i + 1 < n and low[i + 1] == "for") or (
                i > 0 and prev_pos in ("NN", "JJ", "NNP", "DT") and pos_tags[i] in ("NNS", "VBZ")
            ):
                if pos_tags[i] != "NN":
                    fired.add("R12")
                pos_tags[i] = "NN"

        # R3: "said" before a noun phrase -> DT + det (safely rewire if parser made "said" govern the noun)
        if low[i] == "said" and next_pos in ("NN", "NNS", "NNP", "NNPS", "JJ", "CD", "VBG", "VBN"):
            was_verb = pos_tags[i].startswith("VB")
            if pos_tags[i] != "DT" or rels[i] != "det":
                fired.add("R3")
            pos_tags[i] = "DT"
            if was_verb or any(heads[k] == i + 1 and pos_tags[k] in NOUN_TAGS for k in range(i + 1, min(n, i + 6))):
                target = None
                for k in range(i + 1, min(n, i + 6)):
                    if heads[k] == i + 1 and pos_tags[k] in NOUN_TAGS:
                        target = k
                        break
                if target is not None:
                    _safe_promote_child_to_parent(heads, rels, i, target, "det")
                elif heads[i + 1] == i + 1 and next_pos in NOUN_TAGS:
                    _safe_promote_child_to_parent(heads, rels, i, i + 1, "det")
                else:
                    rels[i] = "det"
            else:
                rels[i] = "det"

        # R4: wherein / whereby / whereupon -> WRB + mark
        if low[i] in ("wherein", "whereby", "whereupon"):
            if pos_tags[i] != "WRB" or rels[i] != "mark":
                fired.add("R4")
            pos_tags[i] = "WRB"
            rels[i] = "mark"

        # R5: claim transition ("comprising", "consisting", "including", "having") -> VBG
        if not pretagged_pos and low[i] in TRANSITIONS:
            after_preamble = i > 0 and (
                prev_pos in (",", "NN", "NNS", "NNP", "NNPS", "CD", ":") or words[i - 1] == ","
            )
            before_punct = i + 1 < n and words[i + 1] in (":", ",")
            if after_preamble or before_punct:
                if pos_tags[i] != "VBG":
                    fired.add("R5")
                pos_tags[i] = "VBG"

        # R7: "at least" -> IN JJS
        if low[i] == "at" and i + 1 < n and low[i + 1] == "least":
            if pos_tags[i] != "IN" or pos_tags[i + 1] != "JJS":
                fired.add("R7")
            pos_tags[i] = "IN"
            pos_tags[i + 1] = "JJS"

        # R8: purpose predicates ("configured to <verb>") -> VBN TO VB; copula/aux-safe arc repair
        if low[i] in PURPOSE_VERBS and i + 2 < n and low[i + 1] == "to" and words[i + 2].isalpha():
            if not pretagged_pos:
                pos_tags[i] = "VBN"
                pos_tags[i + 1] = "TO"
                if pos_tags[i + 2].startswith("N") or pos_tags[i + 2] in ("VBP", "JJ"):
                    pos_tags[i + 2] = "VB"
            has_cop_or_aux = any(heads[k] == i + 1 and rels[k] in ("cop", "aux") for k in range(n))
            is_clausal = rels[i] in ("root", "advcl", "relcl", "ccomp", "conj", "parataxis")
            if not has_cop_or_aux and not is_clausal and rels[i] != "acl":
                rels[i] = "acl"
                fired.add("R8")
            if _safe_set_head(heads, i + 2, i + 1):
                if rels[i + 2] != "xcomp":
                    fired.add("R8")
                rels[i + 2] = "xcomp"
            if _safe_set_head(heads, i + 1, i + 3):
                rels[i + 1] = "mark"

        # R9: prenominal past participle ("a fixed member", "said coupled die") -> JJ (+ cycle-safe amod)
        if not pretagged_pos and pos_tags[i] == "VBN" and i > 0 and next_pos in ("NN", "NNS") and prev_pos in ("DT", "JJ", "PRP$", "CD"):
            pos_tags[i] = "JJ"
            fired.add("R9")
            if heads[i + 1] == i + 1:
                _safe_promote_child_to_parent(heads, rels, i, i + 1, "amod")
            elif heads[i] == i + 2 and rels[i] in ("acl", "dep"):
                rels[i] = "amod"

        # R13: audited claim-compound pairs -> cycle-safe JJ/NN + amod/compound
        if (
            i + 1 < n
            and (pos_tags[i].startswith("VB") or (pretagged_pos and heads[i + 1] == i + 1))
            and next_pos in ("NN", "NNS")
            and f"{low[i]} {low[i + 1]}" in compounds
        ):
            new_pos = "JJ" if low[i].endswith("ed") else "NN"
            new_rel = "amod" if new_pos == "JJ" else "compound"
            if not pretagged_pos:
                pos_tags[i] = new_pos
            if heads[i + 1] == i + 1:
                _safe_promote_child_to_parent(heads, rels, i, i + 1, new_rel)
                fired.add("R13")
            elif _safe_set_head(heads, i, i + 2):
                rels[i] = new_rel
                fired.add("R13")

    # Second pass: nmod:of (ONLY when raw UD was nmod AND parent is nominal!) and neg refinement.
    for i in range(n):
        if low[i] == "of" and rels[i] == "case":
            h = heads[i] - 1
            if 0 <= h < n and raw[h].split(":")[0] == "nmod":
                parent_of_h = heads[h] - 1
                if 0 <= parent_of_h < n and pos_tags[parent_of_h] in NOUN_TAGS:
                    if rels[h] != "nmod:of":
                        fired.add("nmod:of")
                    rels[h] = "nmod:of"
        if low[i] in ("not", "never", "n't") and rels[i] == "advmod":
            rels[i] = "neg"
            fired.add("neg")
        elif low[i] == "no" and rels[i] in ("det", "advmod"):
            rels[i] = "neg"
            fired.add("neg")
        elif low[i] == "without" and rels[i] in ("case", "mark"):
            rels[i] = "neg"
            fired.add("neg")

    return pos_tags, heads, rels, sorted(fired)


def load_done_and_repair_trailing(output_path):
    """Read completed `(pat_no, claim_no)` pairs and truncate any incomplete trailing line from an interrupted run."""
    done = set()
    if not os.path.exists(output_path):
        return done
    last_good_offset = 0
    needs_truncate = False
    with open(output_path, "rb") as fh:
        while True:
            raw_line = fh.readline()
            if not raw_line:
                break
            if not raw_line.endswith(b"\n"):
                needs_truncate = True
                break
            try:
                r = json.loads(raw_line.decode("utf-8"))
                done.add((r["pat_no"], r["claim_no"]))
                last_good_offset = fh.tell()
            except Exception:
                needs_truncate = True
                break
    if needs_truncate:
        with open(output_path, "r+b") as fh:
            fh.truncate(last_good_offset)
    return done


def _build_pretagged_stanza_doc(batch_items):
    """Construct a Stanza Document from Swift pretagged `(words, upos, xpos)` batches."""
    from stanza.models.common.doc import Document  # noqa: PLC0415

    sents = []
    for words, upos, xpos in batch_items:
        sents.append([
            {"id": idx + 1, "text": w, "upos": u, "xpos": x}
            for idx, (w, u, x) in enumerate(zip(words, upos, xpos))
        ])
    return Document(sents)


def parse_file(input_path, output_path, compounds_path, batch_size=128, stanza_package="default_accurate",
               use_spacy_crosscheck=False, record_stanza_pos=False, use_gpu=True, max_tokens=1000):
    import stanza  # noqa: PLC0415
    from tqdm import tqdm  # noqa: PLC0415

    compounds = load_compounds(compounds_path)
    done = load_done_and_repair_trailing(output_path)

    pending = []
    with open(input_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if (r["pat_no"], r["claim_no"]) not in done:
                pending.append(r)

    has_pretags = bool(pending) and all(
        "swift_tokens" in r and "swift_spans" in r and "pttagger_pos" in r for r in pending[:5]
    )
    if pending and not has_pretags:
        print(
            "WARNING: input rows lack `pttagger_pos`/`swift_tokens`; falling back to Stanza POS. "
            "For highest quality (96.1% vs 89.5% POS), pre-tag first with `pt nlp pretag`.",
            file=sys.stderr,
        )

    if has_pretags:
        nlp = stanza.Pipeline(
            lang="en",
            processors="lemma,depparse",
            package=stanza_package,
            lemma_pretagged=True,
            depparse_pretagged=True,
            depparse_min_length_to_batch_separately=150,
            depparse_batch_size=2500,
            use_gpu=use_gpu,
            verbose=False,
        )
    else:
        nlp = stanza.Pipeline(
            lang="en",
            processors="tokenize,pos,lemma,depparse",
            package=stanza_package,
            tokenize_pretokenized=True,
            depparse_min_length_to_batch_separately=150,
            depparse_batch_size=2500,
            pos_batch_size=2500,
            use_gpu=use_gpu,
            verbose=False,
        )

    stanza_pos_nlp = None
    if has_pretags and record_stanza_pos:
        stanza_pos_nlp = stanza.Pipeline(
            lang="en",
            processors="tokenize,pos",
            package=stanza_package,
            tokenize_pretokenized=True,
            pos_batch_size=2500,
            use_gpu=use_gpu,
            verbose=False,
        )

    spacy_nlp = None
    spacy_doc_cls = None
    if use_spacy_crosscheck:
        import spacy  # noqa: PLC0415
        from spacy.tokens import Doc  # noqa: PLC0415

        if use_gpu:
            spacy.prefer_gpu()
        spacy_nlp = spacy.load("en_core_web_trf", disable=["ner", "lemmatizer"])
        spacy_doc_cls = Doc

    stats = {
        "schemaVersion": schema.SCHEMA_VERSION,
        "stanzaVersion": stanza.__version__,
        "stanzaPackage": stanza_package,
        "pretagged": has_pretags,
        "processed": collections.Counter(),
        "droppedEmpty": collections.Counter(),
        "droppedTooLong": collections.Counter(),
        "droppedLenMismatch": collections.Counter(),
        "droppedCycle": collections.Counter(),
        "droppedGpuError": collections.Counter(),
        "repairsFired": collections.Counter(),
    }

    # Length-sort pending claims so batches have uniform sequence length (3-5x faster & prevents mega-claim OOMs).
    pending.sort(key=lambda r: len(r.get("swift_tokens") or r.get("text", "").split()))

    def _run_stanza_safe(pipeline, items, build_pretagged):
        """Run Stanza on a batch; on OOM/cuDNN error, retry claim-by-claim (with cuDNN fallback) so 1 monster never kills the job."""
        import torch  # noqa: PLC0415

        try:
            inp = _build_pretagged_stanza_doc(items) if build_pretagged else items
            doc = pipeline(inp)
            if len(doc.sentences) == len(items):
                return list(doc.sentences)
        except RuntimeError:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        sents_out = []
        for item in items:
            sent = None
            for disable_cudnn in (False, True):
                prev_cudnn = torch.backends.cudnn.enabled
                try:
                    if disable_cudnn:
                        torch.backends.cudnn.enabled = False
                    d1 = pipeline(_build_pretagged_stanza_doc([item]) if build_pretagged else [item])
                    if len(d1.sentences) == 1:
                        sent = d1.sentences[0]
                    break
                except RuntimeError:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                finally:
                    torch.backends.cudnn.enabled = prev_cudnn
            sents_out.append(sent)
        return sents_out

    mode = "a" if done else "w"
    with open(output_path, mode, encoding="utf-8") as out_fh:
        for i in tqdm(range(0, len(pending), batch_size), desc="silver_parse"):
            batch = pending[i : i + batch_size]
            valid = []
            for r in batch:
                if has_pretags and "swift_tokens" in r and "pttagger_pos" in r:
                    words = r["swift_tokens"]
                    spans = r["swift_spans"]
                    pt_pos = r["pttagger_pos"]
                    if not words or len(words) != len(spans) or len(words) != len(pt_pos):
                        stats["droppedEmpty"][r.get("stratum", "unknown")] += 1
                        continue
                    if max_tokens > 0 and len(words) > max_tokens:
                        stats["droppedTooLong"][r.get("stratum", "unknown")] += 1
                        continue
                    upos = schema.penn_to_upos(words, pt_pos)
                    valid.append((r, words, spans, pt_pos, upos))
                else:
                    toks = schema.tokenize_claim(r["text"])
                    if not toks:
                        stats["droppedEmpty"][r.get("stratum", "unknown")] += 1
                        continue
                    if max_tokens > 0 and len(toks) > max_tokens:
                        stats["droppedTooLong"][r.get("stratum", "unknown")] += 1
                        continue
                    words = [t["text"] for t in toks]
                    spans = [[t["start"], t["end"]] for t in toks]
                    valid.append((r, words, spans, None, None))
            if not valid:
                continue

            if has_pretags:
                sents = _run_stanza_safe(nlp, [(w, u, x) for _, w, _, x, u in valid], build_pretagged=True)
            else:
                sents = _run_stanza_safe(nlp, [w for _, w, _, _, _ in valid], build_pretagged=False)

            stanza_pos_sents = None
            if stanza_pos_nlp is not None:
                stanza_pos_sents = _run_stanza_safe(stanza_pos_nlp, [w for _, w, _, _, _ in valid], build_pretagged=False)

            spacy_docs = None
            if spacy_nlp is not None:
                raw_docs = [spacy_doc_cls(spacy_nlp.vocab, words=w) for _, w, _, _, _ in valid]
                try:
                    spacy_docs = list(spacy_nlp.pipe(raw_docs, batch_size=min(32, batch_size)))
                except RuntimeError:
                    spacy_docs = []
                    for d in raw_docs:
                        try:
                            spacy_docs.append(spacy_nlp(d))
                        except RuntimeError:
                            spacy_docs.append(None)

            for idx, ((r, words, spans, pt_pos, _), sent) in enumerate(zip(valid, sents)):
                st = r.get("stratum") or schema.length_stratum(len(words))
                if sent is None:
                    stats["droppedGpuError"][st] += 1
                    continue
                if len(sent.words) != len(words):
                    stats["droppedLenMismatch"][st] += 1
                    continue

                raw_heads = [int(w.head) for w in sent.words]
                raw_ud_rels = [w.deprel or "dep" for w in sent.words]
                raw_upos = [w.upos or "X" for w in sent.words]
                raw_lemma = [w.lemma or w.text.lower() for w in sent.words]
                stanza_xpos = None
                if (
                    stanza_pos_sents is not None
                    and stanza_pos_sents[idx] is not None
                    and len(stanza_pos_sents[idx].words) == len(words)
                ):
                    stanza_xpos = [w.xpos if w.xpos in schema.PENN_TO_ID else "NN" for w in stanza_pos_sents[idx].words]
                elif not has_pretags:
                    stanza_xpos = [w.xpos if w.xpos in schema.PENN_TO_ID else "NN" for w in sent.words]

                base_pos = list(pt_pos) if pt_pos is not None else list(stanza_xpos)
                mapped_rels = [map_ud_rel(d) for d in raw_ud_rels]
                pos_tags, heads, rels, fired = apply_patent_l3_repairs(
                    words, base_pos, raw_heads, mapped_rels, compounds,
                    raw_ud_rels=raw_ud_rels, pretagged_pos=(pt_pos is not None),
                )
                if has_cycle_or_invalid(heads):
                    stats["droppedCycle"][st] += 1
                    continue
                bio = derive_bio(words, pos_tags, heads, rels)

                rec = {
                    "schema_version": schema.SCHEMA_VERSION,
                    "pat_no": r["pat_no"],
                    "family_id": r["family_id"],
                    "claim_no": r["claim_no"],
                    "tokens": words,
                    "spans": spans,
                    "pos": pos_tags,
                    "bio": bio,
                    "heads": heads,
                    "rels": rels,
                    "stratum": st,
                    # Raw teacher provenance (zero-regret replay if label mapping or rules evolve).
                    "raw_heads": raw_heads,
                    "raw_ud_rels": raw_ud_rels,
                    "raw_upos": raw_upos,
                    "raw_lemma": raw_lemma,
                    "repairs_fired": fired,
                    "teacher_meta": {
                        "stanza_version": stanza.__version__,
                        "stanza_package": stanza_package,
                        "pretagged": pt_pos is not None,
                        "pttagger_model_id": r.get("pttagger_model_id"),
                    },
                }
                if pt_pos is not None:
                    rec["pttagger_pos"] = pt_pos
                if stanza_xpos is not None:
                    rec["stanza_xpos"] = stanza_xpos
                    if pt_pos is not None:
                        rec["stanza_pos_disagree"] = sum(1 for a, b in zip(pt_pos, stanza_xpos) if a != b)

                if spacy_docs is not None and spacy_docs[idx] is not None:
                    sdoc = spacy_docs[idx]
                    if len(sdoc) == len(words):
                        sp_pos = [sw.tag_ for sw in sdoc]
                        sp_heads = [0 if sw.head.i == sw.i else (sw.head.i + 1) for sw in sdoc]
                        sp_rels = [sw.dep_ for sw in sdoc]
                        rec["spacy_pos"] = sp_pos
                        rec["spacy_heads"] = sp_heads
                        rec["spacy_rels"] = sp_rels
                        rec["teacher_pos_disagree"] = sum(1 for a, b in zip(sp_pos, pos_tags) if a != b)
                        rec["teacher_head_disagree"] = sum(1 for a, b in zip(sp_heads, heads) if a != b)

                out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                stats["processed"][st] += 1
                for rule in fired:
                    stats["repairsFired"][rule] += 1
            out_fh.flush()

    stats_out = {
        k: (dict(sorted(v.items())) if isinstance(v, collections.Counter) else v)
        for k, v in stats.items()
    }
    stats_path = pathlib.Path(str(output_path) + ".stats.json")
    stats_path.write_text(json.dumps(stats_out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("silver_parse stats:", json.dumps(stats_out, sort_keys=True))


def selftest():
    """Verify cycle-safe L3 repairs (R1-R13), DEP_RELS v2 (aux vs cop, nmod vs obl), all 9 BIO tags, and resume."""
    compounds = {"locking tab", "printed circuit"}

    # 1. R13 cycle-prevention
    words = ["a", "locking", "tab"]
    pos = ["DT", "VBG", "NN"]
    heads = [3, 0, 2]
    rels = ["det", "root", "obj"]
    p2, h2, r2, f2 = apply_patent_l3_repairs(words, pos, heads, rels, compounds, raw_ud_rels=rels)
    assert not has_cycle_or_invalid(h2) and p2 == ["DT", "NN", "NN"] and h2 == [3, 3, 0] and r2 == ["det", "compound", "root"]
    assert "R13" in f2

    # R9 & bare R13
    p3, h3, r3, _ = apply_patent_l3_repairs(
        ["a", "printed", "circuit"], ["DT", "VBN", "NN"], [3, 0, 2], ["det", "root", "obj"], compounds
    )
    assert not has_cycle_or_invalid(h3) and p3 == ["DT", "JJ", "NN"] and h3 == [3, 3, 0] and r3[1] == "amod"
    p3b, h3b, r3b, _ = apply_patent_l3_repairs(
        ["printed", "circuit"], ["VBN", "NN"], [0, 1], ["root", "obj"], compounds
    )
    assert not has_cycle_or_invalid(h3b) and p3b == ["JJ", "NN"] and h3b == [2, 0] and r3b[0] == "amod"

    # 2. DEP_RELS v2: aux:pass -> aux (distinct from cop), R8 preserves clausal/aux arc
    assert map_ud_rel("aux:pass") == "aux" and map_ud_rel("cop") == "cop"
    assert map_ud_rel("nmod") == "nmod" and map_ud_rel("obl") == "obl" and map_ud_rel("expl") == "expl"
    w_cop = ["wherein", "the", "processor", "is", "configured", "to", "receive"]
    p_cop = ["WRB", "DT", "NN", "VBZ", "VBN", "TO", "NN"]
    h_cop = [5, 3, 5, 5, 0, 7, 5]
    r_cop = ["mark", "det", "nsubj", "aux", "advcl", "mark", "obl"]
    pc, hc, rc, _ = apply_patent_l3_repairs(w_cop, p_cop, h_cop, r_cop, compounds)
    assert not has_cycle_or_invalid(hc) and rc[4] == "advcl" and pc[6] == "VB" and rc[6] == "xcomp" and hc[6] == 5

    # Infinitival "to" in "configured to receive" MUST be VP, NOT CLAUSE!
    bio_cop = derive_bio(w_cop, pc, hc, rc)
    assert bio_cop[5] == "I-VP" and bio_cop[6] == "I-VP", bio_cop

    # 3. nmod:of vs non-of nmod vs verb obl
    w_of = ["a", "plurality", "of", "members", "in", "steel", "consisting", "of", "iron"]
    p_of = ["DT", "NN", "IN", "NNS", "IN", "NN", "VBG", "IN", "NN"]
    h_of = [2, 0, 4, 2, 6, 4, 4, 9, 7]
    raw_of = ["det", "root", "case", "nmod", "case", "nmod", "acl", "case", "obl"]
    po, ho, ro, _ = apply_patent_l3_repairs(w_of, p_of, h_of, [map_ud_rel(d) for d in raw_of], compounds, raw_ud_rels=raw_of)
    assert ro[3] == "nmod:of" and ro[5] == "nmod" and ro[8] == "obl", ro

    # 4. penn_to_upos sanity
    upos = schema.penn_to_upos(["the", "housing", "is", "coupled", "to", "receive"], ["DT", "NN", "VBZ", "VBN", "TO", "VB"])
    assert upos == ["DET", "NOUN", "AUX", "VERB", "PART", "VERB"], upos

    # 5. derive_bio emits ALL 9 BIO classes
    w_bio = [
        "all", "the", "light", "-", "emitting", "diodes", "are", "coupled", "prior", "to",
        "activation", "so", "that", "current", "flows", ".",
    ]
    p_bio = ["PDT", "DT", "NN", "HYPH", "JJ", "NNS", "VBP", "VBN", "RB", "TO", "NN", "IN", "IN", "NN", "VBZ", "."]
    h_bio = [6, 6, 6, 5, 6, 8, 8, 0, 11, 9, 8, 15, 12, 15, 8, 8]
    r_bio = ["det", "det", "compound", "punct", "amod", "nsubj", "aux", "root", "case", "case", "obl", "mark", "mark",
             "nsubj", "advcl", "punct"]
    bio = derive_bio(w_bio, p_bio, h_bio, r_bio)
    assert set(bio) == set(schema.BIO_TAGS), (set(schema.BIO_TAGS) - set(bio), bio)
    assert bio[:6] == ["B-NP", "I-NP", "I-NP", "I-NP", "I-NP", "I-NP"]

    # 6. Crash-safe resume
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="c2-silver-selftest-"))
    try:
        p = tmp / "out.jsonl"
        p.write_text('{"pat_no":"1","claim_no":1}\n{"pat_no":"2","claim_no":', encoding="utf-8")
        done = load_done_and_repair_trailing(p)
        assert done == {("1", 1)} and p.read_text(encoding="utf-8") == '{"pat_no":"1","claim_no":1}\n'
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print("silver_parse_gpu selftest: ok")


def main():
    ap = argparse.ArgumentParser(description="GPU multi-teacher silver parser for C2 (schema c2-v2).")
    ap.add_argument("--input")
    ap.add_argument("--output")
    ap.add_argument("--compounds", default="packages/PTGrammar/Sources/PTGrammar/Resources/claim-compounds.json")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--package", default="default_accurate", help="Stanza English package (default: default_accurate)")
    ap.add_argument("--spacy-crosscheck", action="store_true")
    ap.add_argument("--record-stanza-pos", action="store_true", help="Also run Stanza POS as a disagreement column")
    ap.add_argument("--cpu", action="store_true", help="Run Stanza/spaCy on CPU (for local Docker smoke tests)")
    ap.add_argument("--max-tokens", type=int, default=1000,
                    help="Skip pathological mega-claims > N tokens (0=no limit; default 1000)")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    if not args.input or not args.output:
        ap.error("--input and --output are required unless --selftest is specified")
    parse_file(
        args.input, args.output, args.compounds, batch_size=args.batch_size, stanza_package=args.package,
        use_spacy_crosscheck=args.spacy_crosscheck, record_stanza_pos=args.record_stanza_pos, use_gpu=not args.cpu,
        max_tokens=args.max_tokens,
    )


if __name__ == "__main__":
    main()
