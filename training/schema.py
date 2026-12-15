#!/usr/bin/env python3
"""Shared C2 label inventories (schema c2-v2), UTF-8 patent claim tokenizer, claim segmentation, and length strata.

Single source of truth shared by prep_splits.py, silver_parse_gpu.py, train_c2.py, export_coreml.py, and smoke_test.py.
Normative guideline: docs/models/claim-dependency-guideline.md.
Stdlib only.
"""
import hashlib
import re

SCHEMA_VERSION = "c2-v2"

# 50 Penn Treebank classes matching PTTagger (packages/PTTagger/Sources/PTTagger/Resources/claim-tagger.b64).
# NOTE: sorted alphabetically here; Swift PTNLP must read config.json["penn_tags"] for exact index mapping.
PENN_TAGS = [
    "$", "''", ",", "-LRB-", "-RRB-", ".", ":", "ADD", "AFX", "CC", "CD", "DT", "EX", "FW", "HYPH", "IN", "JJ",
    "JJR", "JJS", "LS", "MD", "NFP", "NN", "NNP", "NNPS", "NNS", "PDT", "POS", "PRP", "PRP$", "RB", "RBR", "RBS",
    "RP", "SYM", "TO", "UH", "VB", "VBD", "VBG", "VBN", "VBP", "VBZ", "WDT", "WP", "WP$", "WRB", "XX", "_SP", "``",
]
PENN_TO_ID = {t: i for i, t in enumerate(PENN_TAGS)}

# Deterministic Penn XPOS -> Universal Dependencies UPOS mapping for feeding PTTagger tags into Stanza
# (`depparse_pretagged=True`). Context-sensitive `be`/`have` auxiliary refinement happens in `penn_to_upos`.
_PENN_TO_UPOS_BASE = {
    "$": "SYM", "''": "PUNCT", ",": "PUNCT", "-LRB-": "PUNCT", "-RRB-": "PUNCT", ".": "PUNCT", ":": "PUNCT",
    "ADD": "X", "AFX": "ADJ", "CC": "CCONJ", "CD": "NUM", "DT": "DET", "EX": "PRON", "FW": "X", "HYPH": "PUNCT",
    "IN": "ADP", "JJ": "ADJ", "JJR": "ADJ", "JJS": "ADJ", "LS": "X", "MD": "AUX", "NFP": "PUNCT", "NN": "NOUN",
    "NNP": "PROPN", "NNPS": "PROPN", "NNS": "NOUN", "PDT": "DET", "POS": "PART", "PRP": "PRON", "PRP$": "PRON",
    "RB": "ADV", "RBR": "ADV", "RBS": "ADV", "RP": "ADP", "SYM": "SYM", "TO": "PART", "UH": "INTJ", "VB": "VERB",
    "VBD": "VERB", "VBG": "VERB", "VBN": "VERB", "VBP": "VERB", "VBZ": "VERB", "WDT": "DET", "WP": "PRON",
    "WP$": "PRON", "WRB": "ADV", "XX": "X", "_SP": "SPACE", "``": "PUNCT",
}
_AUX_BE = {"be", "am", "is", "are", "was", "were", "been", "being"}
_AUX_HAVE = {"have", "has", "had"}
_SUBORDINATING_IN = {
    "that", "whether", "if", "because", "although", "though", "while", "whereas", "unless", "until", "since",
    "once", "before", "after",
}


def penn_to_upos(words, xpos_tags):
    """Map Penn XPOS tags (from PTTagger) to UD UPOS tags for Stanza `depparse_pretagged=True`."""
    n = len(words)
    low = [w.lower() for w in words]
    out = []
    for i, (w, tag) in enumerate(zip(low, xpos_tags)):
        upos = _PENN_TO_UPOS_BASE.get(tag, "NOUN")
        next_tag = xpos_tags[i + 1] if i + 1 < n else ""
        if tag.startswith("VB"):
            if w in _AUX_BE:
                upos = "AUX"
            elif w in _AUX_HAVE and (next_tag in ("VBN", "RB") or (i + 2 < n and next_tag == "RB" and xpos_tags[i + 2] == "VBN")):
                upos = "AUX"
        elif tag == "IN" and w in _SUBORDINATING_IN:
            upos = "SCONJ"
        elif tag == "TO" and next_tag != "VB":
            upos = "ADP"
        out.append(upos)
    return out


# BIO shallow chunk tags (nested coordination is represented via hierarchical `conj` arcs; NP_HEAD/MOD/DET/QUANT
# are read directly from DEP_RELS + PENN_TAGS per docs/models/claim-dependency-guideline.md §1).
BIO_TAGS = ["O", "B-NP", "I-NP", "B-VP", "I-VP", "B-PP", "I-PP", "B-CLAUSE", "I-CLAUSE"]
BIO_TO_ID = {t: i for i, t in enumerate(BIO_TAGS)}

# 30 frozen patent shallow dependency + clausal subordination relations (c2-v2; claim-dependency-guideline.md §1).
# Separates `aux` from `cop`, separates `nmod` from `obl`, and includes `expl`.
DEP_RELS = [
    "root", "nsubj", "obj", "iobj", "obl", "nmod", "nmod:of", "nmod:poss", "amod", "compound", "det", "nummod",
    "appos", "case", "neg", "advmod", "mark", "punct", "expl", "dep", "conj", "cc", "cop", "aux", "acl", "relcl",
    "advcl", "ccomp", "xcomp", "parataxis",
]
DEP_TO_ID = {t: i for i, t in enumerate(DEP_RELS)}

# Map full Universal Dependencies v2 labels to our 30-label c2-v2 patent schema.
UD_TO_PATENT_DEP = {
    "root": "root",
    "nsubj": "nsubj", "nsubj:pass": "nsubj", "csubj": "nsubj", "csubj:pass": "nsubj",
    "obj": "obj", "dobj": "obj",
    "iobj": "iobj",
    "obl": "obl", "obl:agent": "obl", "obl:npmod": "obl", "obl:tmod": "obl",
    "nmod": "nmod", "nmod:of": "nmod:of", "nmod:poss": "nmod:poss", "nmod:npmod": "compound", "nmod:tmod": "nmod",
    "amod": "amod",
    "compound": "compound", "compound:prt": "compound", "flat": "compound", "fixed": "compound",
    "det": "det", "det:predet": "det",
    "nummod": "nummod",
    "appos": "appos",
    "case": "case",
    "neg": "neg",
    "advmod": "advmod",
    "mark": "mark",
    "punct": "punct",
    "expl": "expl",
    "conj": "conj",
    "cc": "cc", "cc:preconj": "cc",
    "cop": "cop",
    "aux": "aux", "aux:pass": "aux",
    "acl": "acl", "acl:relcl": "relcl",
    "advcl": "advcl",
    "ccomp": "ccomp",
    "xcomp": "xcomp",
    "parataxis": "parataxis",
}

PUNCT_PENN_TAGS = {",", ".", ":", "-LRB-", "-RRB-", "``", "''", "HYPH", "NFP"}

SPLIT_PUNCT = set(b",.:;()")
WHITESPACE = set(b" \t\r\n\x0b\x0c")
HYPHENS = {"-", "\u2010", "\u2011", "\u2013"}
LEADING_HYPHENS = {"-", "\u2010", "\u2011"}

# Function-word sets mirrored verbatim from PTGrammar (ClaimTokenizerImpl.swift + ClaimChunkerImpl.swift + GrammarData.swift)
# so `join_spaced_hyphens` produces byte-identical token boundaries to Swift `ClaimTokenizerImpl.tokenize`.
_ARTICLES = {"a", "an", "the", "said", "each"}
_PREPOSITIONS = {
    "to", "of", "in", "for", "with", "by", "from", "on", "at", "into", "onto", "against",
    "between", "over", "under", "through", "via", "within", "without", "about", "along",
    "across", "around", "near", "below", "above", "behind", "off", "upon", "during", "after",
    "before", "than", "per",
}
_CONJUNCTIONS = {"and", "or", "and/or"}
_RELATIVES = {"which", "that", "who", "whom", "whose", "wherein", "whereby"}
_COPULAS = {"is", "are", "was", "were", "be", "been", "being", "has", "have", "had"}
_FINITE_VERBS = {
    "comprises", "comprise", "consists", "consist", "includes", "include",
    "defines", "define", "receives", "receive", "engages", "engage",
    "rotates", "rotate", "interprets", "interpret", "detect", "detects",
    "occurs", "occur", "abuts", "abut",
    "exists", "exist", "corresponds", "correspond", "resides", "reside",
    "communicates", "communicate", "belongs", "belong", "indicates", "indicate",
    "coincides", "coincide", "differs", "differ", "depends", "depend", "extends",
}
_BOUNDARY_ADJS = {"operative", "operable"}
_ADVERB_WORDS = {
    "securably", "rotatably", "operatively", "movably", "removably", "slidably", "pivotally",
    "fixedly", "directly", "releasably", "selectively", "resiliently",
    "axially", "radially", "circumferentially", "longitudinally", "transversely",
}
_SUBORDINATORS = {"when", "whenever", "while", "until", "unless", "because", "although", "once"}
_CLAUSE_WORDS = {
    "not", "if", "where", "whereas", "whether", "though", "since", "as", "than", "then", "also",
}
_LY_NOUNS = {
    "ally", "anomaly", "assembly", "belly", "butterfly", "family", "gully", "jelly",
    "monopoly", "poly", "rally", "reply", "subassembly", "supply",
}
_TRANSITIONS = {"comprising", "consisting", "including", "having"}


def _has_letter_or_digit(s):
    return any(ch.isalnum() for ch in s)


def _starts_with_letter(tok):
    return tok["is_word"] and bool(tok["lower"]) and tok["lower"][0].isalpha()


def _is_derivational_adverb(lower):
    return lower.endswith("ly") and len(lower) - 2 >= 2 and lower not in _LY_NOUNS


def _is_function_word(tok):
    # A capital single letter is a name ("vitamin - A", "type - B"), never the article.
    if len(tok["text"]) == 1 and tok["text"].isupper():
        return False
    low = tok["lower"]
    return (
        low in _ARTICLES
        or low in _PREPOSITIONS
        or low in _CONJUNCTIONS
        or low in _RELATIVES
        or low in _FINITE_VERBS
        or low in _COPULAS
        or low in _BOUNDARY_ADJS
        or low in _ADVERB_WORDS
        or low.startswith("there")
        or low.startswith("where")
        or _is_derivational_adverb(low)
        or low in _SUBORDINATORS
        or low in _CLAUSE_WORDS
    )


def _is_abbrev_letter(tokens, k):
    return (
        k < len(tokens)
        and tokens[k]["is_word"]
        and len(tokens[k]["lower"]) == 1
        and tokens[k]["lower"].isalpha()
        and k + 1 < len(tokens)
        and tokens[k + 1]["text"] == "."
    )


def _leading_hyphen(tok, left):
    if not tok["is_word"] or not tok["text"] or tok["text"][0] not in LEADING_HYPHENS:
        return None
    rest = tok["text"][1:]
    if left["lower"] and all(ch.isdigit() for ch in left["lower"]):
        return rest if (rest and all(ch.isdigit() for ch in rest)) else None
    if _starts_with_letter(left) and len(rest) >= 3 and all(ch.isalpha() and ch.islower() for ch in rest):
        return rest
    return None


def _join_spaced_hyphens(tokens):
    """Exact Python port of PTGrammar ClaimTokenizerImpl.joinSpacedHyphens."""
    n = len(tokens)

    def is_hyphen_atom(k):
        if k <= 0 or k + 1 >= n or tokens[k]["text"] not in HYPHENS or _is_abbrev_letter(tokens, k + 1):
            return False
        if tokens[k]["text"] == "\u2013":
            return _starts_with_letter(tokens[k - 1]) and _starts_with_letter(tokens[k + 1])
        return tokens[k - 1]["is_word"] and tokens[k + 1]["is_word"]

    out = []
    i = 0
    while i < n:
        t = tokens[i]
        if i + 1 < n and t["is_word"] and not _is_function_word(t):
            glued = _leading_hyphen(tokens[i + 1], t)
            if glued is not None:
                txt = t["text"] + "-" + glued
                out.append({
                    "start": t["start"], "end": tokens[i + 1]["end"],
                    "text": txt, "lower": txt.lower(), "is_word": True, "is_punct": False,
                })
                i += 2
                continue
        if t["is_word"] and is_hyphen_atom(i + 1):
            words = [t]
            j = i + 1
            while is_hyphen_atom(j):
                words.append(tokens[j + 1])
                j += 2
            edges_ok = not _is_function_word(words[0]) and not _is_function_word(words[-1])
            inside_ok = len(words) > 2 or all(not _is_function_word(w) for w in words)
            if edges_ok and inside_ok:
                txt = "-".join(w["text"] for w in words)
                out.append({
                    "start": t["start"], "end": words[-1]["end"],
                    "text": txt, "lower": txt.lower(), "is_word": True, "is_punct": False,
                })
                i = j
                continue
        if t["text"] in HYPHENS and t["text"] != "\u2013" and not t["is_punct"]:
            out.append({
                "start": t["start"], "end": t["end"],
                "text": t["text"], "lower": t["lower"], "is_word": False, "is_punct": True,
            })
            i += 1
            continue
        out.append(t)
        i += 1
    return out


def tokenize_claim(text):
    """UTF-8 byte-aligned tokenizer mirroring PTGrammar ClaimTokenizerImpl (including joinSpacedHyphens).

    Returns list of dicts: {"start": int, "end": int, "text": str}.
    """
    b = text.encode("utf-8")
    n = len(b)
    raw = []
    i = 0
    while i < n:
        c = b[i]
        if c in WHITESPACE:
            i += 1
            continue
        if c == 0xC2 and i + 1 < n and b[i + 1] == 0xA0:
            i += 2
            continue
        if c in SPLIT_PUNCT:
            t = chr(c)
            raw.append({"start": i, "end": i + 1, "text": t, "lower": t.lower(), "is_word": False, "is_punct": True})
            i += 1
            continue
        if c == 0xE2 and i + 2 < n and b[i + 1] == 0x80 and b[i + 2] == 0x93:
            raw.append({"start": i, "end": i + 3, "text": "\u2013", "lower": "\u2013", "is_word": False, "is_punct": True})
            i += 3
            continue
        if c == 0xE2 and i + 2 < n and b[i + 1] == 0x80 and b[i + 2] == 0x94:
            prev_ws = i == 0 or b[i - 1] in WHITESPACE or (i >= 2 and b[i - 2] == 0xC2 and b[i - 1] == 0xA0)
            next_ws = i + 3 >= n or b[i + 3] in WHITESPACE or (i + 4 < n and b[i + 3] == 0xC2 and b[i + 4] == 0xA0)
            if prev_ws and next_ws:
                raw.append({"start": i, "end": i + 3, "text": "\u2014", "lower": "\u2014", "is_word": False, "is_punct": True})
                i += 3
                continue
        start = i
        while i < n:
            ch = b[i]
            if i > start and i + 1 < n and ch == 0x2E and 0x30 <= b[i - 1] <= 0x39 and 0x30 <= b[i + 1] <= 0x39:
                i += 1
                continue
            if ch in WHITESPACE or ch in SPLIT_PUNCT:
                break
            if ch == 0xC2 and i + 1 < n and b[i + 1] == 0xA0:
                break
            if ch == 0xE2 and i + 2 < n and b[i + 1] == 0x80 and b[i + 2] == 0x93:
                break
            i += 1
        t = b[start:i].decode("utf-8", "replace")
        raw.append({
            "start": start, "end": i, "text": t, "lower": t.lower(),
            "is_word": _has_letter_or_digit(t), "is_punct": False,
        })
    joined = _join_spaced_hyphens(raw)
    return [{"start": t["start"], "end": t["end"], "text": t["text"]} for t in joined]


def split_claim_elements(words):
    """Split a patent claim into `(preamble_indices, [element_indices, ...])` for >512-subword segmentation.

    Preamble runs through the first transition colon (e.g. `comprising :`) or transition word + comma,
    capped at 80 tokens so pathological claims never starve elements of window budget.
    Elements are delimited by `;` (including the trailing `;`). If no `;` exists, returns one body element.
    """
    n = len(words)
    if n == 0:
        return [], []
    low = [w.lower() for w in words]
    preamble_end = 0
    for i in range(min(n, 80)):
        if words[i] == ":":
            preamble_end = i + 1
            break
        if low[i] in _TRANSITIONS:
            if i + 1 < n and words[i + 1] in (":", ","):
                preamble_end = i + 2
            else:
                preamble_end = i + 1
            break
    preamble = list(range(preamble_end))
    if preamble_end >= n:
        return preamble, []
    elements = []
    cur = []
    for i in range(preamble_end, n):
        cur.append(i)
        if words[i] == ";":
            elements.append(cur)
            cur = []
    if cur:
        elements.append(cur)
    return preamble, elements


def length_stratum(tok_count):
    if tok_count <= 110:
        return "short"
    if tok_count <= 250:
        return "medium"
    return "long"


_NORM_WS = re.compile(r"\s+")
_NORM_NONALNUM = re.compile(r"[^a-z0-9 ]+")


def norm_title(title):
    s = _NORM_NONALNUM.sub(" ", (title or "").lower())
    return _NORM_WS.sub(" ", s).strip()


def text_fingerprint(text):
    """Normalized SHA-256 fingerprint of claim text (catches verbatim continuation/divisional duplicates)."""
    s = _NORM_WS.sub(" ", (text or "").lower()).strip()
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:24]
