# Patent Claim Shallow Dependency and Chunk Annotation Guideline

**Status:** Frozen for Stage S2 `Cascaded C2` silver parsing, gold adjudication, and training, with `schema_version = "c2-v2"` and guideline version v1 / `c2-v2`.  
**Related:** [claim-tagging-guideline.md](claim-tagging-guideline.md), [claim-tagger.md](claim-tagger.md), and [class1-local-nlp-replacement.md](../briefs/class1-local-nlp-replacement.md).

---

## 1. Label Inventories

1. **Fine POS, `PENN_TAGS`, 50 classes:** Identical to `PTTagger` in [claim-tagging-guideline.md](claim-tagging-guideline.md). **`PTTagger` POS conventions are authoritative**, including L3 rules R1–R13 and quantifier conventions such as `"one or more"`.
2. **Shallow BIO Chunks, `BIO_TAGS`, 9 classes:** `O`, `B-NP`, `I-NP`, `B-VP`, `I-VP`, `B-PP`, `I-PP`, `B-CLAUSE`, and `I-CLAUSE`.
   - Sub-NP roles `NP_HEAD`, `NP_MOD`, `DET`, and `QUANT` are **not** duplicated in BIO tags; they are read directly from `DEP_RELS` values `det`, `amod`, `compound`, and `nummod`, and from `PENN_TAGS` values `DT`, `CD`, and `JJS`.
   - Infinitival `"to"` tagged `TO` with `mark` modifying a `VB` is tagged `B-VP` or `I-VP` and never `B-CLAUSE`. Reserve `B-CLAUSE` and `I-CLAUSE` for true clause openers such as `wherein`, `whereby`, `when`, `while`, `if`, `so that`, `such that`, `which`, and `that`.
   - Hyphens tagged `HYPH` inside an NP and possessive `'s` tagged `POS` stay inside `I-NP`; `PDT + DT`, as in `all the members`, stays in one NP.
3. **Shallow Dependency and Clausal Relations, `DEP_RELS`, 30 classes in `c2-v2`:**
   - **Nominal and argument, 20:** `root`, `nsubj`, `obj`, `iobj`, `obl`, `nmod`, `nmod:of`, `nmod:poss`, `amod`, `compound`, `det`, `nummod`, `appos`, `case`, `neg`, `advmod`, `mark`, `punct`, `expl`, and `dep`.
   - **Verbal, coordination, and clausal, 10:** `conj`, `cc`, `cop`, `aux`, `acl`, `relcl`, `advcl`, `ccomp`, `xcomp`, and `parataxis`.
   - **Key v2 separations over v1:**
     - `aux`, covering `aux` and `aux:pass` such as `"is coupled"` and `"may comprise"`, is **distinct** from `cop`, as in `"is rigid"` and `"is a metal"`.
     - `nmod`, for non-`of` nominal modifiers such as `"a bore in the housing"`, is **distinct** from `obl`, for verbal or adjectival obliques such as `"coupled to the housing"` and `"consisting of steel"`.
     - `expl`, as in `"there is"` and `"it is"`, is distinct from `nsubj`.

---

## 2. Patent Claim Structural Conventions

Settled for silver and gold.

| Construction | Head and Arc Convention | Rationale |
|---|---|---|
| **Container + `of`**, such as `a plurality of members`, `a set of blades`, or `a group of layers` | Keep the standard UD head: the container noun `plurality`, `set`, or `group` is head, and `members` attaches via `nmod:of` with `of` as `case` on `members`. | Matches UD and Stanza cleanly without brittle tree inversions; `PTGrammar` deterministically handles container-noun `nmod:of` introduction. |
| **Quantifiers**, such as `one or more X`, `at least one X`, and `two or more X` | `X` is the nominal head. `one` attaches via `nummod`; `more` attaches via `conj` with `or` as `cc`; `at least` attaches to `one` or `X` with `at` as `case` and `least` as `nmod` or `advmod`. | Preserves `X` as the NP head for antecedent resolution. |
| **Means-plus-function**, such as `means for <VBG> ...` and `said cover means` | `means` is `NN` and serves as the nominal head. `<VBG>` attaches to `means` via `acl`, with `for` as `mark` or `case` on `<VBG>`. | Keeps 112(f) `means` head uniform across singular and plural. |
| **Method step wrappers**, such as `the step of <VBG> ...` | `step` is `NN` and serves as head; `<VBG>` attaches to `step` via `acl`, with `of` as `mark` on `<VBG>`. | Preserves clause subordination under `step`. |
| **Purpose predicates**, such as `configured`, `adapted`, or `operable to <VB>` | In a reduced relative such as `a processor configured to receive`, `configured` attaches to `processor` via `acl`, `receive` attaches to `configured` via `xcomp`, and `to` attaches to `receive` via `mark`. In a copular or passive clause such as `wherein the processor is configured to receive`, preserve the clausal label `advcl`, `relcl`, or `root` on `configured`, with `is` as `aux` on `configured` and `receive` as `xcomp`. | Preserves the main-clause versus reduced-relative distinction. |
| **Markush groups**, such as `selected from the group consisting of A, B, and C` | `consisting` attaches as `acl` on `group`; `A` attaches as `obl` on `consisting` with `of` as `case`; `B` and `C` attach as `conj` on `A` with `and` or `or` as `cc` on `C`. Nested coordinations use hierarchical `conj` trees. | Supports arbitrary nesting without flat `COORD-NP`. |
| **Reference numerals**, such as `a housing (10)` | `10`, tagged `CD`, attaches to `housing` via `appos`; `(` and `)` attach to `10` via `punct`. | Isolates reference signs cleanly from NP head and modifiers. |
| **Claim references**, such as `the apparatus of claim 1` and `claims 1-3` | `claim` or `claims`, tagged `NN` or `NNS`, attaches to `apparatus` via `nmod:of` with `of` as `case`; `1` or `1-3`, tagged `CD`, attaches to `claim` or `claims` via `nummod`. | Uniform representation for dependency verification. |
| **Claim transitions**, such as `comprising`, `consisting`, `including`, and `having` | The transition is `VBG` attaching as `acl` to the preamble subject head such as `apparatus` or `method`. Listed elements attach as `obj` for the first element and `conj` for subsequent semicolon-delimited elements. | Matches patent claim preamble-to-body structure. |
| **Negation**, such as `not`, `never`, `n't`, `no`, and `without` | `neg` attaching to the negated predicate or nominal head. | Preserves negation scope for claim and specification checks. |
| **Audited compounds**, such as `locking tab` and `printed circuit` | The modifier attaches to the following noun head as `compound` for `NN` or `amod` for `JJ` with `-ed` participles. Never creates a cycle or drops `root`. | Matches `claim-compounds.json` and `PTTagger` R13. |

---

## 3. Evaluation and Adjudication Rules

- **Tokenization:** Exact `PTGrammar.ClaimTokenizer` UTF-8 spans, verified 100% identical to `tools/c2-parser/schema.py` across `silver_dev` and `gold`.
- **Evaluation metrics**, reported overall and per length stratum of short ≤110, medium 111–250, and long >250:
  - `pos`: Exact Penn POS accuracy, compared directly against `PTTagger` on the same `gold_test`.
  - `bio_np_f1`: CoNLL and seqeval exact-span NP F1.
  - `uas` and `las`: CoNLL punctuation-excluded UAS and LAS, **counting any cross-window severed gold head as an error**, alongside `uas_with_punct` and `las_with_punct` for reference.
- **Partial gold adjudication:** Fully adjudicate `gold_test`, comprising 150 stratified claims and ~28k tokens. On `gold_train` of 750 claims and `gold_dev` of 100 claims, adjudicate tokens where teachers disagree or where `PTGrammar`-critical arcs occur. Unadjudicated tokens may carry a `-100` mask in training loss or retain agreed teacher labels with provenance.
