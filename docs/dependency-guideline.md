# Patent Claim Shallow Dependency & Chunk Annotation Guideline (v1 / `c2-v2`)

**Status:** Frozen for Stage S2 (`Cascaded C2`) silver parsing, gold adjudication, and training (`schema_version = "c2-v2"`).  
**Related:** [claim-tagging-guideline.md](claim-tagging-guideline.md), [claim-tagger.md](claim-tagger.md), [class1-local-nlp-replacement.md](../briefs/class1-local-nlp-replacement.md).

---

## 1. Label Inventories

1. **Fine POS (`PENN_TAGS`, 50 classes):** Identical to `PTTagger` ([claim-tagging-guideline.md](claim-tagging-guideline.md)). **`PTTagger` POS conventions are authoritative** (including L3 rules R1–R13 and quantifier conventions such as `"one or more"`).
2. **Shallow BIO Chunks (`BIO_TAGS`, 9 classes):** `O`, `B-NP`, `I-NP`, `B-VP`, `I-VP`, `B-PP`, `I-PP`, `B-CLAUSE`, `I-CLAUSE`.
   - Sub-NP roles (`NP_HEAD`, `NP_MOD`, `DET`, `QUANT`) are **not** duplicated in BIO tags; they are read directly from `DEP_RELS` (`det`, `amod`, `compound`, `nummod`) and `PENN_TAGS` (`DT`, `CD`, `JJS`).
   - Infinitival `"to"` (`TO` + `mark` modifying a `VB`) is tagged `B-VP` / `I-VP` (never `B-CLAUSE`), keeping `B-CLAUSE`/`I-CLAUSE` for true clause openers (`wherein`, `whereby`, `when`, `while`, `if`, `so that`, `such that`, `which`, `that`).
   - Hyphens (`HYPH`) inside an NP and possessive `'s` (`POS`) stay inside `I-NP`; `PDT + DT` (`all the members`) stays in one NP.
3. **Shallow Dependency & Clausal Relations (`DEP_RELS`, 30 classes — `c2-v2`):**
   - **Nominal & argument (20):** `root`, `nsubj`, `obj`, `iobj`, `obl`, `nmod`, `nmod:of`, `nmod:poss`, `amod`, `compound`, `det`, `nummod`, `appos`, `case`, `neg`, `advmod`, `mark`, `punct`, `expl`, `dep`.
   - **Verbal, coordination & clausal (10):** `conj`, `cc`, `cop`, `aux`, `acl`, `relcl`, `advcl`, `ccomp`, `xcomp`, `parataxis`.
   - **Key v2 separations (over v1):**
     - `aux` (`aux`, `aux:pass`: `"is coupled"`, `"may comprise"`) is **distinct** from `cop` (`"is rigid"`, `"is a metal"`).
     - `nmod` (non-`of` nominal modifier: `"a bore in the housing"`) is **distinct** from `obl` (verbal/adjectival oblique: `"coupled to the housing"`, `"consisting of steel"`).
     - `expl` (`"there is"`, `"it is"`) is distinct from `nsubj`.

---

## 2. Patent Claim Structural Conventions (Settled for Silver & Gold)

| Construction | Head & Arc Convention | Rationale |
|---|---|---|
| **Container + `of` (`a plurality of members`, `a set of blades`, `a group of layers`)** | Keep standard UD head: container noun (`plurality`/`set`/`group`) is head; `members` attaches via `nmod:of` (`of` = `case` on `members`). | Matches UD/Stanza cleanly without brittle tree inversions; `PTGrammar` deterministically handles container-noun `nmod:of` introduction. |
| **Quantifiers (`one or more X`, `at least one X`, `two or more X`)** | `X` is the nominal head. `one` attaches via `nummod`; `more` attaches via `conj` (`or` = `cc`); `at least` attaches to `one`/`X` (`at` = `case`, `least` = `nmod`/`advmod`). | Preserves `X` as the NP head for antecedent resolution. |
| **Means-plus-function (`means for <VBG> ...`, `said cover means`)** | `means` is `NN` (nominal head). `<VBG>` attaches to `means` via `acl` (`for` = `mark` or `case` on `<VBG>`). | Keeps 112(f) `means` head uniform across singular/plural. |
| **Method step wrappers (`the step of <VBG> ...`)** | `step` is `NN` (head); `<VBG>` attaches to `step` via `acl` (`of` = `mark` on `<VBG>`). | Preserves clause subordination under `step`. |
| **Purpose predicates (`configured/adapted/operable to <VB>`)** | Reduced relative (`a processor configured to receive`): `configured` attaches to `processor` via `acl`, `receive` attaches to `configured` via `xcomp`, `to` attaches to `receive` via `mark`. Copular/passive (`wherein the processor is configured to receive`): preserve clausal label (`advcl`/`relcl`/`root`) on `configured`, `is` = `aux` on `configured`, `receive` = `xcomp`. | Preserves main-clause vs reduced-relative distinction. |
| **Markush groups (`selected from the group consisting of A, B, and C`)** | `consisting` = `acl` on `group`; `A` = `obl` on `consisting` (`of` = `case`); `B` and `C` = `conj` on `A` (`and`/`or` = `cc` on `C`). Nested coordinations use hierarchical `conj` trees. | Supports arbitrary nesting without flat `COORD-NP`. |
| **Reference numerals (`a housing (10)`)** | `10` (`CD`) attaches to `housing` via `appos`; `(` and `)` attach to `10` via `punct`. | Isolates reference signs cleanly from NP head/modifiers. |
| **Claim references (`the apparatus of claim 1`, `claims 1-3`)** | `claim(s)` (`NN`/`NNS`) attaches to `apparatus` via `nmod:of` (`of` = `case`); `1` / `1-3` (`CD`) attaches to `claim(s)` via `nummod`. | Uniform representation for dependency verification. |
| **Claim transitions (`comprising`, `consisting`, `including`, `having`)** | Transition is `VBG` attaching as `acl` to the preamble subject head (e.g., `apparatus` / `method`); listed elements attach as `obj` (first element) and `conj` (subsequent semicolon-delimited elements). | Matches patent claim preamble-to-body structure. |
| **Negation (`not`, `never`, `n't`, `no`, `without`)** | `neg` attaching to the negated predicate or nominal head. | Preserves negation scope for claim & spec checks. |
| **Audited compounds (`locking tab`, `printed circuit`)** | Modifier attaches to following noun head as `compound` (`NN`) or `amod` (`JJ` for `-ed` participles). Never creates a cycle or drops `root`. | Matches `claim-compounds.json` and `PTTagger` R13. |

---

## 3. Evaluation & Adjudication Rules

- **Tokenization:** Exact `PTGrammar.ClaimTokenizer` UTF-8 spans (verified 100% identical to `tools/c2-parser/schema.py` across `silver_dev` + `gold`).
- **Evaluation metrics (reported overall and per length stratum: short ≤110, medium 111–250, long >250):**
  - `pos`: Exact Penn POS accuracy (compared directly against `PTTagger` on the same `gold_test`).
  - `bio_np_f1`: CoNLL/seqeval exact-span NP F1.
  - `uas` / `las`: CoNLL punctuation-excluded UAS/LAS, **counting any cross-window severed gold head as an error** (plus `uas_with_punct` / `las_with_punct` for reference).
- **Partial gold adjudication:** Fully adjudicate `gold_test` (150 stratified claims, ~28k tokens). On `gold_train` (750 claims) and `gold_dev` (100 claims), adjudicate tokens where teachers disagree or where `PTGrammar`-critical arcs occur (unadjudicated tokens may carry `-100` mask in training loss, or retain agreed teacher labels with provenance).
