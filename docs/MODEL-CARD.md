# Model Card — `benchwork-claim-parser`

## Model Summary

`benchwork-claim-parser` is a local, multi-task neural shallow & dependency parser fine-tuned from `nreimers/MiniLMv2-L6-H384-distilled-from-RoBERTa-Large` specifically for the syntax of English patent claims.

Given pre-tokenized claim words, a single forward pass jointly produces:
1. **50 Penn Treebank POS tags** (`pos_logits`)
2. **9 BIO phrase chunk tags** (`O`, `B/I-NP`, `B/I-VP`, `B/I-PP`, `B/I-CLAUSE`)
3. **Biaffine dependency arc scores** (`arc_logits`, `d_arc = 128`) decoded via deterministic single-root **Chu-Liu-Edmonds MST**
4. **30 Universal Dependencies relation labels** via factored Biaffine projections (`rel_dep_proj`, `rel_head_vec`, `d_rel = 64`), reducing Core ML/ONNX output memory by 7.6× with zero mathematical approximation.

- **Artifacts:**
  - PyTorch (`weights/pytorch/`): `best.pt` (116 MB, epoch 6 best checkpoint) + `config.json` + `tokenizer/`
  - ONNX (`weights/onnx/`): `c2_parser.onnx` (116 MB single self-contained opset-18 file; 0 argmax flips vs. PyTorch)
  - Core ML (`weights/coreml/`): `c2_parser.mlmodelc` (59 MB FP16 compiled `EnumeratedShapes` package covering buckets `128 / 256 / 512`)
- **Licensing:**
  - **Code, runtimes, training & export scripts:** Apache License 2.0 (`LICENSE`)
  - **Trained weights:** Creative Commons Attribution-ShareAlike 4.0 (`LICENSE-WEIGHTS`), honoring Universal Dependencies (`UD-EWT` / `UD-GUM`) Share-Alike provenance from the silver dependency teacher. Commercial use is permitted under CC BY-SA 4.0 with attribution.

---

## Training Pipeline & Provenance

- **Claim Text:** Public-domain USPTO granted utility patent claims (1976–2026), partitioned into strict **family-disjoint** train/dev/test splits.
- **Silver Stage:** Claims pre-tagged with `benchwork-claim-tagger` (96.1% patent POS accuracy) and dependency-parsed using Stanford Stanza (`default_accurate`, `depparse_pretagged=True`) followed by deterministic patent-claim structural repairs (`training/silver_parse_gpu.py`).
- **Gold Stage:** Active-learning disagreement selection and manual/adjudicated gold fine-tuning under [docs/dependency-guideline.md](dependency-guideline.md) (`c2-minilm-l6-cased-gold`, 6 epochs).
- **Long-Claim Windowing:** Claims exceeding 512 subwords are split into overlapping `(preamble + element)` windows and stitched deterministically into a single-root dependency tree (`Sources/BenchworkClaimParser/C2Windowing.swift`).

---

## Evaluation Results (`c2-minilm-l6-cased-gold`, Epoch 6 Best)

Evaluated on the adjudicated gold development set (**18,611 tokens** across short, medium, and long claims):

| Slice | Tokens | BIO NP F1 | BIO Tok Acc | POS Acc | Verb / Non-Verb | UAS | LAS |
|---|---:|---:|---:|---:|---:|---:|---:|
| **All claims** | **18,611** | **99.16%** | **99.60%** | **98.65%** | **99.49%** | **95.34%** | **93.92%** |
| Short claims | 1,469 | 100.00% | 99.93% | 99.25% | 99.80% | 97.18% | 96.57% |
| Medium claims | 5,677 | 99.20% | 99.70% | 99.17% | 99.68% | 95.99% | 95.05% |
| Long claims | 11,465 | 99.04% | 99.50% | 98.32% | 99.36% | 94.78% | 93.01% |

---

## Latency & Cross-Runtime Parity

Measured on Apple Silicon (`MANIFEST.json`, `c2-model-gold`):

| Bucket (`seq_len`) | Core ML `cpuOnly` p50 | Core ML `cpuOnly` p95 | Core ML `cpuAndNE` p50 | PyTorch ↔ Core ML Flips |
|---:|---:|---:|---:|---:|
| **128** | **16 ms** | **20 ms** | 16 ms | **0 / 1,146 (0 ppm)** |
| **256** | **36 ms** | **43 ms** | 36 ms | **0 ppm** |
| **512** | **83 ms** | **93 ms** | 82 ms | **0 ppm** |

- **PyTorch ↔ ONNX Runtime (CPU, FP32):** Verified **0 flips** across all 4 heads (POS, BIO, CLE head, relation) on multi-clause patent claims.
- **Core ML determinism:** Swift runtime uses `MLComputeUnits.cpuOnly` and portable IEEE-754 half/float stride readers for identical outputs across Apple Silicon and x86_64 Macs.

---

## Intended Use, Limitations & Caveats

- **Intended use:** Extracting noun phrases, verb/clause boundaries, and syntactic head-dependent structure from English patent claims (e.g., for antecedent-basis analysis, claim element trees, claim charting, or structured RAG).
- **Domain scope:** Trained specifically on English patent claim syntax (semi-colon element lists, `"comprising:"`, `"said"`, `"wherein"`, `"configured to"`). Performance on conversational English or specification prose is not benchmarked and will be lower than general-domain UD parsers.
- **Tokenizer contract:** Expects pre-tokenized claim words (punctuation separated as standalone tokens). Passing un-tokenized raw strings without splitting punctuation will degrade attachment accuracy.
- **Not legal advice:** Syntactic parses are linguistic analysis aids only and do not constitute legal claim construction or infringement/validity opinions.
