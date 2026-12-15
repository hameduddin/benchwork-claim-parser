# Model Card: `benchwork-claim-parser`

## Model Summary

`benchwork-claim-parser` is a local, multi-task neural shallow and dependency parser fine-tuned from `nreimers/MiniLMv2-L6-H384-distilled-from-RoBERTa-Large` specifically for the syntax of English patent claims.

Given pre-tokenized claim words, a single forward pass jointly produces:
1. **50 Penn Treebank POS tags** via `pos_logits`
2. **9 BIO phrase chunk tags:** `O`, `B/I-NP`, `B/I-VP`, `B/I-PP`, and `B/I-CLAUSE`
3. **Biaffine dependency arc scores** via `arc_logits` with `d_arc = 128`, decoded using deterministic single-root **Chu-Liu-Edmonds MST**
4. **30 Universal Dependencies relation labels** via factored Biaffine projections `rel_dep_proj` and `rel_head_vec` with `d_rel = 64`, reducing Core ML and ONNX output memory by 7.6× with zero mathematical approximation.

- **Artifacts:**
  - PyTorch in `weights/pytorch/`: `best.pt` at 116 MB from the epoch 6 best checkpoint, `config.json`, and `tokenizer/`
  - ONNX in `weights/onnx/`: `c2_parser.onnx`, a 116 MB single self-contained opset-18 file with 0 argmax flips versus PyTorch
  - Core ML in `weights/coreml/`: `c2_parser.mlmodelc`, a 59 MB FP16 compiled `EnumeratedShapes` package covering buckets `128`, `256`, and `512`
- **Licensing:**
  - **Code, runtimes, training, and export scripts:** Apache License 2.0 in `LICENSE`
  - **Trained weights:** Creative Commons Attribution-ShareAlike 4.0 in `LICENSE-WEIGHTS`, honouring Universal Dependencies `UD-EWT` and `UD-GUM` Share-Alike provenance from the silver dependency teacher. Commercial use is permitted under CC BY-SA 4.0 with attribution.

---

## Training Pipeline and Provenance

- **Claim Text:** Public-domain USPTO granted utility patent claims from 1976–2026, partitioned into strict **family-disjoint** train, dev, and test splits.
- **Silver Stage:** Claims pre-tagged with `benchwork-claim-tagger` at 96.1% patent POS accuracy and dependency-parsed using Stanford Stanza `default_accurate` with `depparse_pretagged=True`, followed by deterministic patent-claim structural repairs in `training/silver_parse_gpu.py`.
- **Gold Stage:** Active-learning disagreement selection and manual adjudicated gold fine-tuning under [docs/dependency-guideline.md](dependency-guideline.md) for `c2-minilm-l6-cased-gold` over 6 epochs.
- **Long-Claim Windowing:** Claims exceeding 512 subwords are split into overlapping preamble-plus-element windows and stitched deterministically into a single-root dependency tree in `Sources/BenchworkClaimParser/C2Windowing.swift`.

---

## Evaluation Results

Evaluated on the adjudicated gold development set for `c2-minilm-l6-cased-gold`, Epoch 6 Best, across **18,611 tokens** spanning short, medium, and long claims:

| Slice | Tokens | BIO NP F1 | BIO Tok Acc | POS Acc | Verb / Non-Verb | UAS | LAS |
|---|---:|---:|---:|---:|---:|---:|---:|
| **All claims** | **18,611** | **99.16%** | **99.60%** | **98.65%** | **99.49%** | **95.34%** | **93.92%** |
| Short claims | 1,469 | 100.00% | 99.93% | 99.25% | 99.80% | 97.18% | 96.57% |
| Medium claims | 5,677 | 99.20% | 99.70% | 99.17% | 99.68% | 95.99% | 95.05% |
| Long claims | 11,465 | 99.04% | 99.50% | 98.32% | 99.36% | 94.78% | 93.01% |

---

## Latency and Cross-Runtime Parity

Measured on Apple Silicon from `MANIFEST.json` for `c2-model-gold`:

| Bucket `seq_len` | Core ML `cpuOnly` p50 | Core ML `cpuOnly` p95 | Core ML `cpuAndNE` p50 | PyTorch ↔ Core ML Flips |
|---:|---:|---:|---:|---:|
| **128** | **16 ms** | **20 ms** | 16 ms | **0 / 1,146, 0 ppm** |
| **256** | **36 ms** | **43 ms** | 36 ms | **0 ppm** |
| **512** | **83 ms** | **93 ms** | 82 ms | **0 ppm** |

- **PyTorch ↔ ONNX Runtime on CPU, FP32:** Verified **0 flips** across all 4 heads, namely POS, BIO, CLE head, and relation, on multi-clause patent claims.
- **Core ML determinism:** The Swift runtime uses `MLComputeUnits.cpuOnly` and portable IEEE-754 half and float stride readers for identical outputs across Apple Silicon and x86_64 Macs.

---

## Intended Use, Limitations, and Caveats

- **Intended use:** Extracting noun phrases, verb and clause boundaries, and syntactic head-dependent structure from English patent claims, for example for antecedent-basis analysis, claim element trees, claim charting, or structured RAG.
- **Domain scope:** Trained specifically on English patent claim syntax, including semicolon element lists, `"comprising:"`, `"said"`, `"wherein"`, and `"configured to"`. Performance on conversational English or specification prose is not benchmarked and will be lower than general-domain UD parsers.
- **Tokenizer contract:** Expects pre-tokenized claim words with punctuation separated as standalone tokens. Passing untokenized raw strings without splitting punctuation will degrade attachment accuracy.
- **Not legal advice:** Syntactic parses are linguistic analysis aids only and do not constitute legal claim construction or infringement or validity opinions.
