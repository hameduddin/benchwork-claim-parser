---
license: cc-by-sa-4.0
language:
  - en
pipeline_tag: token-classification
base_model: nreimers/MiniLMv2-L6-H384-distilled-from-RoBERTa-Large
tags:
  - patent
  - patent-claims
  - dependency-parsing
  - shallow-parsing
  - pos-tagging
  - biaffine
  - coreml
  - onnx
  - swift
---

# benchwork-claim-parser

A fast, local **multi-task patent claim shallow & dependency parser** fine-tuned from `nreimers/MiniLMv2-L6-H384-distilled-from-RoBERTa-Large`.

Given a tokenized patent claim, `benchwork-claim-parser` jointly predicts:
- **50 Penn Treebank POS tags** (`pos_logits`)
- **9 BIO phrase chunk tags** (`O`, `B/I-NP`, `B/I-VP`, `B/I-PP`, `B/I-CLAUSE`)
- **31 Universal Dependencies relations + Biaffine dependency arcs** decoded with **Chu-Liu-Edmonds single-root MST** (supporting `(preamble + element)` windowing for arbitrarily long patent claims)

## Gold Dev Benchmark Results (`c2-minilm-l6-cased-gold`, Epoch 6 Best, 18,611 tokens)

| Metric | Score |
|---|---:|
| **BIO NP F1** | **99.16%** |
| **BIO Token Accuracy** | **99.60%** |
| **POS Accuracy** | **98.65%** |
| **Verb / Non-Verb Accuracy** | **99.49%** |
| **UAS (Unlabeled Attachment)** | **95.34%** |
| **LAS (Labeled Attachment)** | **93.92%** |
| **Core ML Latency (buckets 128 / 256 / 512, CPU)** | **16 ms / 36 ms / 83 ms p50** |
| **PyTorch ↔ Core ML / ONNX Argmax Flips** | **0 ppm (exact match)** |

## Licensing

- **Code, training scripts, and Swift/Python runtimes:** Apache License 2.0 (`LICENSE`).
- **Trained model weights:** Creative Commons Attribution-ShareAlike 4.0 (`LICENSE-WEIGHTS`) to honor Universal Dependencies (UD-EWT / UD-GUM) Share-Alike provenance from the Stanza silver teacher. Commercial use is permitted under CC BY-SA 4.0 with attribution.

## Weights Layout

Binary weights are staged locally under `weights/` (gitignored; publish via Hugging Face Hub or Git LFS):
- `weights/pytorch/` — `best.pt`, `config.json`, `tokenizer/`, `gold_dev_history.json`
- `weights/coreml/` — `c2_parser.mlmodelc`, `labels.json`, `manifest.json`, `vocab.txt`, `merges.txt`
- `weights/onnx/` — `c2_parser.onnx` (116 MB single self-contained file, 0 flips vs PyTorch), `config.json`, `tokenizer/`

## Python Quickstart

```bash
pip install -e ".[torch]"
```

```python
from benchwork_claim_parser import ClaimParser

parser = ClaimParser.load("weights/onnx", backend="onnx")  # or weights/pytorch
# Or download automatically from Hugging Face Hub:
# parser = ClaimParser.from_pretrained("hameduddin/benchwork-claim-parser", backend="onnx")
tokens = parser.parse(["A", "method", "comprising", ":", "receiving", "a", "signal", "."])
for t in tokens:
    print(f"{t.word:12s} {t.pos:5s} {t.bio:8s} head={t.head:2d} rel={t.rel}")
```

## Swift Quickstart (SwiftPM / Core ML)

```swift
import BenchworkClaimParser
import Foundation

let parser = try ClaimParser(directory: URL(fileURLWithPath: "weights/coreml"))
let tokens = try parser.parse(["A", "method", "comprising", ":", "receiving", "a", "signal", "."])
for t in tokens {
    print("\(t.word)  \(t.pos)  \(t.bio)  head=\(t.head)  rel=\(t.rel)")
}
```

## Documentation & Training

- [docs/MODEL-CARD.md](docs/MODEL-CARD.md) — full architecture, short/medium/long benchmark breakdown, latency/parity tables, and limitations
- [docs/dependency-guideline.md](docs/dependency-guideline.md) — patent-claim dependency annotation guidelines
- [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md) — encoder, teacher, and corpus attribution
- [CONTRIBUTING.md](CONTRIBUTING.md) — development setup & PR checklist
- `training/` — full training, active-learning adjudication, Core ML `EnumeratedShapes` (`128/256/512`) export, and parity tools (`training/train_c2.py`, `training/export_coreml.py`), plus `scripts/export_onnx.py` for ONNX export.

> **Disclaimer:** Syntactic parses are linguistic analysis aids only and do not constitute legal claim construction or infringement/validity opinions.
