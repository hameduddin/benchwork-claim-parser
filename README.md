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

## Gold Dev Benchmark Results (`c2-minilm-l6-cased-gold`, 18,611 tokens)

| Metric | Score |
|---|---:|
| **BIO NP F1** | **99.14%** |
| **BIO Token Accuracy** | **99.59%** |
| **POS Accuracy** | **98.45%** |
| **Verb / Non-Verb Accuracy** | **99.39%** |
| **UAS (Unlabeled Attachment)** | **95.28%** |
| **LAS (Labeled Attachment)** | **93.81%** |
| **Core ML Latency (bucket 128, CPU)** | **16 ms p50 / 20 ms p95** |
| **PyTorch ↔ Core ML Argmax Flips** | **0 / 1,146 positions (0 ppm)** |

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
# parser = ClaimParser.from_pretrained("benchwork/benchwork-claim-parser", backend="onnx")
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

## Training & Export

Full training, active-learning adjudication, Core ML `EnumeratedShapes` (`128/256/512`) export, and parity tools live under `training/` (see `training/train_c2.py` and `training/export_coreml.py`), plus `scripts/export_onnx.py` for ONNX export.
