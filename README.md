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

A fast, local **multi-task patent claim shallow and dependency parser** fine-tuned from `nreimers/MiniLMv2-L6-H384-distilled-from-RoBERTa-Large`.

Given a tokenized patent claim, `benchwork-claim-parser` jointly predicts:
- **50 Penn Treebank POS tags** via `pos_logits`
- **9 BIO phrase chunk tags:** `O`, `B/I-NP`, `B/I-VP`, `B/I-PP`, and `B/I-CLAUSE`
- **31 Universal Dependencies relations and Biaffine dependency arcs** decoded with **Chu-Liu-Edmonds single-root MST**, supporting preamble-plus-element windowing for arbitrarily long patent claims

## Gold Dev Benchmark Results

Evaluated on `c2-minilm-l6-cased-gold`, Epoch 6 Best, across 18,611 tokens.

| Metric | Score |
|---|---:|
| **BIO NP F1** | **99.16%** |
| **BIO Token Accuracy** | **99.60%** |
| **POS Accuracy** | **98.65%** |
| **Verb / Non-Verb Accuracy** | **99.49%** |
| **UAS, Unlabelled Attachment** | **95.34%** |
| **LAS, Labelled Attachment** | **93.92%** |
| **Core ML CPU Latency, buckets 128 / 256 / 512** | **16 ms / 36 ms / 83 ms p50** |
| **PyTorch ↔ Core ML / ONNX Argmax Flips** | **0 ppm, exact match** |

## Licensing

- **Code, training scripts, and Swift/Python runtimes:** Apache License 2.0 in `LICENSE`.
- **Trained model weights:** Creative Commons Attribution-ShareAlike 4.0 in `LICENSE-WEIGHTS`, to honour Universal Dependencies `UD-EWT` and `UD-GUM` Share-Alike provenance from the Stanza silver teacher. Commercial use is permitted under CC BY-SA 4.0 with attribution.

## Weights Layout

Binary weights are staged locally under `weights/`. They are gitignored and should be published via Hugging Face Hub or Git LFS:
- `weights/pytorch/`: `best.pt`, `config.json`, `tokenizer/`, and `gold_dev_history.json`
- `weights/coreml/`: `c2_parser.mlmodelc`, `labels.json`, `manifest.json`, `vocab.txt`, and `merges.txt`
- `weights/onnx/`: `c2_parser.onnx`, a 116 MB single self-contained file with 0 flips versus PyTorch, plus `config.json` and `tokenizer/`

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

## Swift and Core ML Quickstart

```swift
import BenchworkClaimParser
import Foundation

let parser = try ClaimParser(directory: URL(fileURLWithPath: "weights/coreml"))
let tokens = try parser.parse(["A", "method", "comprising", ":", "receiving", "a", "signal", "."])
for t in tokens {
    print("\(t.word)  \(t.pos)  \(t.bio)  head=\(t.head)  rel=\(t.rel)")
}
```

## Documentation and Training

- [docs/MODEL-CARD.md](docs/MODEL-CARD.md): full architecture, short, medium, and long benchmark breakdown, latency and parity tables, and limitations
- [docs/dependency-guideline.md](docs/dependency-guideline.md): patent-claim dependency annotation guidelines
- [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md): encoder, teacher, and corpus attribution
- [CONTRIBUTING.md](CONTRIBUTING.md): development setup and PR checklist
- `training/`: full training, active-learning adjudication, Core ML `EnumeratedShapes` export for buckets `128`, `256`, and `512`, and parity tools in `training/train_c2.py` and `training/export_coreml.py`, plus `scripts/export_onnx.py` for ONNX export.

> **Disclaimer:** Syntactic parses are linguistic analysis aids only and do not constitute legal claim construction or infringement or validity opinions.
