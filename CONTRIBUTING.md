# Contributing to `benchwork-claim-parser`

Thank you for contributing!

## Development Setup

### Python
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
python3 -m unittest discover -s tests -v
```

### Swift (macOS / Linux where supported)
```bash
swift test
```

## Pull Request Checklist

- Keep Python and Swift runtimes behaviorally aligned (determinism and exact parity are core invariants).
- Do not commit large binary model weights directly into Git history — binary artifacts belong on Hugging Face Hub or GitHub Releases (see `.gitignore`).
- Update tests and documentation (`README.md`, `docs/`) for any public API or schema change.
- Confirm that all contributions comply with the repository's licensing (`LICENSE` and any `LICENSE-DATA` / `LICENSE-WEIGHTS` files).
