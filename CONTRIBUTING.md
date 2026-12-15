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

### Swift on macOS and Linux
```bash
swift test
```

## Pull Request Checklist

- Keep Python and Swift runtimes behaviourally aligned. Determinism and exact parity are core invariants.
- Do not commit large binary model weights directly into Git history. Binary artifacts belong on Hugging Face Hub or GitHub Releases, as configured in `.gitignore`.
- Update tests and documentation, including `README.md` and `docs/`, for any public API or schema change.
- Confirm that all contributions comply with the repository's licensing in `LICENSE` and any `LICENSE-DATA` or `LICENSE-WEIGHTS` files.
