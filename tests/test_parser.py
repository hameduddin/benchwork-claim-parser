import json
import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
COREML_DIR = ROOT / "weights" / "coreml"
PYTORCH_DIR = ROOT / "weights" / "pytorch"
ONNX_DIR = ROOT / "weights" / "onnx"


class TestClaimParser(unittest.TestCase):
    @unittest.skipUnless((COREML_DIR / "manifest.json").exists(), "Core ML manifest not staged")
    def test_staged_coreml_metadata(self):
        manifest = json.loads((COREML_DIR / "manifest.json").read_text(encoding="utf-8"))
        labels = json.loads((COREML_DIR / "labels.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["buckets"], [128, 256, 512])
        self.assertEqual(len(labels["penn_tags"]), 50)
        self.assertEqual(len(labels["bio_tags"]), 9)
        self.assertEqual(len(labels["dep_rels"]), 30)

    @unittest.skipUnless((PYTORCH_DIR / "best.pt").exists(), "PyTorch checkpoint not staged")
    def test_pytorch_parse_if_installed(self):
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
        except ImportError:
            self.skipTest("torch/transformers not installed in test environment")

        from benchwork_claim_parser import ClaimParser

        parser = ClaimParser.load(PYTORCH_DIR, backend="pytorch", device="cpu")
        words = ["A", "method", "comprising", ":", "receiving", "a", "signal", "."]
        tokens = parser.parse(words)
        self.assertEqual(len(tokens), len(words))
        self.assertEqual(sum(1 for t in tokens if t.head == 0), 1)
        self.assertEqual(tokens[1].pos, "NN")

    @unittest.skipUnless((ONNX_DIR / "c2_parser.onnx").exists(), "ONNX weights not staged")
    def test_onnx_parse_if_installed(self):
        try:
            import onnxruntime  # noqa: F401
            import tokenizers  # noqa: F401
        except ImportError:
            self.skipTest("onnxruntime/tokenizers not installed in test environment")

        from benchwork_claim_parser import ClaimParser

        parser = ClaimParser.load(ONNX_DIR, backend="onnx")
        words = ["A", "method", "comprising", ":", "receiving", "a", "signal", "."]
        tokens = parser.parse(words)
        self.assertEqual(len(tokens), len(words))
        self.assertEqual(sum(1 for t in tokens if t.head == 0), 1)
        self.assertEqual(tokens[1].pos, "NN")


if __name__ == "__main__":
    unittest.main()
