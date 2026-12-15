"""Benchwork multi-task patent claim shallow & dependency parser.

Supports both PyTorch (`weights/pytorch/`) and lightweight ONNX Runtime (`weights/onnx/`)
backends, plus automatic Hugging Face Hub downloads via `ClaimParser.from_pretrained()`.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import pathlib
import sys
from typing import List, Literal, Sequence

import numpy as np

from benchwork_claim_parser.cle import decode_one_root

__all__ = ["ParsedToken", "ClaimParser", "main"]

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(_REPO_ROOT / "training") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "training"))


@dataclasses.dataclass(frozen=True)
class ParsedToken:
    index: int
    word: str
    pos: str
    bio: str
    head: int
    rel: str


class ClaimParser:
    """Inference wrapper for `benchwork-claim-parser` (PyTorch or ONNX Runtime)."""

    def __init__(
        self,
        weights_dir: str | pathlib.Path,
        *,
        backend: Literal["auto", "pytorch", "onnx"] = "auto",
        device: str = "cpu",
    ) -> None:
        wdir = pathlib.Path(weights_dir)
        has_onnx = (wdir / "c2_parser.onnx").exists()
        has_pt = (wdir / "best.pt").exists()

        if backend == "auto":
            chosen = "onnx" if has_onnx and not has_pt else ("pytorch" if has_pt else "onnx")
        else:
            chosen = backend
        self.backend = chosen
        self.config = json.loads((wdir / "config.json").read_text(encoding="utf-8"))
        self.penn_tags: List[str] = list(self.config["penn_tags"])
        self.bio_tags: List[str] = list(self.config["bio_tags"])
        self.dep_rels: List[str] = list(self.config["dep_rels"])

        if chosen == "onnx":
            import onnxruntime as ort
            from tokenizers import Tokenizer

            self._ort_session = ort.InferenceSession(
                str(wdir / "c2_parser.onnx"), providers=["CPUExecutionProvider"]
            )
            self._tok = Tokenizer.from_file(str(wdir / "tokenizer" / "tokenizer.json"))
            self._cls_id = int(self._tok.token_to_id("<s>") or 0)
            self._pad_id = int(self._tok.token_to_id("<pad>") or 1)
            self._sep_id = int(self._tok.token_to_id("</s>") or 2)
            self._unk_id = int(self._tok.token_to_id("<unk>") or 3)
            self.device = "cpu"
        elif chosen == "pytorch":
            import torch
            from transformers import AutoTokenizer
            import train_c2

            self._torch = torch
            PatentShallowParser, _ = train_c2.build_model_class()
            self.model = PatentShallowParser(
                encoder_config=self.config["encoder_config"],
                n_pos=len(self.penn_tags),
                n_bio=len(self.bio_tags),
                n_rel=len(self.dep_rels),
                d_arc=int(self.config["d_arc"]),
                d_rel=int(self.config["d_rel"]),
                dropout=0.0,
            )
            ckpt = torch.load(wdir / "best.pt", map_location="cpu", weights_only=False)
            if isinstance(ckpt, dict):
                state = ckpt.get("state_dict") or ckpt.get("model_state_dict") or ckpt
            else:
                state = ckpt
            self.model.load_state_dict(state, strict=True)
            self.device = device
            self.model.to(self.device).eval()
            self.tokenizer = AutoTokenizer.from_pretrained(str(wdir / "tokenizer"), add_prefix_space=True)
        else:
            raise ValueError(f"Unsupported backend: {chosen!r}")

    @classmethod
    def load(
        cls,
        weights_dir: str | pathlib.Path | None = None,
        *,
        backend: Literal["auto", "pytorch", "onnx"] = "auto",
        device: str = "cpu",
    ) -> "ClaimParser":
        if weights_dir is None:
            env = os.environ.get("BENCHWORK_CLAIM_PARSER_WEIGHTS")
            if env:
                target = pathlib.Path(env)
            else:
                base = _REPO_ROOT / "weights"
                if backend == "onnx" or (backend == "auto" and (base / "onnx" / "c2_parser.onnx").exists() and not (base / "pytorch" / "best.pt").exists()):
                    target = base / "onnx"
                else:
                    target = base / "pytorch"
        else:
            target = pathlib.Path(weights_dir)
        return cls(target, backend=backend, device=device)

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str = "hameduddin/benchwork-claim-parser",
        *,
        backend: Literal["auto", "pytorch", "onnx"] = "onnx",
        device: str = "cpu",
        revision: str | None = None,
        cache_dir: str | pathlib.Path | None = None,
    ) -> "ClaimParser":
        """Download (and cache) weights from Hugging Face Hub and load the parser."""
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise ImportError(
                "huggingface-hub is required for from_pretrained(): "
                "pip install 'benchwork-claim-parser[hub]'"
            ) from exc

        subdir = "onnx" if backend in ("onnx", "auto") else "pytorch"
        local_root = pathlib.Path(
            snapshot_download(
                repo_id=repo_id,
                revision=revision,
                allow_patterns=[f"{subdir}/*"],
                cache_dir=str(cache_dir) if cache_dir is not None else None,
            )
        )
        target = local_root / subdir if (local_root / subdir).is_dir() else local_root
        return cls(target, backend=backend, device=device)

    def _encode_words(self, words: Sequence[str]) -> tuple[list[int], list[int]]:
        if self.backend == "onnx":
            input_ids = [self._cls_id]
            word_first = [0]
            for idx, word in enumerate(words):
                pieces = self._tok.encode(word if idx == 0 else " " + word, add_special_tokens=False).ids
                if not pieces:
                    pieces = [self._unk_id]
                if len(input_ids) + len(pieces) + 1 > 512:
                    break
                word_first.append(len(input_ids))
                input_ids.extend(pieces)
            input_ids.append(self._sep_id)
            return input_ids, word_first

        input_ids = [self.tokenizer.cls_token_id]
        word_first = [0]
        for idx, word in enumerate(words):
            pieces = self.tokenizer.encode(word if idx == 0 else " " + word, add_special_tokens=False)
            if not pieces:
                pieces = [self.tokenizer.unk_token_id]
            if len(input_ids) + len(pieces) + 1 > 512:
                break
            word_first.append(len(input_ids))
            input_ids.extend(pieces)
        input_ids.append(self.tokenizer.sep_token_id)
        return input_ids, word_first

    def parse(self, words: Sequence[str], *, decode: str = "cle") -> List[ParsedToken]:
        """Parse pre-tokenized claim words into POS, BIO chunks, and UD dependencies."""
        if not words:
            return []
        input_ids, word_first = self._encode_words(words)
        n_tok = len(word_first) - 1

        if self.backend == "onnx":
            seq_len = max(len(input_ids), len(word_first))
            packed = np.zeros((4, seq_len), dtype=np.int32)
            packed[0, :] = self._pad_id
            packed[0, : len(input_ids)] = input_ids
            packed[1, : len(input_ids)] = 1
            packed[2, : len(word_first)] = word_first
            packed[3, : len(word_first)] = 1
            pos_l, bio_l, arc_l, rel_dep, rel_head = self._ort_session.run(None, {"packed_inputs": packed})
            pos_ids = pos_l[0, 1 : n_tok + 1].argmax(axis=-1).tolist()
            bio_ids = bio_l[0, 1 : n_tok + 1].argmax(axis=-1).tolist()
            arc_np = arc_l[0, : n_tok + 1, : n_tok + 1]
            if decode == "argmax":
                heads = [int(np.argmax(arc_np[i + 1])) for i in range(n_tok)]
            else:
                tree = decode_one_root(arc_np.tolist())
                heads = [int(tree[i + 1]) for i in range(n_tok)]
            out: List[ParsedToken] = []
            for i in range(n_tok):
                h = heads[i]
                rel_scores = np.einsum("rd,d->r", rel_dep[0, i + 1], rel_head[0, h])
                r_id = int(np.argmax(rel_scores))
                out.append(
                    ParsedToken(
                        index=i + 1,
                        word=str(words[i]),
                        pos=self.penn_tags[pos_ids[i]],
                        bio=self.bio_tags[bio_ids[i]],
                        head=h,
                        rel=self.dep_rels[r_id],
                    )
                )
            return out

        torch = self._torch
        inp = torch.tensor([input_ids], dtype=torch.long, device=self.device)
        mask = torch.ones_like(inp)
        wf = torch.tensor([word_first], dtype=torch.long, device=self.device)
        wmask = torch.ones_like(wf)

        with torch.no_grad():
            pos_l, bio_l, arc_l, rel_l = self.model(inp, mask, wf, wmask)

        pos_ids = pos_l[0, 1 : n_tok + 1].argmax(dim=-1).cpu().tolist()
        bio_ids = bio_l[0, 1 : n_tok + 1].argmax(dim=-1).cpu().tolist()
        arc_np = arc_l[0, : n_tok + 1, : n_tok + 1].cpu().numpy()
        rel_np = rel_l[0, : n_tok + 1, : n_tok + 1, :].cpu().numpy()

        if decode == "argmax":
            heads = [int(np.argmax(arc_np[i + 1])) for i in range(n_tok)]
        else:
            tree = decode_one_root(arc_np.tolist())
            heads = [int(tree[i + 1]) for i in range(n_tok)]

        return [
            ParsedToken(
                index=i + 1,
                word=str(words[i]),
                pos=self.penn_tags[pos_ids[i]],
                bio=self.bio_tags[bio_ids[i]],
                head=heads[i],
                rel=self.dep_rels[int(np.argmax(rel_np[i + 1, heads[i]]))],
            )
            for i in range(n_tok)
        ]


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Parse patent claim tokens (POS, BIO chunks, UD dependencies).")
    ap.add_argument("--weights", help="Path to weights/pytorch or weights/onnx directory")
    ap.add_argument("--backend", choices=["auto", "pytorch", "onnx"], default="auto")
    ap.add_argument("--decode", choices=["cle", "argmax"], default="cle")
    ap.add_argument("tokens", nargs="+")
    args = ap.parse_args(argv)
    parser = ClaimParser.load(args.weights, backend=args.backend)
    parsed = parser.parse(args.tokens, decode=args.decode)
    print(json.dumps([dataclasses.asdict(t) for t in parsed], indent=2))
    return 0
