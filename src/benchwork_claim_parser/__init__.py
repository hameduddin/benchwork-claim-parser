"""Benchwork multi-task patent claim shallow & dependency parser."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import pathlib
import sys
from typing import List, Sequence

import numpy as np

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
    """PyTorch inference wrapper for `benchwork-claim-parser`."""

    def __init__(self, weights_dir: str | pathlib.Path, *, device: str = "cpu") -> None:
        import torch
        from transformers import AutoTokenizer
        import schema as c2_schema
        import train_c2

        self._torch = torch
        self._schema = c2_schema
        wdir = pathlib.Path(weights_dir)
        self.config = json.loads((wdir / "config.json").read_text(encoding="utf-8"))
        self.penn_tags: List[str] = list(self.config["penn_tags"])
        self.bio_tags: List[str] = list(self.config["bio_tags"])
        self.dep_rels: List[str] = list(self.config["dep_rels"])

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

    @classmethod
    def load(cls, weights_dir: str | pathlib.Path | None = None, *, device: str = "cpu") -> "ClaimParser":
        if weights_dir is None:
            env = os.environ.get("BENCHWORK_CLAIM_PARSER_WEIGHTS")
            target = pathlib.Path(env) if env else _REPO_ROOT / "weights" / "pytorch"
        else:
            target = pathlib.Path(weights_dir)
        return cls(target, device=device)

    def parse(self, words: Sequence[str], *, decode: str = "cle") -> List[ParsedToken]:
        """Parse pre-tokenized claim words into POS, BIO chunks, and UD dependencies."""
        if not words:
            return []
        torch = self._torch
        c2_schema = self._schema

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

        n_tok = len(word_first) - 1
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

        from benchwork_claim_parser.cle import decode_one_root

        if decode == "argmax":
            heads = [int(np.argmax(arc_np[i + 1])) for i in range(n_tok)]
        else:
            tree = decode_one_root(arc_np.tolist())
            heads = [int(tree[i + 1]) for i in range(n_tok)]

        out: List[ParsedToken] = []
        for i in range(n_tok):
            h = heads[i]
            r_id = int(np.argmax(rel_np[i + 1, h]))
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


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Parse patent claim tokens (POS, BIO chunks, UD dependencies).")
    ap.add_argument("--weights", help="Path to weights/pytorch directory")
    ap.add_argument("--decode", choices=["cle", "argmax"], default="cle")
    ap.add_argument("tokens", nargs="+")
    args = ap.parse_args(argv)
    parser = ClaimParser.load(args.weights)
    parsed = parser.parse(args.tokens, decode=args.decode)
    print(json.dumps([dataclasses.asdict(t) for t in parsed], indent=2))
    return 0
