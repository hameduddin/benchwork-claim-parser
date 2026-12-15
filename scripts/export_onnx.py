#!/usr/bin/env python3
"""Export benchwork-claim-parser PyTorch checkpoint (`best.pt`) to ONNX."""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import sys

import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "training"))
import export_coreml  # noqa: E402
import train_c2  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="weights/pytorch", help="Directory containing best.pt & config.json")
    ap.add_argument("--out", default="weights/onnx/c2_parser.onnx", help="Output ONNX file")
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--opset", type=int, default=18)
    args = ap.parse_args()

    wdir = pathlib.Path(args.weights)
    cfg = json.loads((wdir / "config.json").read_text(encoding="utf-8"))
    PatentShallowParser, _ = train_c2.build_model_class()
    model = PatentShallowParser(
        encoder_config=cfg["encoder_config"],
        n_pos=len(cfg["penn_tags"]),
        n_bio=len(cfg["bio_tags"]),
        n_rel=len(cfg["dep_rels"]),
        d_arc=int(cfg["d_arc"]),
        d_rel=int(cfg["d_rel"]),
        dropout=0.0,
    )
    ckpt = torch.load(wdir / "best.pt", map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict):
        state = ckpt.get("state_dict") or ckpt.get("model_state_dict") or ckpt
    else:
        state = ckpt
    model.load_state_dict(state, strict=True)
    model.eval()

    wrapper = export_coreml.make_trace_wrapper(model).eval()
    packed = torch.zeros((4, args.seq_len), dtype=torch.int32)
    packed[0, 0] = 0
    packed[0, 1:10] = 100
    packed[0, 10] = 2
    packed[1, :11] = 1
    packed[2, :10] = torch.arange(10, dtype=torch.int32)
    packed[3, :10] = 1

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ext_data = out_path.with_suffix(out_path.suffix + ".data")
    if ext_data.exists():
        ext_data.unlink()

    torch.onnx.export(
        wrapper,
        (packed,),
        str(out_path),
        input_names=["packed_inputs"],
        output_names=["pos_logits", "bio_logits", "arc_logits", "rel_dep_proj", "rel_head_vec"],
        dynamic_axes={"packed_inputs": {1: "seq_len"}},
        opset_version=args.opset,
        external_data=False,
    )
    (out_path.parent / "config.json").write_bytes((wdir / "config.json").read_bytes())
    tok_src = wdir / "tokenizer"
    tok_dst = out_path.parent / "tokenizer"
    if tok_src.exists():
        if tok_dst.exists():
            shutil.rmtree(tok_dst)
        shutil.copytree(tok_src, tok_dst)
    print(f"Exported self-contained ONNX parser -> {out_path}")


if __name__ == "__main__":
    main()
