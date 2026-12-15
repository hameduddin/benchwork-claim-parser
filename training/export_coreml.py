#!/usr/bin/env python3
"""Export a trained Stage S2 C2 checkpoint to compiled Core ML (.mlmodelc) with EnumeratedShapes & parity checks.

Key properties (per Opus 5.5 + R-Code reviews):
  - Factored relation head (`rel_dep_proj [1, W, R, 65]` + `rel_head_vec [1, W, 65]`), cutting output bytes 7.6x
    vs `[1, W, W, R]` while staying mathematically identical (`dot(rel_dep_proj[i, r], rel_head_vec[h])`).
  - Single Core ML model with `ct.EnumeratedShapes` across `128 / 256 / 512` (~61 MB once instead of 3x61 MB = 184 MB),
    with `--separate-buckets` available as an optional fallback.
  - Traces with PARTIAL padding (60% valid, 40% pad) through `PlainExportWrapper` (plain-PyTorch BERT/RoBERTa ops
    with pre-trace parity assertion vs HuggingFace `model.forward_export`) + `minimum_deployment_target=macOS13`.
  - Canonicalizes and float-checks every `*.json` inside `.mlmodelc` (compatible with `tools/schema-lint`).
  - Supports real-claim PyTorch <-> Core ML parity grading via `--parity-data <gold_test.jsonl>`.
"""
import argparse
import hashlib
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import schema  # noqa: E402
import train_c2  # noqa: E402


def canonical_json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n"


def has_float(v):
    if isinstance(v, float):
        return True
    if isinstance(v, dict):
        return any(has_float(x) for x in v.values())
    if isinstance(v, list):
        return any(has_float(x) for x in v)
    return False


def canonicalize_mlmodelc_jsons(mlmodelc_dir):
    """Canonicalize and float-check every *.json inside a compiled .mlmodelc (matches tools/install-cpc-model)."""
    for p in sorted(pathlib.Path(mlmodelc_dir).rglob("*.json")):
        obj = json.loads(p.read_text(encoding="utf-8"))
        if has_float(obj):
            raise ValueError(f"{p} holds a float; tools/schema-lint would refuse it in bundled resources")
        p.write_text(canonical_json(obj), encoding="utf-8")


def sha256_dir(root):
    h = hashlib.sha256()
    for p in sorted(pathlib.Path(root).rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(root)).encode("utf-8"))
            h.update(p.read_bytes())
    return h.hexdigest()


def make_trace_wrapper(model):
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415

    class PlainExportWrapper(torch.nn.Module):
        """Plain-PyTorch encoder + factored parser heads for Core ML tracing (works on transformers 4 & 5 and
        single-input `packed_inputs [4, S]` `EnumeratedShapes` on macOS 13+)."""

        def __init__(self, inner):
            super().__init__()
            self.inner = inner
            self.has_hf_encoder = hasattr(inner, "encoder") and hasattr(inner.encoder, "config")
            if self.has_hf_encoder:
                c = inner.encoder.config
                model_type = str(getattr(c, "model_type", "")).lower()
                if model_type not in ("roberta", "bert"):
                    raise ValueError(f"PlainExportWrapper supports roberta/bert encoders only, got model_type={model_type!r}")
                hidden_act = str(getattr(c, "hidden_act", "gelu")).lower()
                if hidden_act != "gelu":
                    raise ValueError(f"PlainExportWrapper supports hidden_act='gelu' only, got {hidden_act!r}")
                pos_type = str(getattr(c, "position_embedding_type", "absolute")).lower()
                if pos_type != "absolute":
                    raise ValueError(f"PlainExportWrapper supports absolute position embeddings only, got {pos_type!r}")
                self.nh = int(c.num_attention_heads)
                self.hs = int(c.hidden_size) // self.nh
                self.hdim = int(c.hidden_size)
                self.eps = float(getattr(c, "layer_norm_eps", 1e-12))
                self.nl = int(c.num_hidden_layers)
                self.pad_id = int(getattr(c, "pad_token_id", 0) or 0)
                self.is_roberta = model_type == "roberta"
                # Register encoder weights as buffers so torch.jit.trace embeds them cleanly as Core ML constants.
                for k, v in inner.encoder.state_dict().items():
                    self.register_buffer("enc_" + k.replace(".", "_"), v.detach().clone())

        def _buf(self, name):
            return getattr(self, "enc_" + name.replace(".", "_"))

        def _ln(self, x, prefix):
            return F.layer_norm(x, (self.hdim,), self._buf(prefix + ".weight"), self._buf(prefix + ".bias"), self.eps)

        def _lin(self, x, prefix):
            return F.linear(x, self._buf(prefix + ".weight"), self._buf(prefix + ".bias"))

        def _encode_plain(self, input_ids, attention_mask):
            if self.is_roberta:
                nonpad = (input_ids != self.pad_id).to(torch.long)
                pos_ids = torch.cumsum(nonpad, dim=1) * nonpad + self.pad_id
            else:
                pos_ids = torch.cumsum(torch.ones_like(attention_mask, dtype=torch.long), dim=1) - 1
            x = (
                F.embedding(input_ids, self._buf("embeddings.word_embeddings.weight"))
                + F.embedding(pos_ids, self._buf("embeddings.position_embeddings.weight"))
                + self._buf("embeddings.token_type_embeddings.weight")[0]
            )
            x = self._ln(x, "embeddings.LayerNorm")
            m = attention_mask.to(x.dtype)
            add = ((1.0 - m) * -10000.0)[:, None, None, :]
            scale = float(self.hs) ** -0.5
            for i in range(self.nl):
                p = f"encoder.layer.{i}."
                q = self._lin(x, p + "attention.self.query").reshape(1, -1, self.nh, self.hs).transpose(1, 2)
                k = self._lin(x, p + "attention.self.key").reshape(1, -1, self.nh, self.hs).transpose(1, 2)
                v = self._lin(x, p + "attention.self.value").reshape(1, -1, self.nh, self.hs).transpose(1, 2)
                a = torch.softmax(torch.matmul(q, k.transpose(-1, -2)) * scale + add, dim=-1)
                a = torch.matmul(a, v).transpose(1, 2).reshape(1, -1, self.hdim)
                x = self._ln(x + self._lin(a, p + "attention.output.dense"), p + "attention.output.LayerNorm")
                f = F.gelu(self._lin(x, p + "intermediate.dense"))
                x = self._ln(x + self._lin(f, p + "output.dense"), p + "output.LayerNorm")
            return x

        def forward(self, packed_inputs):
            input_ids = packed_inputs[0:1].long()
            attention_mask = packed_inputs[1:2].long()
            word_first_idx = packed_inputs[2:3].long()
            word_mask = packed_inputs[3:4].long()
            if not self.has_hf_encoder:
                return self.inner.forward_export(input_ids, attention_mask, word_first_idx, word_mask)
            enc = self._encode_plain(input_ids, attention_mask)
            idx = word_first_idx.unsqueeze(-1).expand(-1, -1, self.hdim)
            word_repr = torch.gather(enc, dim=1, index=idx)
            pos_logits = self.inner.pos_head(word_repr)
            bio_logits = self.inner.bio_head(word_repr)
            arc_logits = self.inner.arc_biaffine(
                self.inner.arc_dep(word_repr), self.inner.arc_head(word_repr)
            )
            inv_key_mask = (1.0 - word_mask.to(arc_logits.dtype)).unsqueeze(1)
            arc_logits = arc_logits - inv_key_mask * 1e4
            rel_dep_proj, rel_head_vec = self.inner.rel_biaffine.project_dep_and_head(
                self.inner.rel_dep(word_repr), self.inner.rel_head(word_repr)
            )
            return pos_logits, bio_logits, arc_logits, rel_dep_proj, rel_head_vec

    return PlainExportWrapper(model).eval()


def make_partial_pad_dummy(seq_len, pad_id=0, cls_id=0, sep_id=2, vocab_size=256):
    """Create a realistic partially-padded packed `[4, seq_len]` int32 trace input (~60% valid, ~40% pad)."""
    import torch  # noqa: PLC0415

    valid_s = max(6, int(seq_len * 0.6))
    valid_w = max(4, valid_s - 2)
    span = max(16, vocab_size - 12)
    packed = torch.zeros((4, seq_len), dtype=torch.int32)
    packed[0, :] = pad_id
    packed[0, 0] = cls_id
    packed[0, 1 : valid_s - 1] = 10 + (torch.arange(valid_s - 2, dtype=torch.int32) % span)
    packed[0, valid_s - 1] = sep_id
    packed[1, :valid_s] = 1
    packed[2, :valid_w] = torch.arange(valid_w, dtype=torch.int32)
    packed[3, :valid_w] = 1
    return packed


def _compile_package(mlmodel, pkg_path, compiled_dir):
    mlmodel.save(str(pkg_path))
    compiled_dir.mkdir(parents=True, exist_ok=True)
    mlmodelc = compiled_dir / (pkg_path.stem + ".mlmodelc")
    if mlmodelc.exists():
        shutil.rmtree(mlmodelc)
    subprocess.run(["xcrun", "coremlcompiler", "compile", str(pkg_path), str(compiled_dir)], check=True)
    canonicalize_mlmodelc_jsons(mlmodelc)
    return mlmodelc


def _verify_plain_parity(model, wrapper, dummy):
    """Verify PlainExportWrapper matches HuggingFace model.forward_export before tracing."""
    import torch  # noqa: PLC0415

    pk = dummy.long()
    ref_outs = model.forward_export(pk[0:1], pk[1:2], pk[2:3], pk[3:4])
    plain_outs = wrapper(dummy)
    pos_diff = float((ref_outs[0] - plain_outs[0]).abs().max())
    max_diff = max(float((a - b).abs().max()) for a, b in zip(ref_outs, plain_outs))
    print(f"Plain export wrapper vs HuggingFace pos_diff={pos_diff:.2e} max_abs_diff={max_diff:.2e}", flush=True)
    if not (pos_diff < 1e-4 and max_diff < 5e-3):
        raise AssertionError(f"Plain export wrapper diverged: pos={pos_diff} max={max_diff}")


def export_enumerated(model, buckets, out_dir, pad_id=0, cls_id=0, sep_id=2, vocab_size=256):
    """Export ONE shared-weight Core ML model supporting all sequence buckets via single-input `EnumeratedShapes`."""
    import coremltools as ct  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415

    wrapper = make_trace_wrapper(model)
    trace_len = max(buckets)
    dummy = make_partial_pad_dummy(trace_len, pad_id=pad_id, cls_id=cls_id, sep_id=sep_id, vocab_size=vocab_size)
    with torch.no_grad():
        _verify_plain_parity(model, wrapper, dummy)
        traced = torch.jit.trace(wrapper, (dummy,), check_trace=False)

    enum_shape = ct.EnumeratedShapes(shapes=[(4, s) for s in buckets], default=(4, min(buckets)))
    mlmodel = ct.convert(
        traced,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS13,
        compute_precision=ct.precision.FLOAT16,
        inputs=[ct.TensorType(name="packed_inputs", shape=enum_shape, dtype=np.int32)],
        outputs=[
            ct.TensorType(name="pos_logits"),
            ct.TensorType(name="bio_logits"),
            ct.TensorType(name="arc_logits"),
            ct.TensorType(name="rel_dep_proj"),
            ct.TensorType(name="rel_head_vec"),
        ],
    )
    pkg = pathlib.Path(out_dir) / "c2_parser.mlpackage"
    mlmodelc = _compile_package(mlmodel, pkg, pathlib.Path(out_dir) / "compiled")
    return pkg, mlmodelc


def export_bucket(model, seq_len, out_dir, pad_id=0, cls_id=0, sep_id=2, vocab_size=256):
    """Export a single fixed-shape Core ML bucket (used only with `--separate-buckets`)."""
    import coremltools as ct  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415

    wrapper = make_trace_wrapper(model)
    dummy = make_partial_pad_dummy(seq_len, pad_id=pad_id, cls_id=cls_id, sep_id=sep_id, vocab_size=vocab_size)
    with torch.no_grad():
        _verify_plain_parity(model, wrapper, dummy)
        traced = torch.jit.trace(wrapper, (dummy,), check_trace=False)

    mlmodel = ct.convert(
        traced,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS13,
        compute_precision=ct.precision.FLOAT16,
        inputs=[ct.TensorType(name="packed_inputs", shape=(4, seq_len), dtype=np.int32)],
        outputs=[
            ct.TensorType(name="pos_logits"),
            ct.TensorType(name="bio_logits"),
            ct.TensorType(name="arc_logits"),
            ct.TensorType(name="rel_dep_proj"),
            ct.TensorType(name="rel_head_vec"),
        ],
    )
    pkg = pathlib.Path(out_dir) / f"c2_s{seq_len}.mlpackage"
    mlmodelc = _compile_package(mlmodel, pkg, pathlib.Path(out_dir) / "compiled")
    return pkg, mlmodelc


def decode_rel_for_heads(rel_dep_proj, rel_head_vec, heads):
    """Reconstruct relation argmax for valid word slots `1..valid_w-1` from factored Core ML outputs."""
    import numpy as np  # noqa: PLC0415

    # rel_dep_proj: [1, W, R, D], rel_head_vec: [1, W, D], heads: [valid_w - 1]
    n_tok = len(heads)
    dep = rel_dep_proj[0, 1 : 1 + n_tok]     # [N, R, D]
    hd = rel_head_vec[0, heads]               # [N, D]
    logits = np.einsum("nrd,nd->nr", dep, hd) # [N, R]
    return logits.argmax(-1)


def benchmark_and_parity(
    pkg_path, pt_model, seq_len, real_samples=None, prev_bucket=0, max_real_samples=20, vocab_size=30000, pad_id=0, runs_per_sample=3
):
    """Benchmark latency + PyTorch-vs-CoreML parity + CPU-vs-ANE flip rate on real claims (or varied fallback)."""
    import coremltools as ct  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415

    samples = []
    if real_samples:
        fitting = [w for w in real_samples if len(w["input_ids"]) <= seq_len and len(w["word_first"]) <= seq_len]
        in_band = [w for w in fitting if max(len(w["input_ids"]), len(w["word_first"])) > prev_bucket]
        shorter = [w for w in fitting if max(len(w["input_ids"]), len(w["word_first"])) <= prev_bucket]
        chosen = (in_band + shorter)[:max_real_samples]
        for win in chosen:
            s, w = len(win["input_ids"]), len(win["word_first"])
            packed = np.zeros((4, seq_len), dtype=np.int32)
            packed[0, :] = pad_id
            packed[0, :s] = np.array(win["input_ids"], dtype=np.int32)
            packed[1, :s] = 1
            packed[2, :w] = np.array(win["word_first"], dtype=np.int32)
            packed[3, :w] = 1
            samples.append((w, {"packed_inputs": packed}))
    used_real = bool(samples)
    if not samples:
        rng = np.random.default_rng(20261204 + seq_len)
        hi = max(1000, min(vocab_size - 1, 20000))
        for k in range(10):
            frac = 0.30 + 0.65 * (k / 9.0)
            valid_s = max(4, min(seq_len, int(seq_len * frac)))
            valid_w = max(2, min(seq_len, int(valid_s * 0.85)))
            packed = np.zeros((4, seq_len), dtype=np.int32)
            packed[0, :] = pad_id
            packed[0, :valid_s] = rng.integers(10, hi, size=valid_s, dtype=np.int32)
            packed[1, :valid_s] = 1
            packed[2, :valid_w] = np.linspace(0, valid_s - 2, num=valid_w, dtype=np.int32)
            packed[3, :valid_w] = 1
            samples.append((valid_w, {"packed_inputs": packed}))

    # PyTorch CPU reference predictions on the exact same inputs.
    pt_preds = []
    with torch.no_grad():
        for valid_w, inp in samples:
            pk = torch.from_numpy(inp["packed_inputs"]).long()
            p, b, a, rd, rh = pt_model.forward_export(pk[0:1], pk[1:2], pk[2:3], pk[3:4])
            pt_preds.append({
                "pos_logits": p.numpy(), "bio_logits": b.numpy(), "arc_logits": a.numpy(),
                "rel_dep_proj": rd.numpy(), "rel_head_vec": rh.numpy(),
            })

    res = {"usedRealClaims": used_real}
    outputs = {}
    for name, cu in (("cpuOnly", ct.ComputeUnit.CPU_ONLY), ("cpuAndNE", ct.ComputeUnit.CPU_AND_NE)):
        m = ct.models.MLModel(str(pkg_path), compute_units=cu)
        _ = m.predict(samples[0][1])  # warm-up
        times = []
        preds = []
        for _, inp in samples:
            last = None
            for _ in range(runs_per_sample):
                t0 = time.perf_counter()
                last = m.predict(inp)
                times.append((time.perf_counter() - t0) * 1000.0)
            preds.append(last)
        times.sort()
        res[name] = {
            "p50Ms": int(round(times[len(times) // 2])),
            "p95Ms": int(round(times[int(len(times) * 0.95)])),
            "samples": len(samples),
        }
        outputs[name] = preds

    def compare_pair(ref_list, cand_list):
        flips = {}
        for key in ("pos_logits", "bio_logits", "arc_logits", "rel_logits"):
            tot_f, tot_p = 0, 0
            for idx, (valid_w, _) in enumerate(samples):
                if key == "rel_logits":
                    ref_h = ref_list[idx]["arc_logits"][0, 1:valid_w].argmax(-1)
                    a = decode_rel_for_heads(ref_list[idx]["rel_dep_proj"], ref_list[idx]["rel_head_vec"], ref_h)
                    b = decode_rel_for_heads(cand_list[idx]["rel_dep_proj"], cand_list[idx]["rel_head_vec"], ref_h)
                else:
                    a = ref_list[idx][key][0, 1:valid_w].argmax(-1)
                    b = cand_list[idx][key][0, 1:valid_w].argmax(-1)
                tot_f += int((a != b).sum())
                tot_p += int(a.size)
            flips[key] = {
                "flips": tot_f, "positions": tot_p,
                "flipRatePpm": int(round(1_000_000.0 * tot_f / max(1, tot_p))),
            }
        return flips

    res["pytorchVsCpuOnlyFlips"] = compare_pair(pt_preds, outputs["cpuOnly"])
    res["pytorchVsCpuAndNEFlips"] = compare_pair(pt_preds, outputs["cpuAndNE"])
    res["cpuVsAneArgmaxFlips"] = compare_pair(outputs["cpuOnly"], outputs["cpuAndNE"])
    return res


def copy_tokenizer_artifacts(src_dir, dst_dir):
    src = pathlib.Path(src_dir)
    if not src.is_dir():
        return []
    dst = pathlib.Path(dst_dir) / "tokenizer"
    dst.mkdir(parents=True, exist_ok=True)
    copied = []
    for name in ("tokenizer.json", "vocab.txt", "vocab.json", "merges.txt", "tokenizer_config.json",
                 "special_tokens_map.json"):
        p = src / name
        if p.is_file():
            shutil.copy2(p, dst / name)
            copied.append(name)
    return copied


def selftest():
    """Verify canonical JSON, float rejection, .mlmodelc canonicalization, and (if torch) factored int32 TraceWrapper."""
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="c2-export-selftest-"))
    try:
        assert not has_float({"a": 1, "b": ["x", 2]})
        assert has_float({"a": [1, {"c": 0.5}]})

        ok_dir = tmp / "ok.mlmodelc"
        ok_dir.mkdir()
        (ok_dir / "metadata.json").write_text('{\n  "b": 2,\n  "a": 1\n}\n', encoding="utf-8")
        canonicalize_mlmodelc_jsons(ok_dir)
        assert (ok_dir / "metadata.json").read_text(encoding="utf-8") == '{"a":1,"b":2}\n'

        bad_dir = tmp / "bad.mlmodelc"
        bad_dir.mkdir()
        (bad_dir / "metadata.json").write_text('{"temp": 1.25}\n', encoding="utf-8")
        try:
            canonicalize_mlmodelc_jsons(bad_dir)
            raise AssertionError("Expected ValueError on float-containing .mlmodelc JSON")
        except ValueError:
            pass

        try:
            import torch  # noqa: PLC0415

            class DummyParser(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.emb = torch.nn.Embedding(64, 8)
                    self.lin = torch.nn.Linear(8, 4)

                def forward_export(self, input_ids, attention_mask, word_first_idx, word_mask):
                    enc = self.emb(input_ids)
                    idx = word_first_idx.unsqueeze(-1).expand(-1, -1, enc.size(-1))
                    w = torch.gather(enc, dim=1, index=idx)
                    pos = self.lin(w)
                    arc = torch.matmul(w, w.transpose(-1, -2)) - (1.0 - word_mask.float()).unsqueeze(1) * 1e4
                    rel_dep = pos.unsqueeze(-1).expand(-1, -1, -1, 5)
                    rel_head = torch.ones((w.size(0), w.size(1), 5))
                    return pos, pos, arc, rel_dep, rel_head

            w = make_trace_wrapper(DummyParser())
            dummy = make_partial_pad_dummy(16, pad_id=1, vocab_size=64)
            assert int(dummy[1].sum()) < 16 and int(dummy[3].sum()) < 16  # partial padding verified
            with torch.no_grad():
                traced = torch.jit.trace(w, (dummy,))
                outs = traced(dummy)
                assert len(outs) == 5
            torch_status = "ran"
        except ImportError:
            torch_status = "skipped (torch not installed)"
        print(f"export_coreml selftest: ok (torch checks: {torch_status})")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description="Export C2 checkpoint to Core ML with EnumeratedShapes & parity checks.")
    ap.add_argument("--checkpoint")
    ap.add_argument("--config")
    ap.add_argument("--tokenizer", help="Tokenizer dir (defaults to <config_dir>/tokenizer)")
    ap.add_argument("--parity-data", help="Optional real parsed JSONL (e.g. gold_test) for PyTorch<->CoreML parity")
    ap.add_argument("--out")
    ap.add_argument("--buckets", type=int, nargs="+", default=[128, 256, 512])
    ap.add_argument("--separate-buckets", action="store_true", help="Export 3 separate models instead of EnumeratedShapes")
    ap.add_argument("--benchmark", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return
    if not args.checkpoint or not args.config or not args.out:
        ap.error("--checkpoint, --config, and --out are required unless --selftest is specified")

    import torch  # noqa: PLC0415

    cfg_path = pathlib.Path(args.config)
    cfg = json.load(open(cfg_path, encoding="utf-8"))
    PatentShallowParser, _ = train_c2.build_model_class()
    enc_cfg = cfg.get("encoder_config")
    model = PatentShallowParser(
        backbone_name=None if enc_cfg else cfg["backbone"],
        encoder_config=enc_cfg,
        n_pos=len(cfg.get("penn_tags", schema.PENN_TAGS)),
        n_bio=len(cfg.get("bio_tags", schema.BIO_TAGS)),
        n_rel=len(cfg.get("dep_rels", schema.DEP_RELS)),
        d_arc=int(cfg.get("d_arc", 128)),
        d_rel=int(cfg.get("d_rel", 64)),
        dropout=float(cfg.get("dropout", 0.15)),
        attn_implementation="eager",
    )
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu")["state_dict"], strict=True)
    model.eval()

    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    labels = {
        "schemaVersion": cfg.get("schema_version", schema.SCHEMA_VERSION),
        "penn_tags": cfg.get("penn_tags", schema.PENN_TAGS),
        "bio_tags": cfg.get("bio_tags", schema.BIO_TAGS),
        "dep_rels": cfg.get("dep_rels", schema.DEP_RELS),
    }
    (out_dir / "labels.json").write_text(canonical_json(labels), encoding="utf-8")
    tok_src = pathlib.Path(args.tokenizer) if args.tokenizer else (cfg_path.parent / "tokenizer")
    copied_tok = copy_tokenizer_artifacts(tok_src, out_dir)
    vocab_size = int(getattr(model.encoder.config, "vocab_size", 30000))
    pad_id = int(getattr(model.encoder.config, "pad_token_id", 0) or 0)
    cls_id = int(getattr(model.encoder.config, "bos_token_id", 0) or 0)
    sep_id = int(getattr(model.encoder.config, "eos_token_id", 2) or 2)

    real_wins = None
    if args.parity_data:
        if not tok_src.is_dir():
            raise FileNotFoundError(f"--parity-data requires a tokenizer directory at {tok_src}")
        from transformers import AutoTokenizer  # noqa: PLC0415

        tok = AutoTokenizer.from_pretrained(str(tok_src), use_fast=True)
        real_wins = train_c2.load_jsonl(args.parity_data, tok, max_subwords=max(args.buckets))

    buckets = sorted(set(args.buckets))
    manifest = {
        "schemaVersion": cfg.get("schema_version", schema.SCHEMA_VERSION),
        "backbone": cfg["backbone"],
        "params": int(cfg["params"]),
        "factoredRelOutputs": True,
        "inputContract": {
            "name": "packed_inputs",
            "dtype": "int32",
            "rows": ["input_ids", "attention_mask", "word_first_idx", "word_mask"],
        },
        "tokenizerFiles": copied_tok,
        "buckets": {},
    }
    if args.separate_buckets:
        manifest["mode"] = "separate_buckets"
        prev = 0
        for seq_len in buckets:
            pkg, mlmodelc = export_bucket(
                model, seq_len, out_dir, pad_id=pad_id, cls_id=cls_id, sep_id=sep_id, vocab_size=vocab_size
            )
            entry = {"seqLen": seq_len, "wordLen": seq_len, "sha256": sha256_dir(mlmodelc)}
            if args.benchmark:
                entry["bench"] = benchmark_and_parity(
                    pkg, model, seq_len, real_samples=real_wins, prev_bucket=prev, vocab_size=vocab_size, pad_id=pad_id
                )
            manifest["buckets"][str(seq_len)] = entry
            prev = seq_len
    else:
        manifest["mode"] = "enumerated_shapes"
        pkg, mlmodelc = export_enumerated(
            model, buckets, out_dir, pad_id=pad_id, cls_id=cls_id, sep_id=sep_id, vocab_size=vocab_size
        )
        manifest["sha256"] = sha256_dir(mlmodelc)
        prev = 0
        for seq_len in buckets:
            entry = {"seqLen": seq_len, "wordLen": seq_len}
            if args.benchmark:
                entry["bench"] = benchmark_and_parity(
                    pkg, model, seq_len, real_samples=real_wins, prev_bucket=prev, vocab_size=vocab_size, pad_id=pad_id
                )
            manifest["buckets"][str(seq_len)] = entry
            prev = seq_len

    if has_float(manifest):
        raise ValueError("MANIFEST.json contains a float; refusing to write non-schema-lint-safe manifest")
    (out_dir / "MANIFEST.json").write_text(canonical_json(manifest), encoding="utf-8")
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
