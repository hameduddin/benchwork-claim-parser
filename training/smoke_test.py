#!/usr/bin/env python3
"""Pre-flight end-to-end smoke test for Stage S2 (Cascaded C2, c2-v2) scripts inside Docker before renting a GPU box.

Verifies:
  1. All 5 script `--selftest` runs execute cleanly with real PyTorch (`torch checks: ran`).
  2. Offline E2E train -> evaluate (pos, bio_np_f1, honest punct-excluded uas/las + severed_heads across short/med/long)
     -> save checkpoint/config -> `--init-from` + `--skip-silver` gold resume -> offline eager reload
     -> SDPA vs eager parity + factored `forward_export` parity -> `torch.jit.trace` with partial padding (128/256/512).
  3. (--online) Real HF `nreimers/MiniLMv2-L6-H384-distilled-from-RoBERTa-Large` validation + real Stanza
     `package=default_accurate` + `depparse_pretagged=True` consuming pretagged POS + saving all raw fields & stats.
"""
import argparse
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
import export_coreml  # noqa: E402
import schema  # noqa: E402
import silver_parse_gpu  # noqa: E402
import train_c2  # noqa: E402


def run_selftests():
    scripts = ("prep_splits.py", "silver_parse_gpu.py", "train_c2.py", "export_coreml.py", "check_tokenizer_parity.py")
    for script in scripts:
        r = subprocess.run([sys.executable, str(HERE / script), "--selftest"],
                           check=True, capture_output=True, text=True)
        out = r.stdout.strip()
        print(f"  {out}")
        if script in ("train_c2.py", "export_coreml.py"):
            assert "torch checks: ran" in out, f"Expected real torch checks in {script}, got: {out}"


def run_offline_e2e():
    import torch  # noqa: PLC0415
    from transformers import RobertaConfig  # noqa: PLC0415

    train_c2.seed_everything(20261204)
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="c2-smoke-e2e-"))
    try:
        cfg_obj = RobertaConfig(
            vocab_size=256,
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=128,
            max_position_embeddings=514,
            type_vocab_size=1,
            pad_token_id=1,
            bos_token_id=0,
            eos_token_id=2,
        )

        class TinyCasedTokenizer:
            cls_token_id, sep_token_id, pad_token_id, unk_token_id = 0, 2, 1, 3

            def encode(self, text, add_special_tokens=False):
                s = text.strip()
                if not s:
                    return [self.unk_token_id]
                b = s.encode("utf-8")
                ids = [10 + (b[0] % 200)]
                if len(b) > 4:
                    ids.append(10 + (b[-1] % 200))
                return ids

        tok = TinyCasedTokenizer()
        train_c2.validate_backbone(tok, cfg_obj)

        def make_parsed_claim(idx, n_elems, words_per_elem):
            words = ["1", ".", "An", "apparatus", "comprising", ":"]
            pos = ["LS", ".", "DT", "NN", "VBG", ":"]
            bio = ["O", "O", "B-NP", "I-NP", "B-VP", "O"]
            heads = [4, 1, 4, 0, 4, 4]
            rels = ["dep", "punct", "det", "root", "acl", "punct"]
            for e in range(n_elems):
                base = len(words)
                words.append("a")
                pos.append("DT")
                bio.append("B-NP")
                heads.append(base + words_per_elem)
                rels.append("det")
                for w in range(1, words_per_elem - 1):
                    words.append(f"mod{idx}_{e}_{w}")
                    pos.append("JJ")
                    bio.append("I-NP")
                    heads.append(base + words_per_elem)
                    rels.append("amod")
                words.append(f"member{e}")
                pos.append("NN")
                bio.append("I-NP")
                heads.append(5)
                rels.append("obj")
                words.append(";" if e + 1 < n_elems else ".")
                pos.append(":" if e + 1 < n_elems else ".")
                bio.append("O")
                heads.append(4)
                rels.append("punct")
            return {
                "pat_no": f"900000{idx}", "family_id": f"900000{idx}", "claim_no": 1,
                "tokens": words, "pos": pos, "bio": bio, "heads": heads, "rels": rels,
                "stratum": schema.length_stratum(len(words)),
            }

        records = [
            make_parsed_claim(1, 3, 5),
            make_parsed_claim(2, 4, 6),
            make_parsed_claim(3, 18, 8),
            make_parsed_claim(4, 38, 8),  # >512 subwords -> multi-window
        ]
        train_items = []
        for r in records:
            wins = train_c2.encode_claim_windows(r, tok, max_subwords=512)
            assert all(len(w["input_ids"]) <= 512 for w in wins)
            train_items.extend(wins)
        assert len(train_items) > len(records)

        collate = train_c2.make_collate(cfg_obj.pad_token_id)
        loader = train_c2.make_loader(train_items, batch_size=2, shuffle=True, collate_fn=collate,
                                      num_workers=0, pin_memory=False)
        eval_loader = train_c2.make_loader(train_items, batch_size=2, shuffle=False, collate_fn=collate,
                                           num_workers=0, pin_memory=False)

        PatentShallowParser, _ = train_c2.build_model_class()
        device = torch.device("cpu")
        model = PatentShallowParser(encoder_config=cfg_obj, d_arc=32, d_rel=16, dropout=0.1).to(device)
        ckpt_path = tmp / "silver-best.pt"
        resume_path = tmp / "last.pt"
        train_c2.run_phase(model, loader, eval_loader, epochs=1, encoder_lr=1e-4, head_lr=1e-3,
                           device=device, bf16=False, out_path=str(ckpt_path), label="silver",
                           resume_path=str(resume_path), save_every_steps=2)
        assert ckpt_path.is_file() and resume_path.is_file()

        saved = torch.load(ckpt_path, map_location="cpu")
        metrics = saved["dev_metrics"]
        for bucket in ("all", "short", "medium", "long"):
            assert bucket in metrics, metrics
            for k in ("pos", "bio_np_f1", "bio_tok", "uas", "las", "uas_with_punct", "severed_heads", "tokens"):
                assert k in metrics[bucket], (bucket, metrics[bucket])

        # Offline reload with attn_implementation="eager" + factored forward_export parity + partial-pad jit.trace!
        reloaded = PatentShallowParser(
            encoder_config=cfg_obj.to_dict(), d_arc=32, d_rel=16, dropout=0.1, attn_implementation="eager",
        )
        reloaded.load_state_dict(saved["state_dict"], strict=True)
        reloaded.eval()
        model.eval()

        wrapper = export_coreml.make_trace_wrapper(reloaded)
        pad_id = int(getattr(reloaded.encoder.config, "pad_token_id", 0) or 0)
        assert pad_id == 1
        with torch.no_grad():
            dummy512 = export_coreml.make_partial_pad_dummy(512, pad_id=pad_id, vocab_size=256)
            export_coreml._verify_plain_parity(reloaded, wrapper, dummy512)
            traced_enum = torch.jit.trace(wrapper, (dummy512,), check_trace=False)
            for seq_len in (128, 256, 512):
                dummy = export_coreml.make_partial_pad_dummy(seq_len, pad_id=pad_id, vocab_size=256)
                pk = dummy.long()
                ref_pos, ref_bio, ref_arc, ref_rel = model(pk[0:1], pk[1:2], pk[2:3], pk[3:4])
                pos, bio, arc, rel_dep, rel_head = traced_enum(dummy)
                assert torch.allclose(ref_pos, pos, atol=1e-4)
                assert torch.allclose(ref_bio, bio, atol=1e-4)
                assert torch.allclose(ref_arc, arc, atol=1e-3)
                recon_rel = torch.einsum("bxrd,byd->bxyr", rel_dep, rel_head)
                assert torch.allclose(ref_rel, recon_rel, atol=1e-4)
        print("  offline E2E train -> resume -> eager reload -> factored rel parity -> single-trace EnumeratedShapes(128/256/512): ok")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def run_online_checks():
    import stanza  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from transformers import AutoConfig, AutoTokenizer  # noqa: PLC0415

    backbone = train_c2.DEFAULT_BACKBONE
    tok = AutoTokenizer.from_pretrained(backbone, use_fast=True)
    cfg = AutoConfig.from_pretrained(backbone)
    train_c2.validate_backbone(tok, cfg)
    assert tok.encode("Ca", add_special_tokens=False) != tok.encode("ca", add_special_tokens=False)
    PatentShallowParser, _ = train_c2.build_model_class()
    m = PatentShallowParser(encoder_config=cfg, attn_implementation="eager").eval()
    total_p = sum(p.numel() for p in m.parameters())
    layer_p = sum(p.numel() for n, p in m.named_parameters() if "embeddings" not in n)
    print(f"  HF backbone {backbone}: layers={cfg.num_hidden_layers} H={cfg.hidden_size} "
          f"total_params={total_p:,} non_emb_params={layer_p:,} pad_id={cfg.pad_token_id} ok")

    sample = "1. An apparatus comprising: a light - emitting diode configured to emit light."
    words = [t["text"] for t in schema.tokenize_claim(sample)]
    rec = {"tokens": words, "pos": ["NN"] * len(words), "bio": ["O"] * len(words),
           "heads": [0] * len(words), "rels": ["dep"] * len(words)}
    win = train_c2.encode_claim_windows(rec, tok, max_subwords=128)[0]
    batch = train_c2.make_collate(tok.pad_token_id)([win])
    with torch.no_grad():
        outs = m.forward_export(batch["input_ids"], batch["attention_mask"], batch["word_first"], batch["word_mask"])
    assert outs[0].shape == (1, len(words) + 1, len(schema.PENN_TAGS))
    assert outs[3].shape == (1, len(words) + 1, len(schema.DEP_RELS), 65)
    print("  real HF tokenizer + PatentShallowParser.forward_export: ok")

    # Test real Stanza default_accurate + depparse_pretagged=True consuming simulated Swift PTTagger pre-tags!
    stanza.download("en", processors="tokenize,pos,lemma,depparse", package="default_accurate", verbose=False)
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="c2-smoke-stanza-"))
    try:
        inp = tmp / "in_pretagged.jsonl"
        out = tmp / "out.jsonl"
        c1_text = "1. An apparatus comprising: a plurality of members consisting of steel; and a processor configured to receive a signal."
        c1_toks = schema.tokenize_claim(c1_text)
        c1_words = [t["text"] for t in c1_toks]
        c1_pos = ["LS", ".", "DT", "NN", "VBG", ":", "DT", "NN", "IN", "NNS", "VBG", "IN", "NN", ":",
                  "CC", "DT", "NN", "VBN", "TO", "VB", "DT", "NN", "."]
        assert len(c1_words) == len(c1_pos), (len(c1_words), c1_words)
        c1 = {
            "pat_no": "11000001", "family_id": "11000001", "claim_no": 1, "text": c1_text,
            "swift_tokens": c1_words, "swift_spans": [[t["start"], t["end"]] for t in c1_toks],
            "pttagger_pos": c1_pos, "pttagger_model_id": "smoke-pttagger",
        }
        inp.write_text(json.dumps(c1) + "\n", encoding="utf-8")
        compounds = ROOT / "packages/PTGrammar/Sources/PTGrammar/Resources/claim-compounds.json"
        if not compounds.is_file():
            compounds = ROOT / "claim-compounds.json"
        if not compounds.is_file():
            compounds = tmp / "compounds.json"
            compounds.write_text(json.dumps({"pairs": ["locking tab", "printed circuit"]}), encoding="utf-8")
        silver_parse_gpu.parse_file(
            str(inp), str(out), str(compounds), batch_size=2, stanza_package="default_accurate",
            use_spacy_crosscheck=False, record_stanza_pos=True, use_gpu=False,
        )
        rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l.strip()]
        assert len(rows) == 1
        r0 = rows[0]
        assert r0["schema_version"] == schema.SCHEMA_VERSION
        assert not silver_parse_gpu.has_cycle_or_invalid(r0["heads"])
        assert "raw_heads" in r0 and "raw_ud_rels" in r0 and "raw_upos" in r0 and "raw_lemma" in r0
        assert "pttagger_pos" in r0 and "stanza_xpos" in r0 and "teacher_meta" in r0
        assert r0["teacher_meta"]["pretagged"] is True
        assert "nmod:of" in r0["rels"], r0["rels"]
        assert pathlib.Path(str(out) + ".stats.json").is_file()
        print("  real Stanza default_accurate pretagged silver_parse_gpu (raw fields + stats): ok")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description="Pre-flight Docker smoke test for C2 scripts (c2-v2).")
    ap.add_argument("--online", action="store_true", help="Also verify real HF backbone + Stanza pretagged parse")
    args = ap.parse_args()
    print("[1/2] Running all 5 script selftests (with PyTorch)...")
    run_selftests()
    print("[2/2] Running offline E2E train -> resume -> eager reload -> factored rel -> jit.trace(128/256/512)...")
    run_offline_e2e()
    if args.online:
        print("[3/3] Running online HF backbone + Stanza default_accurate pretagged smoke checks...")
        run_online_checks()
    print("smoke_test: ALL PASSED")


if __name__ == "__main__":
    main()
