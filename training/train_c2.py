#!/usr/bin/env python3
"""Train Stage S2 Cascaded C2: compact 4-6L case-preserving standard-attention patent shallow parser.

Architecture (per independently reviewed docs/briefs/class1-local-nlp-replacement.md & claim-dependency-guideline.md):
  - Case-preserving 4-6L standard-attention encoder (default: nreimers/MiniLMv2-L6-H384-distilled-from-RoBERTa-Large;
    6 layers, H=384, ~11.1M non-embedding params, byte-level BPE preserving case; NO DeBERTa).
  - Per-ClaimToken subword encoding with `word_first_idx` gather (1:1 UTF-8 span alignment) and explicit `word_mask`
    so padded key columns are masked to -1e4 (zero ROOT softmax dilution).
  - `(preamble + element)` segmentation for >512-subword claims; cross-window severed heads are masked in loss (-100)
    but COUNTED AS ERRORS in UAS/LAS evaluation so long-claim scores are never inflated.
  - Core ML MIL-safe 2-op matmul Biaffine heads + factored `forward_export` (7.6x smaller Core ML output).
  - Reproducible (`--seed`), crash-resumable (`--resume` + `--save-every-steps`), supports `--init-from` / `--skip-silver`
    and Apple Silicon `mps` for local gold fine-tuning without a second GPU rental.
  - Writes `config.json` + `tokenizer/` BEFORE training begins so partial/best checkpoints are always exportable.
"""
import argparse
import collections
import hashlib
import inspect
import json
import os
import pathlib
import random
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import schema  # noqa: E402

DEFAULT_BACKBONE = "nreimers/MiniLMv2-L6-H384-distilled-from-RoBERTa-Large"
OVERLAP_TOKENS = 24


def seed_everything(seed):
    random.seed(seed)
    try:
        import numpy as np  # noqa: PLC0415

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch  # noqa: PLC0415

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def select_device(requested="auto"):
    import torch  # noqa: PLC0415

    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_special_ids(tokenizer):
    cls_id = tokenizer.cls_token_id if getattr(tokenizer, "cls_token_id", None) is not None else tokenizer.bos_token_id
    sep_id = tokenizer.sep_token_id if getattr(tokenizer, "sep_token_id", None) is not None else tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if getattr(tokenizer, "pad_token_id", None) is not None else 0
    unk_id = tokenizer.unk_token_id if getattr(tokenizer, "unk_token_id", None) is not None else sep_id
    if cls_id is None or sep_id is None:
        raise ValueError("Tokenizer must define cls/bos and sep/eos token IDs")
    return cls_id, sep_id, pad_id, unk_id


def validate_backbone(tokenizer, encoder_config, allow_uncased=False, allow_deep=False, allow_nonstandard_attn=False):
    """Fail loudly if backbone violates brief §3 (case-preserving, 4-6 layers, standard attention)."""
    model_type = str(getattr(encoder_config, "model_type", "")).lower()
    if not allow_nonstandard_attn and "deberta" in model_type:
        raise ValueError(f"Backbone model_type={model_type!r} uses disentangled attention (unsupported on Core ML)")
    n_layers = int(getattr(encoder_config, "num_hidden_layers", 0))
    if not allow_deep and n_layers > 6:
        raise ValueError(
            f"Backbone has {n_layers} layers (brief §3 requires 4-6L for Core ML latency). "
            "Use a 4-6L encoder or pass --allow-deep explicitly."
        )
    if not allow_uncased:
        upper_ids = tokenizer.encode("Patent", add_special_tokens=False)
        lower_ids = tokenizer.encode("patent", add_special_tokens=False)
        if upper_ids == lower_ids:
            raise ValueError(
                "Tokenizer collapses case ('Patent' == 'patent'). Brief §3 requires a case-preserving encoder "
                f"(e.g. {DEFAULT_BACKBONE}). Pass --allow-uncased only to override."
            )


def _supports_add_pooling_layer(model_cls):
    try:
        return "add_pooling_layer" in inspect.signature(model_cls.__init__).parameters
    except (TypeError, ValueError):
        return False


def build_model_class():
    import torch  # noqa: PLC0415
    import torch.nn as nn  # noqa: PLC0415
    from transformers import AutoConfig, AutoModel  # noqa: PLC0415

    class Biaffine(nn.Module):
        """Core ML MIL-compatible Biaffine scorer using two sequential 2-operand matmuls (no 3-op einsum)."""

        def __init__(self, in_dim, out_dim=1, bias_x=True, bias_y=True):
            super().__init__()
            self.in_dim = in_dim
            self.out_dim = out_dim
            self.bias_x = bias_x
            self.bias_y = bias_y
            self.dx = in_dim + int(bias_x)
            self.dy = in_dim + int(bias_y)
            self.weight = nn.Parameter(torch.zeros(out_dim, self.dx, self.dy))
            nn.init.xavier_uniform_(self.weight)

        def project_dep_and_head(self, x, y):
            """Factored projection for Core ML export: returns `(dep_proj [B, Lx, O, dy], head_vec [B, Ly, dy])`."""
            if self.bias_x:
                x = torch.cat([x, torch.ones_like(x[..., :1])], dim=-1)
            if self.bias_y:
                y = torch.cat([y, torch.ones_like(y[..., :1])], dim=-1)
            bsz, lx, _ = x.shape
            w_flat = self.weight.permute(1, 0, 2).reshape(self.dx, self.out_dim * self.dy)
            dep_proj = torch.matmul(x, w_flat).reshape(bsz, lx, self.out_dim, self.dy)
            return dep_proj, y

        def forward(self, x, y):
            dep_proj, y_aug = self.project_dep_and_head(x, y)
            # xw: [B, O, Lx, dy]
            xw = dep_proj.permute(0, 2, 1, 3)
            # s: [B, O, Lx, Ly]
            s = torch.matmul(xw, y_aug.unsqueeze(1).transpose(-1, -2))
            if self.out_dim == 1:
                return s.squeeze(1)
            return s.permute(0, 2, 3, 1)

    class PatentShallowParser(nn.Module):
        def __init__(self, backbone_name=None, encoder_config=None, n_pos=len(schema.PENN_TAGS),
                     n_bio=len(schema.BIO_TAGS), n_rel=len(schema.DEP_RELS), d_arc=128, d_rel=64, dropout=0.15,
                     attn_implementation=None):
            super().__init__()
            extra_kw = {"attn_implementation": attn_implementation} if attn_implementation else {}
            if encoder_config is not None:
                if isinstance(encoder_config, dict):
                    cfg_copy = dict(encoder_config)
                    mtype = cfg_copy.pop("model_type")
                    cfg_obj = AutoConfig.for_model(mtype, **cfg_copy)
                else:
                    cfg_obj = encoder_config
                if _supports_add_pooling_layer(AutoModel._model_mapping.get(type(cfg_obj), object)):
                    extra_kw["add_pooling_layer"] = False
                self.encoder = AutoModel.from_config(cfg_obj, **extra_kw)
            elif backbone_name is not None:
                cfg_obj = AutoConfig.from_pretrained(backbone_name)
                if _supports_add_pooling_layer(AutoModel._model_mapping.get(type(cfg_obj), object)):
                    extra_kw["add_pooling_layer"] = False
                self.encoder = AutoModel.from_pretrained(backbone_name, **extra_kw)
            else:
                raise ValueError("Provide either backbone_name or encoder_config")
            h = self.encoder.config.hidden_size
            self.drop = nn.Dropout(dropout)
            self.pos_head = nn.Linear(h, n_pos)
            self.bio_head = nn.Linear(h, n_bio)
            # Biaffine arc + relation projections (word 0 = [CLS]/<s> acts as ROOT head!)
            self.arc_dep = nn.Sequential(nn.Linear(h, d_arc), nn.GELU(), nn.Dropout(dropout))
            self.arc_head = nn.Sequential(nn.Linear(h, d_arc), nn.GELU(), nn.Dropout(dropout))
            self.rel_dep = nn.Sequential(nn.Linear(h, d_rel), nn.GELU(), nn.Dropout(dropout))
            self.rel_head = nn.Sequential(nn.Linear(h, d_rel), nn.GELU(), nn.Dropout(dropout))
            self.arc_biaffine = Biaffine(d_arc, out_dim=1, bias_x=True, bias_y=False)
            self.rel_biaffine = Biaffine(d_rel, out_dim=n_rel, bias_x=True, bias_y=True)

        def _encode_words(self, input_ids, attention_mask, word_first_idx):
            enc = self.drop(self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state)
            idx = word_first_idx.unsqueeze(-1).expand(-1, -1, enc.size(-1))
            return torch.gather(enc, dim=1, index=idx)  # [B, W, H]

        def forward(self, input_ids, attention_mask, word_first_idx, word_mask):
            """Training/eval forward returning full `(pos_logits, bio_logits, arc_logits, rel_logits)`."""
            word_repr = self._encode_words(input_ids, attention_mask, word_first_idx)
            pos_logits = self.pos_head(word_repr)
            bio_logits = self.bio_head(word_repr)
            arc_logits = self.arc_biaffine(self.arc_dep(word_repr), self.arc_head(word_repr))
            inv_key_mask = (1.0 - word_mask.to(arc_logits.dtype)).unsqueeze(1)
            arc_logits = arc_logits - inv_key_mask * 1e4
            rel_logits = self.rel_biaffine(self.rel_dep(word_repr), self.rel_head(word_repr))
            return pos_logits, bio_logits, arc_logits, rel_logits

        def forward_export(self, input_ids, attention_mask, word_first_idx, word_mask):
            """Core ML export forward with factored relation outputs (7.6x smaller output tensor than [B,W,W,R]).

            Swift computes relation logits only for the decoded head `h` of each token `i`:
              `rel_logits[i, r] = dot(rel_dep_proj[0, i, r], rel_head_vec[0, h])`
            """
            word_repr = self._encode_words(input_ids, attention_mask, word_first_idx)
            pos_logits = self.pos_head(word_repr)
            bio_logits = self.bio_head(word_repr)
            arc_logits = self.arc_biaffine(self.arc_dep(word_repr), self.arc_head(word_repr))
            inv_key_mask = (1.0 - word_mask.to(arc_logits.dtype)).unsqueeze(1)
            arc_logits = arc_logits - inv_key_mask * 1e4
            rel_dep_proj, rel_head_vec = self.rel_biaffine.project_dep_and_head(
                self.rel_dep(word_repr), self.rel_head(word_repr)
            )
            return pos_logits, bio_logits, arc_logits, rel_dep_proj, rel_head_vec

    return PatentShallowParser, Biaffine


def _build_window(record, pieces_per_word, win_indices, scored_set, cls_id, sep_id, stratum):
    """Build one encoded window with exact 1:1 `word_first` alignment, remapped heads, and severed-head tracking."""
    sub_ids = [cls_id]
    word_first = [0]
    pos_y = [-100]
    bio_y = [-100]
    head_y = [-100]
    rel_y = [-100]
    severed = [0]
    is_punct = [0]
    orig_to_win = {orig_idx: pos_1idx for pos_1idx, orig_idx in enumerate(win_indices, 1)}

    for orig_idx in win_indices:
        pieces = pieces_per_word[orig_idx]
        word_first.append(len(sub_ids))
        sub_ids.extend(pieces)
        if orig_idx not in scored_set:
            pos_y.append(-100)
            bio_y.append(-100)
            head_y.append(-100)
            rel_y.append(-100)
            severed.append(0)
            is_punct.append(0)
            continue
        ptag = record["pos"][orig_idx]
        pos_y.append(schema.PENN_TO_ID.get(ptag, -100))
        bio_y.append(schema.BIO_TO_ID.get(record["bio"][orig_idx], -100))
        is_punct.append(1 if ptag in schema.PUNCT_PENN_TAGS else 0)
        orig_h = record["heads"][orig_idx]
        if orig_h == 0:
            win_h = 0
            was_severed = 0
        elif orig_h is not None and orig_h > 0 and (orig_h - 1) in orig_to_win:
            win_h = orig_to_win[orig_h - 1]
            was_severed = 0
        elif orig_h is not None and orig_h > 0:
            # Gold head exists outside this window: mask in training loss (-100), but count as error in UAS/LAS!
            win_h = -100
            was_severed = 1
        else:
            win_h = -100
            was_severed = 0
        head_y.append(win_h)
        severed.append(was_severed)
        rel_y.append(schema.DEP_TO_ID.get(record["rels"][orig_idx], -100) if win_h >= 0 else -100)

    sub_ids.append(sep_id)
    return {
        "input_ids": sub_ids,
        "word_first": word_first,
        "pos": pos_y,
        "bio": bio_y,
        "head": head_y,
        "rel": rel_y,
        "severed": severed,
        "is_punct": is_punct,
        "stratum": stratum,
    }


def encode_claim_windows(record, tokenizer, max_subwords=512):
    """Encode a claim into 1 or more windows (`(preamble + element)` when > max_subwords)."""
    words = record["tokens"]
    if not words:
        return []
    cls_id, sep_id, _, unk_id = get_special_ids(tokenizer)
    stratum = record.get("stratum") or schema.length_stratum(len(words))
    budget = max_subwords - 2  # reserve CLS/BOS and SEP/EOS
    pre_cap = min(budget - 1, max(1, budget // 3))
    max_word_subs = max(1, budget - pre_cap)

    pieces_per_word = []
    for idx, w in enumerate(words):
        tok_str = (" " + w) if idx > 0 else w
        pieces = tokenizer.encode(tok_str, add_special_tokens=False)
        if not pieces:
            pieces = tokenizer.encode(w, add_special_tokens=False) or [unk_id]
        if len(pieces) > max_word_subs:
            pieces = pieces[:max_word_subs]
        pieces_per_word.append(pieces)

    total_subs = sum(len(p) for p in pieces_per_word)
    if total_subs <= budget:
        all_idx = list(range(len(words)))
        return [_build_window(record, pieces_per_word, all_idx, set(all_idx), cls_id, sep_id, stratum)]

    preamble, elements = schema.split_claim_elements(words)
    pre_kept = []
    pre_subs = 0
    for idx in preamble:
        plen = len(pieces_per_word[idx])
        if pre_subs + plen > pre_cap:
            break
        pre_kept.append(idx)
        pre_subs += plen
    if len(pre_kept) < len(preamble):
        elements = [preamble[len(pre_kept):]] + elements

    windows = []
    scored_so_far = set()

    def emit(win_idx):
        new_scored = [k for k in win_idx if k not in scored_so_far]
        if not new_scored:
            return
        scored_so_far.update(new_scored)
        windows.append(_build_window(record, pieces_per_word, win_idx, set(new_scored), cls_id, sep_id, stratum))

    if not elements:
        emit(pre_kept)
        return windows

    cur_body = []
    cur_subs = pre_subs
    for elem in elements:
        elem_subs = sum(len(pieces_per_word[k]) for k in elem)
        if cur_body and cur_subs + elem_subs > budget:
            emit(pre_kept + cur_body)
            cur_body = []
            cur_subs = pre_subs
        if pre_subs + elem_subs <= budget:
            cur_body.extend(elem)
            cur_subs += elem_subs
        else:
            if cur_body:
                emit(pre_kept + cur_body)
                cur_body = []
                cur_subs = pre_subs
            pos = 0
            while pos < len(elem):
                pos_subs = len(pieces_per_word[elem[pos]])
                start = pos
                overlap_subs = 0
                for back in range(pos - 1, max(-1, pos - (OVERLAP_TOKENS + 1)), -1):
                    blen = len(pieces_per_word[elem[back]])
                    if pre_subs + overlap_subs + blen + pos_subs > budget:
                        break
                    overlap_subs += blen
                    start = back
                chunk = []
                csubs = pre_subs
                j = start
                while j < len(elem):
                    plen = len(pieces_per_word[elem[j]])
                    if csubs + plen > budget and chunk:
                        break
                    chunk.append(elem[j])
                    csubs += plen
                    j += 1
                assert j > pos, f"Sub-element slicer failed to advance at pos={pos}"
                emit(pre_kept + chunk)
                pos = j
    if cur_body:
        emit(pre_kept + cur_body)
    return windows


def extract_bio_spans(tag_ids, target_type="NP"):
    """Extract `(start, end_exclusive)` spans of `target_type` from a sequence of BIO tag IDs (CoNLL/seqeval rules)."""
    b_id = schema.BIO_TO_ID[f"B-{target_type}"]
    i_id = schema.BIO_TO_ID[f"I-{target_type}"]
    spans = set()
    start = None
    for idx, tid in enumerate(tag_ids):
        if tid == b_id:
            if start is not None:
                spans.add((start, idx))
            start = idx
        elif tid == i_id:
            if start is None:
                start = idx
        else:
            if start is not None:
                spans.add((start, idx))
                start = None
    if start is not None:
        spans.add((start, len(tag_ids)))
    return spans


def span_f1(tp, pred_n, gold_n):
    if tp == 0:
        return 0.0
    p = tp / max(1, pred_n)
    r = tp / max(1, gold_n)
    return 100.0 * 2.0 * p * r / (p + r)


class LengthBucketBatchSampler:
    """Groups similar-length sequences into tight mini-batches to avoid 3-4x GPU padding waste."""

    def __init__(self, lengths, batch_size, shuffle=True, seed=20261204):
        self.lengths = lengths
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        indices = list(range(len(self.lengths)))
        if self.shuffle:
            rng.shuffle(indices)
            mega = self.batch_size * 32
            batches = []
            for i in range(0, len(indices), mega):
                chunk = sorted(indices[i : i + mega], key=lambda k: self.lengths[k])
                for j in range(0, len(chunk), self.batch_size):
                    batches.append(chunk[j : j + self.batch_size])
            rng.shuffle(batches)
            for b in batches:
                yield b
        else:
            indices.sort(key=lambda k: self.lengths[k])
            for i in range(0, len(indices), self.batch_size):
                yield indices[i : i + self.batch_size]

    def __len__(self):
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size


def make_collate(pad_id):
    import torch  # noqa: PLC0415

    def collate(batch):
        max_s = max(len(x["input_ids"]) for x in batch)
        max_w = max(len(x["word_first"]) for x in batch)
        bsz = len(batch)
        input_ids = torch.full((bsz, max_s), pad_id, dtype=torch.long)
        attn = torch.zeros((bsz, max_s), dtype=torch.long)
        wf = torch.zeros((bsz, max_w), dtype=torch.long)
        wmask = torch.zeros((bsz, max_w), dtype=torch.long)
        pos = torch.full((bsz, max_w), -100, dtype=torch.long)
        bio = torch.full((bsz, max_w), -100, dtype=torch.long)
        head = torch.full((bsz, max_w), -100, dtype=torch.long)
        rel = torch.full((bsz, max_w), -100, dtype=torch.long)
        severed = torch.zeros((bsz, max_w), dtype=torch.bool)
        is_punct = torch.zeros((bsz, max_w), dtype=torch.bool)
        strata = []
        for i, x in enumerate(batch):
            s, w = len(x["input_ids"]), len(x["word_first"])
            input_ids[i, :s] = torch.tensor(x["input_ids"], dtype=torch.long)
            attn[i, :s] = 1
            wf[i, :w] = torch.tensor(x["word_first"], dtype=torch.long)
            wmask[i, :w] = 1
            pos[i, :w] = torch.tensor(x["pos"], dtype=torch.long)
            bio[i, :w] = torch.tensor(x["bio"], dtype=torch.long)
            head[i, :w] = torch.tensor(x["head"], dtype=torch.long)
            rel[i, :w] = torch.tensor(x["rel"], dtype=torch.long)
            severed[i, :w] = torch.tensor(x["severed"], dtype=torch.bool)
            is_punct[i, :w] = torch.tensor(x["is_punct"], dtype=torch.bool)
            strata.append(x["stratum"])
        return {
            "input_ids": input_ids, "attention_mask": attn, "word_first": wf, "word_mask": wmask,
            "pos": pos, "bio": bio, "head": head, "rel": rel,
            "severed": severed, "is_punct": is_punct, "strata": strata,
        }

    return collate


def compute_loss(pos_l, bio_l, arc_l, rel_l, batch):
    import torch.nn.functional as F  # noqa: PLC0415

    loss_pos = F.cross_entropy(pos_l.reshape(-1, pos_l.size(-1)), batch["pos"].reshape(-1), ignore_index=-100)
    loss_bio = F.cross_entropy(bio_l.reshape(-1, bio_l.size(-1)), batch["bio"].reshape(-1), ignore_index=-100)
    loss_arc = F.cross_entropy(arc_l.reshape(-1, arc_l.size(-1)), batch["head"].reshape(-1), ignore_index=-100)
    rel_target = batch["rel"].masked_fill(batch["head"] < 0, -100)
    valid_h = batch["head"].clamp(min=0)
    b_idx = valid_h.new_tensor(range(rel_l.size(0))).unsqueeze(1).expand_as(valid_h)
    w_idx = valid_h.new_tensor(range(rel_l.size(1))).unsqueeze(0).expand_as(valid_h)
    gold_rel_logits = rel_l[b_idx, w_idx, valid_h]
    loss_rel = F.cross_entropy(gold_rel_logits.reshape(-1, rel_l.size(-1)), rel_target.reshape(-1), ignore_index=-100)
    return loss_pos + loss_bio + loss_arc + loss_rel


def evaluate(model, loader, device):
    """Evaluate POS, span BIO-NP F1, and honest UAS/LAS (punct-excluded primary + punct-included, severed = error)."""
    import torch  # noqa: PLC0415

    model.eval()
    stats = collections.defaultdict(lambda: collections.Counter())
    with torch.no_grad():
        for batch in loader:
            dev_b = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}
            pos_l, bio_l, arc_l, rel_l = model(
                dev_b["input_ids"], dev_b["attention_mask"], dev_b["word_first"], dev_b["word_mask"]
            )
            pos_p = pos_l.argmax(-1).cpu()
            bio_p = bio_l.argmax(-1).cpu()
            arc_p_dev = arc_l.argmax(-1)
            arc_p = arc_p_dev.cpu()
            bsz, wlen = arc_p.shape
            b_idx = torch.arange(bsz, device=device).unsqueeze(1).expand(bsz, wlen)
            w_idx = torch.arange(wlen, device=device).unsqueeze(0).expand(bsz, wlen)
            rel_p = rel_l[b_idx, w_idx, arc_p_dev.clamp(min=0)].argmax(-1).cpu()

            for i, st in enumerate(batch["strata"]):
                mask_p = batch["pos"][i] != -100
                mask_b = batch["bio"][i] != -100
                sev = batch["severed"][i]
                nopunct = ~batch["is_punct"][i]
                # Denominator includes severed cross-window gold heads (counted as errors!)
                mask_h_all = (batch["head"][i] != -100) | sev
                mask_h_np = mask_h_all & nopunct

                ok_h_all = (arc_p[i] == batch["head"][i]) & (batch["head"][i] != -100)
                ok_las_all = ok_h_all & (rel_p[i] == batch["rel"][i])
                ok_h_np = ok_h_all & nopunct
                ok_las_np = ok_las_all & nopunct

                gold_bio_seq = batch["bio"][i][mask_b].tolist()
                pred_bio_seq = bio_p[i][mask_b].tolist()
                gold_np = extract_bio_spans(gold_bio_seq, "NP")
                pred_np = extract_bio_spans(pred_bio_seq, "NP")
                np_tp = len(gold_np & pred_np)

                for bucket in ("all", st):
                    c = stats[bucket]
                    c["pos_ok"] += int((pos_p[i][mask_p] == batch["pos"][i][mask_p]).sum())
                    c["pos_n"] += int(mask_p.sum())
                    c["bio_ok"] += int((bio_p[i][mask_b] == batch["bio"][i][mask_b]).sum())
                    c["bio_n"] += int(mask_b.sum())
                    c["np_tp"] += np_tp
                    c["np_pred"] += len(pred_np)
                    c["np_gold"] += len(gold_np)
                    c["uas_ok"] += int(ok_h_np.sum())
                    c["las_ok"] += int(ok_las_np.sum())
                    c["dep_n"] += int(mask_h_np.sum())
                    c["uas_punct_ok"] += int(ok_h_all.sum())
                    c["las_punct_ok"] += int(ok_las_all.sum())
                    c["dep_punct_n"] += int(mask_h_all.sum())
                    c["severed_n"] += int((sev & nopunct).sum())
    out = {}
    for bucket, c in stats.items():
        out[bucket] = {
            "pos": round(100.0 * c["pos_ok"] / max(1, c["pos_n"]), 2),
            "bio_np_f1": round(span_f1(c["np_tp"], c["np_pred"], c["np_gold"]), 2),
            "bio_tok": round(100.0 * c["bio_ok"] / max(1, c["bio_n"]), 2),
            "uas": round(100.0 * c["uas_ok"] / max(1, c["dep_n"]), 2),
            "las": round(100.0 * c["las_ok"] / max(1, c["dep_n"]), 2),
            "uas_with_punct": round(100.0 * c["uas_punct_ok"] / max(1, c["dep_punct_n"]), 2),
            "las_with_punct": round(100.0 * c["las_punct_ok"] / max(1, c["dep_punct_n"]), 2),
            "severed_heads": c["severed_n"],
            "tokens": c["pos_n"],
        }
    return out


def load_jsonl(path, tokenizer, max_subwords):
    items = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            items.extend(encode_claim_windows(json.loads(line), tokenizer, max_subwords=max_subwords))
    return items


def make_loader(items, batch_size, shuffle, collate_fn, num_workers, pin_memory, seed=20261204):
    from torch.utils.data import DataLoader  # noqa: PLC0415

    lengths = [len(x["input_ids"]) for x in items]
    sampler = LengthBucketBatchSampler(lengths, batch_size=batch_size, shuffle=shuffle, seed=seed)
    return DataLoader(items, batch_sampler=sampler, collate_fn=collate_fn,
                      num_workers=num_workers, pin_memory=pin_memory)


def build_optimizer(model, encoder_lr, head_lr, weight_decay=0.01):
    import torch  # noqa: PLC0415

    enc_params, head_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("encoder."):
            enc_params.append(param)
        else:
            head_params.append(param)
    return torch.optim.AdamW(
        [{"params": enc_params, "lr": encoder_lr}, {"params": head_params, "lr": head_lr}],
        weight_decay=weight_decay,
    )


def _atomic_torch_save(obj, path):
    import torch  # noqa: PLC0415

    tmp_path = str(path) + ".tmp"
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)


def run_phase(model, train_loader, dev_loader, epochs, encoder_lr, head_lr, device, bf16, out_path, label,
              resume_path=None, save_every_steps=500):
    import torch  # noqa: PLC0415
    from transformers import get_cosine_schedule_with_warmup  # noqa: PLC0415

    opt = build_optimizer(model, encoder_lr=encoder_lr, head_lr=head_lr)
    total_steps = max(1, len(train_loader) * epochs)
    sched = get_cosine_schedule_with_warmup(opt, int(total_steps * 0.06), total_steps)
    use_amp = bf16 and device.type == "cuda"
    dtype = torch.bfloat16 if use_amp else torch.float32

    start_ep = 1
    best_las = -1.0
    global_step = 0
    if resume_path and os.path.isfile(resume_path):
        ckpt = torch.load(resume_path, map_location=device)
        if ckpt.get("label") == label:
            model.load_state_dict(ckpt["state_dict"])
            opt.load_state_dict(ckpt["opt_state"])
            sched.load_state_dict(ckpt["sched_state"])
            start_ep = int(ckpt.get("epoch", 0)) + 1
            best_las = float(ckpt.get("best_las", -1.0))
            global_step = int(ckpt.get("global_step", 0))
            print(f"[{label}] resumed from {resume_path} at epoch {start_ep}, best_las={best_las}")

    for ep in range(start_ep, epochs + 1):
        model.train()
        total_loss = 0.0
        for step_in_ep, batch in enumerate(train_loader, 1):
            dev_b = {k: v.to(device, non_blocking=(device.type == "cuda")) if hasattr(v, "to") else v
                     for k, v in batch.items()}
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
                pos_l, bio_l, arc_l, rel_l = model(
                    dev_b["input_ids"], dev_b["attention_mask"], dev_b["word_first"], dev_b["word_mask"]
                )
                loss = compute_loss(pos_l, bio_l, arc_l, rel_l, dev_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total_loss += float(loss.item())
            global_step += 1
            if resume_path and save_every_steps > 0 and global_step % save_every_steps == 0:
                _atomic_torch_save({
                    "label": label, "epoch": ep - 1, "global_step": global_step, "best_las": best_las,
                    "state_dict": model.state_dict(), "opt_state": opt.state_dict(), "sched_state": sched.state_dict(),
                }, resume_path)
        metrics = evaluate(model, dev_loader, device)
        all_m = metrics.get("all", {})
        print(f"[{label} ep {ep}/{epochs}] loss={total_loss/max(1,len(train_loader)):.4f} dev={json.dumps(metrics)}")
        if all_m.get("las", 0.0) > best_las:
            best_las = all_m.get("las", 0.0)
            _atomic_torch_save({"state_dict": model.state_dict(), "dev_metrics": metrics, "epoch": ep}, out_path)
        if resume_path:
            _atomic_torch_save({
                "label": label, "epoch": ep, "global_step": global_step, "best_las": best_las,
                "state_dict": model.state_dict(), "opt_state": opt.state_dict(), "sched_state": sched.state_dict(),
            }, resume_path)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def selftest():
    """Verify span BIO-NP F1, >512 segmentation + severed head tracking, backbone guards, and (if torch) Biaffine."""
    b_np, i_np, o_id = schema.BIO_TO_ID["B-NP"], schema.BIO_TO_ID["I-NP"], schema.BIO_TO_ID["O"]
    gold = [b_np, i_np, o_id, b_np, i_np, i_np]
    pred_exact = list(gold)
    pred_partial = [b_np, i_np, o_id, b_np, i_np, o_id]
    g_sp = extract_bio_spans(gold, "NP")
    assert g_sp == {(0, 2), (3, 6)}, g_sp
    assert span_f1(len(g_sp & extract_bio_spans(pred_exact, "NP")), 2, 2) == 100.0
    assert span_f1(len(g_sp & extract_bio_spans(pred_partial, "NP")), 2, 2) == 50.0

    class FakeTokenizer:
        cls_token_id, sep_token_id, pad_token_id, unk_token_id = 0, 2, 1, 3

        def __init__(self, lower=False):
            self.lower = lower

        def encode(self, text, add_special_tokens=False):
            s = text.strip()
            if self.lower:
                s = s.lower()
            return [10 + (ord(ch) % 50) for ch in s[:2]] or [self.unk_token_id]

    class FakeCfg:
        def __init__(self, mtype, layers):
            self.model_type = mtype
            self.num_hidden_layers = layers

    validate_backbone(FakeTokenizer(lower=False), FakeCfg("roberta", 6))
    for bad_tok, bad_cfg in [
        (FakeTokenizer(lower=True), FakeCfg("bert", 6)),
        (FakeTokenizer(lower=False), FakeCfg("bert", 12)),
        (FakeTokenizer(lower=False), FakeCfg("deberta-v2", 6)),
    ]:
        try:
            validate_backbone(bad_tok, bad_cfg)
            raise AssertionError("Expected ValueError for disallowed backbone")
        except ValueError:
            pass

    words = ["1", ".", "An", "apparatus", "comprising", ":"]
    words += ["a", "first", "housing", "with", "walls", ";"]
    words += ["a", "second", "housing", "coupled", "to", "housing", ";"]
    words += ["and", "a", "lid", "covering", "both", "housings", "."]
    n = len(words)
    # Token 22 ("covering" in elem 3, window 1) points across windows to token 9 ("housing" in elem 1, window 0) -> severed=1!
    heads = [4, 1, 4, 0, 4, 4] + [9, 9, 5, 11, 9, 9] + [15, 15, 5, 15, 18, 16, 15] + [22, 22, 5, 9, 25, 23, 4]
    rec = {
        "tokens": words,
        "pos": ["NN"] * n,
        "bio": ["O"] * n,
        "heads": heads,
        "rels": ["dep"] * n,
        "stratum": "long",
    }
    wins = encode_claim_windows(rec, FakeTokenizer(), max_subwords=36)
    assert len(wins) >= 2, len(wins)
    assert sum(sum(1 for p in w["pos"] if p != -100) for w in wins) == n
    assert sum(sum(w["severed"]) for w in wins) >= 1, "Expected cross-window severed head to be recorded"
    for w in wins:
        assert len(w["input_ids"]) <= 36
        for h, r in zip(w["head"], w["rel"]):
            if h == -100:
                assert r == -100, (h, r)

    class DenseTokenizer(FakeTokenizer):
        def encode(self, text, add_special_tokens=False):
            s = text.strip()
            if s.startswith("MEGAFORMULA"):
                return [42] * 40
            return [10 + (i % 40) for i in range(max(1, min(6, len(s))))]

    chem_words = ["1", ".", "A", "compound", "comprising", ":"] + [f"CH{i}OHX" for i in range(12)] + ["MEGAFORMULA", "."]
    chem_rec = {
        "tokens": chem_words, "pos": ["NN"] * len(chem_words), "bio": ["O"] * len(chem_words),
        "heads": [0] + [1] * (len(chem_words) - 1), "rels": ["root"] + ["dep"] * (len(chem_words) - 1), "stratum": "long",
    }
    chem_wins = encode_claim_windows(chem_rec, DenseTokenizer(), max_subwords=36)
    assert len(chem_wins) >= 3
    assert sum(sum(1 for p in w["pos"] if p != -100) for w in chem_wins) == len(chem_words)
    assert all(len(w["input_ids"]) <= 36 for w in chem_wins)

    try:
        import torch  # noqa: PLC0415

        _, Biaffine = build_model_class()
        biaf = Biaffine(16, out_dim=5, bias_x=True, bias_y=True).eval()
        x = torch.randn(2, 7, 16)
        y = torch.randn(2, 7, 16)
        out_2op = biaf(x, y)
        xb = torch.cat([x, torch.ones_like(x[..., :1])], dim=-1)
        yb = torch.cat([y, torch.ones_like(y[..., :1])], dim=-1)
        out_ein = torch.einsum("bxi,oij,byj->boxy", xb, biaf.weight, yb).permute(0, 2, 3, 1)
        assert torch.allclose(out_2op, out_ein, atol=1e-5)
        # Verify factored export projection reconstructs rel_logits identically!
        dep_proj, head_vec = biaf.project_dep_and_head(x, y)
        recon = torch.einsum("bxod,byd->bxyo", dep_proj, head_vec)
        assert torch.allclose(recon, out_2op, atol=1e-5)
        # Verify word_mask eliminates ROOT softmax dilution
        arc_raw = torch.randn(1, 10, 10)
        arc_raw[:, :, 5:] = arc_raw[:, :, 0:1]
        wmask = torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0, 0, 0]], dtype=torch.long)
        arc_masked = arc_raw - (1.0 - wmask.float()).unsqueeze(1) * 1e4
        p_full = torch.softmax(arc_masked[:, :5, :], dim=-1)[:, :, :5]
        p_unpadded = torch.softmax(arc_raw[:, :5, :5], dim=-1)
        assert torch.allclose(p_full, p_unpadded, atol=1e-5)
        torch_status = "ran"
    except ImportError:
        torch_status = "skipped (torch not installed)"

    print(f"train_c2 selftest: ok (torch checks: {torch_status})")


def main():
    ap = argparse.ArgumentParser(description="Train Stage S2 C2 multi-task patent shallow parser.")
    ap.add_argument("--backbone", default=DEFAULT_BACKBONE)
    ap.add_argument("--silver-train")
    ap.add_argument("--silver-dev")
    ap.add_argument("--gold-train")
    ap.add_argument("--gold-dev")
    ap.add_argument("--gold-test")
    ap.add_argument("--init-from", help="Load starting weights from a prior checkpoint (e.g. silver-best.pt)")
    ap.add_argument("--skip-silver", action="store_true", help="Skip silver phase (use with --init-from + --gold-train)")
    ap.add_argument("--resume", action="store_true", help="Resume from <out-dir>/last.pt if present")
    ap.add_argument("--save-every-steps", type=int, default=500, help="Save resumable last.pt every N steps")
    ap.add_argument("--manifest", help="Optional path to c2-data/MANIFEST.json to stamp sha256 into config.json")
    ap.add_argument("--out-dir")
    ap.add_argument("--max-subwords", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--gold-epochs", type=int, default=4)
    ap.add_argument("--encoder-lr", type=float, default=1e-4)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--gold-encoder-lr", type=float, default=3e-5)
    ap.add_argument("--gold-head-lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--allow-uncased", action="store_true")
    ap.add_argument("--allow-deep", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return
    if not args.out_dir:
        ap.error("--out-dir is required unless --selftest is specified")
    if not args.skip_silver and (not args.silver_train or not args.silver_dev):
        ap.error("--silver-train and --silver-dev are required unless --skip-silver is set")
    if args.skip_silver and (not args.gold_train or not args.gold_dev):
        ap.error("--skip-silver requires --gold-train and --gold-dev")

    import torch  # noqa: PLC0415
    from transformers import AutoTokenizer  # noqa: PLC0415

    seed_everything(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    device = select_device(args.device)
    pin_mem = device.type == "cuda"
    # macOS MPS / CPU works best with num_workers=0 to avoid spawn overhead on small gold datasets.
    n_workers = args.num_workers if device.type == "cuda" else 0

    tokenizer = AutoTokenizer.from_pretrained(args.backbone, use_fast=True)
    _, _, pad_id, _ = get_special_ids(tokenizer)
    collate = make_collate(pad_id)

    PatentShallowParser, _ = build_model_class()
    model = PatentShallowParser(backbone_name=args.backbone).to(device)
    validate_backbone(tokenizer, model.encoder.config, allow_uncased=args.allow_uncased, allow_deep=args.allow_deep)
    if args.init_from:
        init_ckpt = torch.load(args.init_from, map_location=device)
        model.load_state_dict(init_ckpt["state_dict"], strict=True)
        print(f"Loaded initial weights from {args.init_from}")

    params = sum(p.numel() for p in model.parameters())
    print(f"Backbone={args.backbone} layers={model.encoder.config.num_hidden_layers} "
          f"params={params:,} device={device} seed={args.seed}")

    # Write tokenizer + config.json FIRST so checkpoints are always exportable even if a later phase crashes!
    meta = {
        "schema_version": schema.SCHEMA_VERSION,
        "backbone": args.backbone,
        "params": params,
        "seed": args.seed,
        "d_arc": 128,
        "d_rel": 64,
        "dropout": 0.15,
        "max_subwords": args.max_subwords,
        "pre_cap_divisor": 3,
        "overlap_tokens": OVERLAP_TOKENS,
        "leading_space_rule": "prefix_space_if_idx_gt_0",
        "data_manifest_sha256": sha256_file(args.manifest) if (args.manifest and os.path.isfile(args.manifest)) else None,
        "encoder_config": model.encoder.config.to_dict(),
        "penn_tags": schema.PENN_TAGS,
        "bio_tags": schema.BIO_TAGS,
        "dep_rels": schema.DEP_RELS,
    }
    tokenizer.save_pretrained(os.path.join(args.out_dir, "tokenizer"))
    cfg_path = os.path.join(args.out_dir, "config.json")
    with open(cfg_path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, sort_keys=True)

    resume_path = os.path.join(args.out_dir, "last.pt") if args.resume else None
    silver_ckpt = os.path.join(args.out_dir, "silver-best.pt")
    best_ckpt = os.path.join(args.out_dir, "best.pt")

    if not args.skip_silver:
        s_train_items = load_jsonl(args.silver_train, tokenizer, args.max_subwords)
        s_dev_items = load_jsonl(args.silver_dev, tokenizer, args.max_subwords)
        s_train = make_loader(s_train_items, args.batch_size, True, collate, n_workers, pin_mem, seed=args.seed)
        s_dev = make_loader(s_dev_items, args.batch_size, False, collate, n_workers, pin_mem, seed=args.seed)
        run_phase(model, s_train, s_dev, args.epochs, args.encoder_lr, args.head_lr, device, args.bf16,
                  silver_ckpt, "silver", resume_path=resume_path, save_every_steps=args.save_every_steps)
        model.load_state_dict(torch.load(silver_ckpt, map_location=device)["state_dict"])

    if args.gold_train and args.gold_dev:
        g_train_items = load_jsonl(args.gold_train, tokenizer, args.max_subwords)
        g_dev_items = load_jsonl(args.gold_dev, tokenizer, args.max_subwords)
        g_bsz = min(16, args.batch_size)
        g_train = make_loader(g_train_items, g_bsz, True, collate, n_workers, pin_mem, seed=args.seed + 100)
        g_dev = make_loader(g_dev_items, g_bsz, False, collate, n_workers, pin_mem, seed=args.seed + 100)
        run_phase(model, g_train, g_dev, args.gold_epochs, args.gold_encoder_lr, args.gold_head_lr, device,
                  args.bf16, best_ckpt, "gold", resume_path=resume_path, save_every_steps=0)
    elif os.path.isfile(silver_ckpt):
        torch.save(torch.load(silver_ckpt, map_location="cpu"), best_ckpt)

    if args.gold_test and os.path.isfile(best_ckpt):
        model.load_state_dict(torch.load(best_ckpt, map_location=device)["state_dict"])
        g_test_items = load_jsonl(args.gold_test, tokenizer, args.max_subwords)
        g_test = make_loader(g_test_items, min(16, args.batch_size), False, collate, n_workers, pin_mem, seed=args.seed)
        meta["gold_test_metrics"] = evaluate(model, g_test, device)
        print("GOLD TEST:", json.dumps(meta["gold_test_metrics"], indent=2))
        with open(cfg_path, "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
