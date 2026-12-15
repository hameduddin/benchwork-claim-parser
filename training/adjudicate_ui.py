#!/usr/bin/env python3
"""tools/c2-parser/adjudicate_ui.py — Simple Confirm/Flip local browser UI for gold claim adjudication (stdlib only).

Reads `<split>_decisions.jsonl` (pre-populated with plain-English first-pass judgements by `adjudicate_first_pass.py`)
and `<split>_parsed.jsonl`, serves a distraction-free Confirm / Flip review page on 127.0.0.1, and atomically writes
every decision straight back to `<split>_decisions.jsonl` (100% compatible with `adjudicate_prep.py apply`).
"""

import argparse
import http.server
import json
import pathlib
import socketserver
import sys
import tempfile
import threading
import urllib.parse
import webbrowser

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import adjudicate_first_pass  # noqa: E402
import schema  # noqa: E402


class AdjudicationStore:
    """Thread-safe loader and atomic JSONL saver for `<split>_decisions.jsonl` + `<split>_parsed.jsonl`."""

    def __init__(self, adjudicate_dir, parsed_dir):
        self.adjudicate_dir = pathlib.Path(adjudicate_dir).resolve()
        self.parsed_dir = pathlib.Path(parsed_dir).resolve() if parsed_dir else None
        self._lock = threading.Lock()
        self._splits = self._discover_splits()
        self._claims_cache = {}
        self._decisions_cache = {}

    def _discover_splits(self):
        found = {}
        for dec_path in sorted(self.adjudicate_dir.glob("*_decisions.jsonl")):
            stem = dec_path.name[: -len("_decisions.jsonl")]
            parsed_path = None
            if self.parsed_dir:
                cand = self.parsed_dir / f"{stem}_parsed.jsonl"
                if cand.is_file():
                    parsed_path = cand
            found[stem] = {"decisions": dec_path, "parsed": parsed_path}
        return found

    def list_splits(self):
        out = []
        order_key = lambda s: (0 if s == "gold_test" else 1 if s == "gold_dev" else 2, s)
        for stem in sorted(self._splits.keys(), key=order_key):
            rows = self._load_decisions(stem)
            high = [r for r in rows if r.get("priority", "high") == "high"]
            reviewed_high = sum(1 for r in high if r.get("status") != "pending")
            reviewed_all = sum(1 for r in rows if r.get("status") != "pending")
            out.append(
                {
                    "id": stem,
                    "items": len(rows),
                    "highItems": len(high),
                    "reviewedHigh": reviewed_high,
                    "reviewedAll": reviewed_all,
                    "claims": len({r["claim_index"] for r in rows}),
                }
            )
        return out

    def _load_decisions(self, split_id):
        if split_id not in self._splits:
            raise KeyError(f"unknown split: {split_id}")
        if split_id not in self._decisions_cache:
            claims_map = self._load_claims(split_id)
            rows = []
            with open(self._splits[split_id]["decisions"], encoding="utf-8") as f:
                for idx, raw in enumerate(f):
                    line = raw.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    if "suggested_pos" not in row:
                        toks = claims_map.get(row["claim_index"], {}).get("tokens", [])
                        sug, alt, reason, prio = adjudicate_first_pass.judge_item(row, toks)
                        row["suggested_pos"] = sug
                        row["alt_pos"] = alt
                        row["suggested_label"] = adjudicate_first_pass.plain_role(sug)
                        row["alt_label"] = adjudicate_first_pass.plain_role(alt)
                        row["suggested_reason"] = reason
                        row["priority"] = prio
                        if row.get("status", "pending") == "pending":
                            row["gold_pos"] = sug
                    row["_row_id"] = idx
                    rows.append(row)
            self._decisions_cache[split_id] = rows
        return self._decisions_cache[split_id]

    def _load_claims(self, split_id):
        if split_id not in self._splits:
            raise KeyError(f"unknown split: {split_id}")
        if split_id not in self._claims_cache:
            parsed_path = self._splits[split_id]["parsed"]
            claims = {}
            if parsed_path and parsed_path.is_file():
                c_idx = 0
                with open(parsed_path, encoding="utf-8") as f:
                    for raw in f:
                        line = raw.strip()
                        if not line:
                            continue
                        rec = json.loads(line)
                        claims[c_idx] = {
                            "claim_index": c_idx,
                            "pat_no": rec.get("pat_no", ""),
                            "claim_no": rec.get("claim_no", 0),
                            "stratum": rec.get("stratum", ""),
                            "tokens": rec.get("tokens", []),
                        }
                        c_idx += 1
            self._claims_cache[split_id] = claims
        return self._claims_cache[split_id]

    def get_split_payload(self, split_id):
        with self._lock:
            rows = self._load_decisions(split_id)
            claims_map = self._load_claims(split_id)
            used_claim_ids = sorted({r["claim_index"] for r in rows})
            claims = []
            for ci in used_claim_ids:
                if ci in claims_map:
                    claims.append(claims_map[ci])
                else:
                    first = next(r for r in rows if r["claim_index"] == ci)
                    claims.append(
                        {
                            "claim_index": ci,
                            "pat_no": first.get("pat_no", ""),
                            "claim_no": first.get("claim_no", 0),
                            "stratum": first.get("stratum", ""),
                            "tokens": [],
                        }
                    )
            return {
                "split": split_id,
                "decisionsPath": str(self._splits[split_id]["decisions"]),
                "parsedPath": str(self._splits[split_id]["parsed"] or ""),
                "pennTags": list(schema.PENN_TAGS),
                "claims": claims,
                "items": rows,
            }

    def update_items(self, split_id, updates):
        if not isinstance(updates, list) or not updates:
            raise ValueError("updates must be a non-empty list")
        with self._lock:
            rows = self._load_decisions(split_id)
            by_id = {r["_row_id"]: r for r in rows}
            validated = []
            for upd in updates:
                rid = upd.get("_row_id")
                if type(rid) is not int or rid not in by_id:
                    raise ValueError(f"invalid _row_id: {rid!r}")
                row = by_id[rid]
                g_pos = upd.get("gold_pos", row["gold_pos"])
                status = upd.get("status", row.get("status", "ok"))
                if not isinstance(g_pos, str) or g_pos not in schema.PENN_TO_ID:
                    raise ValueError(f"unknown gold_pos: {g_pos!r}")
                if status not in ("pending", "ok", "edited", "skip"):
                    raise ValueError(f"invalid status: {status!r}")
                validated.append((row, g_pos, status))

            for row, g_pos, status in validated:
                row["gold_pos"] = g_pos
                row["status"] = status

            self._write_decisions_atomic(split_id, rows)
            return {"ok": True, "updated": len(validated)}

    def _write_decisions_atomic(self, split_id, rows):
        dec_path = self._splits[split_id]["decisions"]
        fd, tmp_name = tempfile.mkstemp(prefix=".adj-ui-", dir=str(dec_path.parent))
        tmp_path = pathlib.Path(tmp_name)
        try:
            with open(fd, "w", encoding="utf-8") as fout:
                for r in rows:
                    clean = {k: v for k, v in r.items() if not k.startswith("_")}
                    fout.write(json.dumps(clean, ensure_ascii=False, sort_keys=True) + "\n")
            tmp_path.replace(dec_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Patent Toolbox — Quick Claim Review</title>
<style>
  :root {
    --bg: #f6f7f9;
    --card: #ffffff;
    --border: #dfe3ea;
    --text: #18212f;
    --muted: #5a6577;
    --accent: #1d5fd6;
    --accent-soft: #eaf2ff;
    --green: #12733a;
    --green-soft: #e6f6ec;
    --amber: #9b5800;
    --amber-soft: #fff4dd;
    --red: #b42318;
    --red-soft: #fdecec;
    --shadow: 0 1px 3px rgba(16, 24, 40, 0.06);
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
  }
  header {
    position: sticky;
    top: 0;
    z-index: 20;
    background: var(--card);
    border-bottom: 1px solid var(--border);
    padding: 12px 20px;
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    align-items: center;
    justify-content: space-between;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 10px;
    font-weight: 700;
    font-size: 15px;
  }
  .badge {
    padding: 3px 9px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
  }
  .badge-save { background: var(--green-soft); color: var(--green); }
  .badge-saving { background: var(--amber-soft); color: var(--amber); }
  .badge-err { background: var(--red-soft); color: var(--red); }
  .controls {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
  }
  select, button {
    font: inherit;
    font-size: 13px;
    border-radius: 8px;
    border: 1px solid var(--border);
    padding: 6px 11px;
    background: var(--card);
    color: var(--text);
  }
  button { cursor: pointer; font-weight: 600; transition: background 0.12s, border-color 0.12s; }
  button:hover:not(:disabled) { background: #f0f3f8; }
  button:disabled { opacity: 0.45; cursor: not-allowed; }
  label.toggle {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 13px;
    color: var(--muted);
    cursor: pointer;
    padding: 0 4px;
  }
  .progress-wrap {
    background: var(--card);
    border-bottom: 1px solid var(--border);
    padding: 9px 20px;
    display: flex;
    align-items: center;
    gap: 14px;
    font-size: 13px;
    color: var(--muted);
  }
  .progress-bar {
    flex: 1;
    max-width: 320px;
    height: 8px;
    background: #e8ecf2;
    border-radius: 999px;
    overflow: hidden;
  }
  .progress-fill {
    height: 100%;
    background: var(--green);
    width: 0%;
    transition: width 0.2s ease;
  }
  main {
    max-width: 980px;
    margin: 18px auto 60px;
    padding: 0 18px;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    box-shadow: var(--shadow);
    overflow: hidden;
  }
  .card-head {
    padding: 11px 16px;
    border-bottom: 1px solid var(--border);
    background: #fafbfd;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
  }
  .claim-title { font-weight: 700; font-size: 14px; }
  .claim-body {
    padding: 15px 18px;
    font-size: 15px;
    line-height: 1.85;
    max-height: 240px;
    overflow-y: auto;
  }
  .tok-hit {
    padding: 2px 6px;
    border-radius: 6px;
    cursor: pointer;
    font-weight: 700;
    border: 1.5px solid transparent;
  }
  .tok-pending { background: var(--amber-soft); color: #7a4400; border-color: #f3ce82; }
  .tok-confirmed { background: var(--green-soft); color: var(--green); border-color: #a9d9bc; }
  .tok-flipped { background: var(--accent-soft); color: var(--accent); border-color: #9ec0f8; }
  .tok-active { outline: 2.5px solid var(--accent); outline-offset: 1px; }

  .item-row {
    padding: 15px 18px;
    border-top: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .item-row:first-child { border-top: none; }
  .item-row.active { background: #f3f7ff; }
  .item-row.done { background: #fbfefc; }
  .item-header {
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
  }
  .item-check {
    width: 19px;
    height: 19px;
    accent-color: var(--green);
    cursor: pointer;
  }
  .word-big { font-size: 17px; font-weight: 700; }
  .snippet { font-size: 14px; color: var(--muted); }
  .snippet strong {
    color: var(--text);
    background: var(--amber-soft);
    padding: 1px 5px;
    border-radius: 4px;
  }
  .proposal-box {
    margin-left: 29px;
    padding: 10px 14px;
    border-radius: 10px;
    background: #f8fafd;
    border: 1px solid #e3e8f0;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
  }
  .proposal-text { font-size: 14px; }
  .proposal-call {
    display: inline-block;
    font-weight: 700;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 13px;
    margin-left: 4px;
  }
  .call-noun { background: #e8f0fe; color: #1648a6; }
  .call-verb { background: #fdeee8; color: #b54708; }
  .call-other { background: #edf1f7; color: #3a4556; }
  .reason { font-size: 12.5px; color: var(--muted); margin-top: 3px; }
  .action-btns {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
  }
  .btn-yes {
    padding: 8px 16px;
    font-size: 14px;
    background: var(--green-soft);
    color: var(--green);
    border: 1.5px solid #9fd4b5;
  }
  .btn-yes:hover { background: #d6f0e1; }
  .btn-yes.chosen {
    background: var(--green);
    color: #fff;
    border-color: var(--green);
  }
  .btn-no {
    padding: 8px 15px;
    font-size: 14px;
    background: #fff;
    color: var(--text);
    border: 1.5px solid #cfd6e3;
  }
  .btn-no:hover { background: #f2f5fa; }
  .btn-no.chosen {
    background: var(--accent);
    color: #fff;
    border-color: var(--accent);
  }
  .bulk-row {
    margin-left: 29px;
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
    font-size: 12.5px;
    color: var(--muted);
  }
  .bulk-btn {
    font-size: 12px;
    padding: 4px 10px;
    background: #f2f6fd;
    color: #1749a6;
    border-color: #c8daf8;
  }
  .tech-tag {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 11.5px;
    padding: 1px 5px;
    border-radius: 4px;
    background: rgba(0, 0, 0, 0.06);
    margin-left: 4px;
  }
  .kbd {
    display: inline-block;
    font-size: 11px;
    font-weight: 700;
    padding: 1px 5px;
    border-radius: 4px;
    background: rgba(0, 0, 0, 0.07);
    margin-right: 4px;
  }
  .footer-hint {
    font-size: 12.5px;
    color: var(--muted);
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 10px;
    padding: 0 4px;
  }
  .empty { padding: 48px 24px; text-align: center; color: var(--muted); }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span>Quick Claim Review</span>
    <span id="saveBadge" class="badge badge-save">Saved ✓</span>
  </div>
  <div class="controls">
    <select id="splitSelect"></select>
    <select id="statusFilter">
      <option value="all">All items</option>
      <option value="pending">Needs review only</option>
      <option value="reviewed">Reviewed only</option>
    </select>
    <label class="toggle" title="Hide minor style-only non-verb differences">
      <input type="checkbox" id="highOnly" checked> Important only (Verb vs Noun)
    </label>
    <label class="toggle" title="Show Penn Treebank codes like NN / VBG / VBZ">
      <input type="checkbox" id="showTech"> Show technical tags
    </label>
    <button id="undoBtn" disabled>Undo</button>
  </div>
</header>

<div class="progress-wrap">
  <strong id="progressText">Loading…</strong>
  <div class="progress-bar"><div id="progressFill" class="progress-fill"></div></div>
  <span id="flipText"></span>
  <span style="margin-left:auto;" id="navCount"></span>
</div>

<main id="app"><div class="card empty">Loading claims…</div></main>

<script>
const state = {
  splits: [],
  splitId: null,
  data: null,
  claimOrder: [],
  claimCursor: 0,
  activeRowId: null,
  statusFilter: 'all',
  highOnly: true,
  showTech: false,
  undoStack: [],
  saving: 0,
};

function setSaveBadge(mode, text) {
  const el = document.getElementById('saveBadge');
  el.className = 'badge ' + (mode === 'saving' ? 'badge-saving' : mode === 'err' ? 'badge-err' : 'badge-save');
  el.textContent = text;
}

async function api(path, opts) {
  const r = await fetch(path, opts);
  const body = await r.json();
  if (!r.ok) throw new Error(body.error || ('HTTP ' + r.status));
  return body;
}

function escapeHtml(s) {
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}

function formatSnippet(ctx) {
  return escapeHtml(ctx).replace(/\*\*\[(.*?)\]\*\*/g, '<strong>$1</strong>');
}

function callClass(tag) {
  if (!tag) return 'call-other';
  if (tag.startsWith('VB')) return 'call-verb';
  if (tag.startsWith('NN') || tag.startsWith('JJ')) return 'call-noun';
  return 'call-other';
}

function shortRole(tag) {
  if (!tag) return 'Other';
  if (tag.startsWith('VB')) return 'Action / Verb';
  if (tag.startsWith('NN') || tag.startsWith('JJ')) return 'Part of noun phrase';
  if (tag.startsWith('RB')) return 'Adverb';
  if (tag === 'IN' || tag === 'TO') return 'Preposition';
  return tag;
}

function itemMatches(item) {
  if (state.highOnly && item.priority !== 'high') return false;
  if (state.statusFilter === 'pending' && item.status !== 'pending') return false;
  if (state.statusFilter === 'reviewed' && item.status === 'pending') return false;
  return true;
}

function matchingPendingPeers(item) {
  const sig = `${item.token.toLowerCase()}|${item.suggested_pos}|${item.alt_pos}`;
  return state.data.items.filter(other =>
    other.status === 'pending' &&
    other._row_id !== item._row_id &&
    (!state.highOnly || other.priority === 'high') &&
    `${other.token.toLowerCase()}|${other.suggested_pos}|${other.alt_pos}` === sig
  );
}

async function init() {
  const meta = await api('/api/splits');
  state.splits = meta.splits;
  const sel = document.getElementById('splitSelect');
  sel.innerHTML = '';
  for (const s of state.splits) {
    const opt = document.createElement('option');
    opt.value = s.id;
    opt.textContent = `${s.id} (${s.reviewedHigh}/${s.highItems} important reviewed)`;
    sel.appendChild(opt);
  }
  sel.onchange = () => loadSplit(sel.value);
  document.getElementById('statusFilter').onchange = (e) => { state.statusFilter = e.target.value; rebuildView(true); };
  document.getElementById('highOnly').onchange = (e) => { state.highOnly = e.target.checked; rebuildView(true); };
  document.getElementById('showTech').onchange = (e) => { state.showTech = e.target.checked; rebuildView(false); };
  document.getElementById('undoBtn').onclick = doUndo;
  if (state.splits.length) await loadSplit(state.splits[0].id);
}

async function loadSplit(splitId) {
  state.splitId = splitId;
  state.undoStack = [];
  document.getElementById('undoBtn').disabled = true;
  state.data = await api('/api/split?id=' + encodeURIComponent(splitId));
  rebuildView(true);
}

function rebuildView(resetCursor) {
  if (!state.data) return;
  const matched = state.data.items.filter(itemMatches);
  const byClaim = new Map();
  for (const it of matched) {
    if (!byClaim.has(it.claim_index)) byClaim.set(it.claim_index, []);
    byClaim.get(it.claim_index).push(it);
  }
  const prevClaimId = state.claimOrder[state.claimCursor];
  state.claimOrder = Array.from(byClaim.keys()).sort((a, b) => a - b);
  if (resetCursor) {
    state.claimCursor = 0;
  } else if (prevClaimId !== undefined) {
    const idx = state.claimOrder.indexOf(prevClaimId);
    state.claimCursor = idx >= 0 ? idx : Math.min(state.claimCursor, Math.max(0, state.claimOrder.length - 1));
  }
  const curItems = state.claimOrder.length ? byClaim.get(state.claimOrder[state.claimCursor]) : [];
  if (!curItems.some(x => x._row_id === state.activeRowId)) {
    const firstPending = curItems.find(x => x.status === 'pending');
    state.activeRowId = firstPending ? firstPending._row_id : (curItems[0] ? curItems[0]._row_id : null);
  }
  render(byClaim);
}

function updateProgress() {
  const scope = state.highOnly ? state.data.items.filter(i => i.priority === 'high') : state.data.items;
  const total = scope.length;
  const reviewed = scope.filter(i => i.status !== 'pending').length;
  const flipped = scope.filter(i => i.status !== 'pending' && i.gold_pos !== i.suggested_pos).length;
  const pct = total ? Math.round((reviewed / total) * 100) : 0;
  const label = state.highOnly ? 'Important items reviewed' : 'All items reviewed';
  document.getElementById('progressText').textContent = `${label}: ${reviewed} / ${total} (${pct}%)`;
  document.getElementById('progressFill').style.width = pct + '%';
  document.getElementById('flipText').textContent = `Flipped from my call: ${flipped}`;
}

function renderClaimText(claim, itemsShown) {
  if (!claim.tokens || !claim.tokens.length) return '';
  const byTok = new Map();
  for (const it of itemsShown) byTok.set(it.tok_index, it);
  const noSpaceBefore = new Set(['.', ',', ';', ':', ')', ']', '%', "'s"]);
  const noSpaceAfter = new Set(['(', '[']);
  let html = '';
  for (let i = 0; i < claim.tokens.length; i++) {
    const tok = claim.tokens[i];
    const prev = i > 0 ? claim.tokens[i - 1] : '';
    if (i > 0 && !noSpaceBefore.has(tok) && !noSpaceAfter.has(prev)) html += ' ';
    const hit = byTok.get(i + 1);
    if (hit) {
      const flipped = hit.status !== 'pending' && hit.gold_pos !== hit.suggested_pos;
      const cls = [
        'tok-hit',
        hit.status === 'pending' ? 'tok-pending' : (flipped ? 'tok-flipped' : 'tok-confirmed'),
        hit._row_id === state.activeRowId ? 'tok-active' : '',
      ].join(' ');
      html += `<span class="${cls}" data-rowid="${hit._row_id}">${escapeHtml(tok)}</span>`;
    } else {
      html += escapeHtml(tok);
    }
  }
  return html;
}

function render(byClaim) {
  updateProgress();
  const main = document.getElementById('app');
  if (!state.claimOrder.length) {
    document.getElementById('navCount').textContent = 'All done!';
    main.innerHTML = `<div class="card empty"><h3>Nothing left in this filter ✓</h3><p>Everything is saved to disk. Just tell Antigravity <strong>"done"</strong> whenever you're ready to fine-tune.</p></div>`;
    return;
  }

  const claimId = state.claimOrder[state.claimCursor];
  const claim = state.data.claims.find(c => c.claim_index === claimId);
  const items = byClaim.get(claimId) || [];
  const pendingHere = items.filter(x => x.status === 'pending').length;

  document.getElementById('navCount').textContent = `Claim ${state.claimCursor + 1} of ${state.claimOrder.length}`;

  const claimOptions = state.claimOrder.map((cid, idx) => {
    const c = state.data.claims.find(x => x.claim_index === cid);
    const ci = byClaim.get(cid) || [];
    const p = ci.filter(x => x.status === 'pending').length;
    return `<option value="${idx}" ${idx === state.claimCursor ? 'selected' : ''}>${p === 0 ? '✓ ' : `(${p}) `}US${c.pat_no} · Claim ${c.claim_no}</option>`;
  }).join('');

  const rowsHtml = items.map(item => {
    const active = item._row_id === state.activeRowId;
    const done = item.status !== 'pending';
    const confirmedMine = done && item.gold_pos === item.suggested_pos;
    const flippedMine = done && item.gold_pos !== item.suggested_pos;
    const peers = matchingPendingPeers(item);

    const sugRole = shortRole(item.suggested_pos);
    const altRole = shortRole(item.alt_pos);
    const flipBtnText = altRole !== sugRole ? `Flip to ${altRole}` : `Flip to ${item.alt_pos}`;
    const techSug = state.showTech ? `<span class="tech-tag">${escapeHtml(item.suggested_pos)}</span>` : '';
    const techAlt = state.showTech ? `<span class="tech-tag">${escapeHtml(item.alt_pos)}</span>` : '';
    const techVotes = state.showTech ? `<div class="reason">Taggers: PT=${escapeHtml(item.pttagger_pos)} · Stanza=${escapeHtml(item.stanza_pos)} · spaCy=${escapeHtml(item.spacy_pos)} · gold=${escapeHtml(item.gold_pos)}</div>` : '';

    const customSelect = state.showTech ? `
      <select data-act="custom" data-rowid="${item._row_id}">
        <option value="">Custom tag…</option>
        ${state.data.pennTags.map(t => `<option value="${t}" ${t === item.gold_pos ? 'selected' : ''}>${t}</option>`).join('')}
      </select>` : '';

    const bulkHtml = peers.length > 0 ? `
      <div class="bulk-row">
        <span>Same word appears in <strong>${peers.length}</strong> more item${peers.length > 1 ? 's' : ''}:</span>
        <button class="bulk-btn" data-act="bulk-yes" data-rowid="${item._row_id}">✓ Confirm all ${peers.length + 1} "${escapeHtml(item.token)}"</button>
        <button class="bulk-btn" data-act="bulk-no" data-rowid="${item._row_id}">✗ Flip all ${peers.length + 1}</button>
      </div>` : '';

    return `
      <div class="item-row ${active ? 'active' : ''} ${done ? 'done' : ''}" data-rowid="${item._row_id}">
        <div class="item-header">
          <input class="item-check" type="checkbox" ${done ? 'checked' : ''} data-act="toggle" data-rowid="${item._row_id}" title="Mark reviewed">
          <span class="word-big">${escapeHtml(item.token)}</span>
          <span class="snippet">${formatSnippet(item.context)}</span>
        </div>
        <div class="proposal-box">
          <div class="proposal-text">
            My call:
            <span class="proposal-call ${callClass(item.suggested_pos)}">${escapeHtml(sugRole)}${techSug}</span>
            <div class="reason">${escapeHtml(item.suggested_reason || '')}</div>
            ${techVotes}
          </div>
          <div class="action-btns">
            <button class="btn-yes ${confirmedMine ? 'chosen' : ''}" data-act="yes" data-rowid="${item._row_id}">
              <span class="kbd">Y</span>✓ Confirm
            </button>
            <button class="btn-no ${flippedMine ? 'chosen' : ''}" data-act="no" data-rowid="${item._row_id}">
              <span class="kbd">N</span>✗ ${escapeHtml(flipBtnText)}${techAlt}
            </button>
            ${customSelect}
          </div>
        </div>
        ${bulkHtml}
      </div>`;
  }).join('');

  main.innerHTML = `
    <div class="card">
      <div class="card-head">
        <span class="claim-title">US${escapeHtml(claim.pat_no)} · Claim ${claim.claim_no}</span>
        <div class="controls">
          <button id="prevClaimBtn" ${state.claimCursor === 0 ? 'disabled' : ''}>← Prev</button>
          <select id="claimJump">${claimOptions}</select>
          <button id="nextClaimBtn" ${state.claimCursor >= state.claimOrder.length - 1 ? 'disabled' : ''}>Next →</button>
          <button id="confirmClaimBtn" class="btn-yes" style="padding:6px 12px;font-size:13px;" ${pendingHere === 0 ? 'disabled' : ''}>✓ Confirm all ${pendingHere} in claim</button>
        </div>
      </div>
      <div class="claim-body" id="claimBody">${renderClaimText(claim, items)}</div>
    </div>

    <div class="card">
      <div id="itemsList">${rowsHtml}</div>
    </div>

    <div class="footer-hint">
      <div><strong>Keys:</strong> <span class="kbd">Y</span> or <span class="kbd">Enter</span> Confirm · <span class="kbd">N</span> Flip · <span class="kbd">↑</span>/<span class="kbd">↓</span> Item · <span class="kbd">←</span>/<span class="kbd">→</span> Claim · <span class="kbd">U</span> Undo</div>
      <div>Every click auto-saves to disk. Say <strong>"done"</strong> in chat whenever finished.</div>
    </div>
  `;

  document.getElementById('prevClaimBtn').onclick = () => moveClaim(-1);
  document.getElementById('nextClaimBtn').onclick = () => moveClaim(1);
  document.getElementById('claimJump').onchange = (e) => { state.claimCursor = Number(e.target.value); state.activeRowId = null; rebuildView(false); };
  document.getElementById('confirmClaimBtn').onclick = () => confirmAllInClaim(items);

  document.getElementById('claimBody').onclick = (e) => {
    const hit = e.target.closest('.tok-hit');
    if (!hit) return;
    state.activeRowId = Number(hit.dataset.rowid);
    rebuildView(false);
    const rowEl = document.querySelector(`.item-row[data-rowid="${state.activeRowId}"]`);
    if (rowEl) rowEl.scrollIntoView({ behavior: 'smooth', block: 'center' });
  };

  const listEl = document.getElementById('itemsList');
  listEl.onclick = (e) => {
    const rowEl = e.target.closest('.item-row');
    if (rowEl && !e.target.closest('[data-act]')) {
      state.activeRowId = Number(rowEl.dataset.rowid);
      rebuildView(false);
      return;
    }
    const btn = e.target.closest('[data-act]');
    if (!btn) return;
    const item = state.data.items.find(x => x._row_id === Number(btn.dataset.rowid));
    if (!item) return;
    const act = btn.dataset.act;
    if (act === 'yes') applyDecision([item], item.suggested_pos, true);
    else if (act === 'no') applyDecision([item], item.alt_pos, true);
    else if (act === 'bulk-yes') applyDecision([item, ...matchingPendingPeers(item)], item.suggested_pos, true);
    else if (act === 'bulk-no') applyDecision([item, ...matchingPendingPeers(item)], item.alt_pos, true);
    else if (act === 'toggle') {
      const st = btn.checked ? (item.gold_pos !== item.current_pos ? 'edited' : 'ok') : 'pending';
      commitUpdates([{ _row_id: item._row_id, gold_pos: item.gold_pos, status: st }], false);
    }
  };
  listEl.onchange = (e) => {
    const sel = e.target.closest('select[data-act="custom"]');
    if (!sel || !sel.value) return;
    const item = state.data.items.find(x => x._row_id === Number(sel.dataset.rowid));
    if (item) applyDecision([item], sel.value, true);
  };
}

function moveClaim(delta) {
  const next = state.claimCursor + delta;
  if (next < 0 || next >= state.claimOrder.length) return;
  state.claimCursor = next;
  state.activeRowId = null;
  rebuildView(false);
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

function confirmAllInClaim(items) {
  const pending = items.filter(x => x.status === 'pending');
  if (!pending.length) return;
  const upds = pending.map(x => ({
    _row_id: x._row_id,
    gold_pos: x.suggested_pos,
    status: x.suggested_pos !== x.current_pos ? 'edited' : 'ok',
  }));
  commitUpdates(upds, false).then(() => {
    if (state.claimCursor < state.claimOrder.length - 1) moveClaim(1);
  });
}

function applyDecision(items, tag, advance) {
  const upds = items.map(x => ({
    _row_id: x._row_id,
    gold_pos: tag,
    status: tag !== x.current_pos ? 'edited' : 'ok',
  }));
  commitUpdates(upds, advance);
}

async function commitUpdates(upds, advance, isUndo = false) {
  const snapshots = upds.map(u => {
    const row = state.data.items.find(x => x._row_id === u._row_id);
    return { _row_id: row._row_id, gold_pos: row.gold_pos, status: row.status };
  });
  if (!isUndo) {
    state.undoStack.push(snapshots);
    if (state.undoStack.length > 50) state.undoStack.shift();
    document.getElementById('undoBtn').disabled = false;
  }
  for (const u of upds) {
    const row = state.data.items.find(x => x._row_id === u._row_id);
    if (row) { row.gold_pos = u.gold_pos; row.status = u.status; }
  }
  if (advance) advanceFocus();
  rebuildView(false);

  state.saving += 1;
  setSaveBadge('saving', 'Saving…');
  try {
    await api('/api/update', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ split: state.splitId, updates: upds }),
    });
    state.saving -= 1;
    if (state.saving === 0) setSaveBadge('ok', 'Saved ✓');
  } catch (err) {
    state.saving -= 1;
    setSaveBadge('err', 'Save error: ' + err.message);
  }
}

function advanceFocus() {
  const curClaimId = state.claimOrder[state.claimCursor];
  const claimItems = state.data.items.filter(x => x.claim_index === curClaimId && itemMatches(x));
  const curIdx = claimItems.findIndex(x => x._row_id === state.activeRowId);
  for (let i = curIdx + 1; i < claimItems.length; i++) {
    if (claimItems[i].status === 'pending') { state.activeRowId = claimItems[i]._row_id; return; }
  }
  const anyPending = claimItems.find(x => x.status === 'pending');
  if (anyPending) { state.activeRowId = anyPending._row_id; return; }
  if (state.claimCursor < state.claimOrder.length - 1) { state.claimCursor += 1; state.activeRowId = null; }
}

function doUndo() {
  const prev = state.undoStack.pop();
  document.getElementById('undoBtn').disabled = state.undoStack.length === 0;
  if (prev) commitUpdates(prev, false, true);
}

document.addEventListener('keydown', (e) => {
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
  const k = e.key.toLowerCase();
  if (k === 'arrowleft' || k === '[') { e.preventDefault(); moveClaim(-1); return; }
  if (k === 'arrowright' || k === ']') { e.preventDefault(); moveClaim(1); return; }
  if (k === 'u') { e.preventDefault(); doUndo(); return; }
  const active = state.data && state.data.items.find(x => x._row_id === state.activeRowId);
  if (!active) return;

  const curClaimId = state.claimOrder[state.claimCursor];
  const claimItems = state.data.items.filter(x => x.claim_index === curClaimId && itemMatches(x));
  const curIdx = claimItems.findIndex(x => x._row_id === state.activeRowId);

  if (k === 'arrowdown' || k === 'j') {
    e.preventDefault();
    if (curIdx + 1 < claimItems.length) { state.activeRowId = claimItems[curIdx + 1]._row_id; rebuildView(false); }
  } else if (k === 'arrowup' || k === 'k') {
    e.preventDefault();
    if (curIdx > 0) { state.activeRowId = claimItems[curIdx - 1]._row_id; rebuildView(false); }
  } else if (k === 'y' || e.key === 'Enter') {
    e.preventDefault();
    applyDecision([active], active.suggested_pos, true);
  } else if (k === 'n' || k === 'f') {
    e.preventDefault();
    applyDecision([active], active.alt_pos, true);
  }
});

init();
</script>
</body>
</html>
"""


def make_handler(store):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _send_json(self, code, obj):
            data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return
            if parsed.path == "/api/splits":
                self._send_json(200, {"splits": store.list_splits()})
                return
            if parsed.path == "/api/split":
                qs = urllib.parse.parse_qs(parsed.query)
                split_id = (qs.get("id") or [""])[0]
                try:
                    self._send_json(200, store.get_split_payload(split_id))
                except KeyError as e:
                    self._send_json(404, {"error": str(e)})
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self):
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path != "/api/update":
                self._send_json(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 5_000_000:
                    raise ValueError("invalid Content-Length")
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                res = store.update_items(payload.get("split", ""), payload.get("updates", []))
                self._send_json(200, res)
            except (ValueError, KeyError, json.JSONDecodeError) as e:
                self._send_json(400, {"error": str(e)})

    return Handler


class ReusableTCPServer(socketserver.TCPServer):
    allow_reuse_address = True


def selftest():
    import shutil
    import adjudicate_prep

    tmp = pathlib.Path(tempfile.mkdtemp(prefix="c2-adj-ui-selftest-"))
    try:
        parsed_dir = tmp / "parsed"
        adj_dir = tmp / "adjudicate"
        parsed_dir.mkdir()
        adj_dir.mkdir()
        parsed_file = parsed_dir / "gold_test_parsed.jsonl"
        rec = {
            "schema_version": schema.SCHEMA_VERSION,
            "pat_no": "12345678",
            "claim_no": 1,
            "stratum": "short",
            "tokens": ["1", ".", "A", "housing", "wherein", "said", "sensor", "detects", "motion", "."],
            "pos": ["CD", ".", "DT", "NN", "WRB", "DT", "NN", "NNS", "NN", "."],
            "bio": ["O", "O", "B-NP", "I-NP", "O", "B-NP", "I-NP", "B-VP", "B-NP", "O"],
            "heads": [4, 1, 4, 0, 8, 7, 8, 4, 8, 4],
            "rels": ["nummod", "punct", "det", "root", "advmod", "det", "nsubj", "relcl", "obj", "punct"],
            "pttagger_pos": ["CD", ".", "DT", "NN", "WRB", "DT", "NN", "NNS", "NN", "."],
            "stanza_xpos": ["CD", ".", "DT", "NN", "IN", "VBN", "NN", "VBZ", "NN", "."],
            "spacy_pos": ["CD", ".", "DT", "NN", "IN", "VBD", "NN", "VBZ", "NN", "."],
        }
        parsed_file.write_text(json.dumps(rec) + "\n", encoding="utf-8")
        adjudicate_prep.prepare_packet(parsed_file, adj_dir)
        adjudicate_first_pass.process_split(adj_dir / "gold_test_decisions.jsonl", parsed_file)

        store = AdjudicationStore(adj_dir, parsed_dir)
        payload = store.get_split_payload("gold_test")
        item = payload["items"][0]
        assert item["suggested_pos"] == "VBZ" and item["priority"] == "high", item

        store.update_items("gold_test", [{"_row_id": 0, "gold_pos": "VBZ", "status": "edited"}])
        out_adj = tmp / "gold_test_adjudicated.jsonl"
        applied = adjudicate_prep.apply_decisions(parsed_file, adj_dir / "gold_test_decisions.jsonl", out_adj)
        assert applied["posEdits"] == 1, applied
        print("adjudicate_ui selftest: ok")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description="Simple Confirm/Flip local browser UI for C2 gold adjudication.")
    ap.add_argument("--adjudicate-dir", default="/Users/ismail/Developer/np-experiments/c2-data/adjudicate")
    ap.add_argument("--parsed-dir", default="/Users/ismail/Developer/np-experiments/c2-data/parsed")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return

    store = AdjudicationStore(args.adjudicate_dir, args.parsed_dir)
    splits = store.list_splits()
    if not splits:
        raise SystemExit(f"No *_decisions.jsonl files found in {args.adjudicate_dir}")

    server = ReusableTCPServer((args.host, args.port), make_handler(store))
    url = f"http://{args.host}:{args.port}/"
    print(f"Quick Claim Review UI ready at {url}")
    print(f"Loaded splits: {', '.join(s['id'] + ' (' + str(s['highItems']) + ' important / ' + str(s['items']) + ' total)' for s in splits)}")
    if not args.no_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
