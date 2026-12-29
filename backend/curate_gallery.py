"""
Local Visual Gallery Tool for Curating Stage 2 `house_rat` vs `brown_rat`.

Shows ONLY unique original crops (`*_u*.jpg` in train, `*_val_*.jpg` in val) so you
can visually drop ambiguous brown-morph face closeups or swap mislabeled rats.
Rejected images are moved safely to `backend/stage2_dataset_curated_trash/` with
one-click Undo, and "Re-balance Train Splits" wipes stale `*_a*.jpg` copies and
re-balances all 4 train classes cleanly before retraining YOLO v11 + BioCLIP.

Run:
  python curate_gallery.py
Then open:
  http://127.0.0.1:5055
"""

import os
import random
import re
from pathlib import Path
import shutil
from typing import Any

from flask import Flask, Response, jsonify, request, send_file
from PIL import Image, ImageEnhance, ImageOps

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

BASE_DIR = Path(__file__).resolve().parent
STAGE2_DIR = BASE_DIR / "stage2_dataset"
TRASH_DIR = BASE_DIR / "stage2_dataset_curated_trash"
MODELS_DIR = BASE_DIR / "models"

TARGET_SPECIES = ("house_rat", "brown_rat")
ALL_CLASSES = ("bandicoot_rat", "brown_rat", "house_rat", "not_rat")
_AUG_RE = re.compile(r"_a\d+\.")
_UNIQ_RE = re.compile(r"_u\d+\.")
_IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

app = Flask(__name__)
UNDO_STACK: list[dict[str, str]] = []
CONFUSION_CACHE: dict[tuple[str, str, str], dict[str, Any]] = {}


def list_unique_names(folder: Path) -> list[str]:
    if not folder.is_dir():
        return []
    files = [p.name for p in sorted(folder.iterdir()) if p.is_file() and p.suffix.lower() in _IMG_EXTS]
    u_files = [f for f in files if _UNIQ_RE.search(f)]
    if u_files:
        return u_files
    return [f for f in files if not _AUG_RE.search(f)]


def resolve_safe_image(split: str, species: str, filename: str) -> Path | None:
    if split not in ("train", "val") or species not in ALL_CLASSES:
        return None
    if "/" in filename or "\\" in filename or ".." in filename:
        return None
    candidate = (STAGE2_DIR / split / species / filename).resolve()
    parent = (STAGE2_DIR / split / species).resolve()
    if candidate.parent != parent or not candidate.is_file():
        return None
    return candidate


def _counts_summary() -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for sp in ALL_CLASSES:
        tr_uniq = len(list_unique_names(STAGE2_DIR / "train" / sp))
        va_cnt = len(list_unique_names(STAGE2_DIR / "val" / sp))
        trash_cnt = 0
        for s in ("train", "val"):
            tdir = TRASH_DIR / s / sp
            if tdir.is_dir():
                trash_cnt += sum(1 for p in tdir.iterdir() if p.is_file() and p.suffix.lower() in _IMG_EXTS)
        out[sp] = {"train": tr_uniq, "val": va_cnt, "dropped": trash_cnt}
    return out


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Stage 2 Visual Curator — House Rat vs Brown Rat</title>
<style>
  :root { color-scheme: dark; --bg: #0f172a; --card: #1e293b; --border: #334155; --text: #f8fafc; --muted: #94a3b8; }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); }
  header {
    position: sticky; top: 0; z-index: 20; background: rgba(15, 23, 42, 0.96);
    backdrop-filter: blur(8px); border-bottom: 1px solid var(--border); padding: 12px 20px;
  }
  .row { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; }
  .tabs, .actions { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  button, select {
    background: var(--card); color: var(--text); border: 1px solid var(--border);
    padding: 7px 12px; border-radius: 8px; cursor: pointer; font-size: 13px; font-weight: 600;
  }
  button:hover { border-color: #60a5fa; }
  button.active { background: #2563eb; border-color: #3b82f6; }
  button.primary { background: #059669; border-color: #10b981; }
  button.warn { background: #b45309; border-color: #f59e0b; }
  .guide {
    margin-top: 8px; padding: 8px 12px; background: #172554; border: 1px solid #1d4ed8;
    border-radius: 8px; font-size: 12.5px; line-height: 1.45; color: #dbeafe;
  }
  .stats { font-size: 12.5px; color: var(--muted); margin-top: 6px; }
  main { padding: 16px 20px 60px; max-width: 1500px; margin: 0 auto; }
  .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(230px, 1fr)); gap: 14px; }
  .card {
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    overflow: hidden; display: flex; flex-direction: column; transition: outline 0.1s, transform 0.1s;
  }
  .card.selected {
    outline: 3px solid #38bdf8; box-shadow: 0 0 0 4px rgba(56, 189, 248, 0.25);
  }
  .card img { width: 100%; height: 210px; object-fit: contain; background: #020617; display: block; cursor: pointer; }
  .meta { padding: 8px 10px 2px; display: flex; justify-content: space-between; align-items: center; font-size: 11.5px; color: var(--muted); gap: 6px; }
  .conf-line { padding: 0 10px 4px; font-size: 11px; font-weight: 600; }
  .conf-high { color: #fca5a5; }
  .conf-mid { color: #fcd34d; }
  .conf-ok { color: #86efac; }
  .badge { padding: 2px 6px; border-radius: 4px; font-weight: 700; text-transform: uppercase; font-size: 10px; }
  .badge.train { background: #1e3a8a; color: #93c5fd; }
  .badge.val { background: #581c87; color: #e9d5ff; }
  .btns { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; padding: 8px 10px 10px; }
  .btn-drop { background: #7f1d1d; border-color: #dc2626; }
  .btn-drop:hover { background: #991b1b; }
  .btn-swap { background: #1e293b; border-color: #475569; }
  .pager { display: flex; justify-content: center; gap: 12px; margin-top: 22px; align-items: center; }
  .toast {
    position: fixed; bottom: 18px; right: 18px; background: #0f172a; border: 1px solid #38bdf8;
    padding: 10px 14px; border-radius: 8px; font-size: 13px; display: none; z-index: 30;
  }
</style>
</head>
<body>
<header>
  <div class="row">
    <div class="tabs">
      <button id="tab-house_rat" class="active" onclick="setSpecies('house_rat')">House Rat</button>
      <button id="tab-brown_rat" onclick="setSpecies('brown_rat')">Brown Rat</button>
      <select id="splitSelect" onchange="setSplit(this.value)">
        <option value="all">Train + Val</option>
        <option value="train">Train Only</option>
        <option value="val">Val Only</option>
      </select>
      <select id="sortSelect" onchange="setSort(this.value)">
        <option value="confused" selected>Most Confused First</option>
        <option value="filename">Filename Order</option>
      </select>
    </div>
    <div class="actions">
      <button class="warn" onclick="undoLast()">Undo Last [U]</button>
      <button class="primary" onclick="rebalanceTrain()">Sync &amp; Re-balance Train</button>
    </div>
  </div>
  <div class="guide">
    <b>Keep House Rat:</b> Sleek body, large thin translucent ears, pointed snout, tail <b>longer</b> than body, black/dark-gray or climbing posture. &nbsp;|&nbsp;
    <b>Keep Brown Rat:</b> Heavy chunky body, small thick furry ears, blunt snout, tail <b>shorter</b> than body. &nbsp;|&nbsp;
    <b>Drop:</b> Tight brown face/back closeups with no ear/tail scale, grass blur, or dead rats.<br/>
    <b>Fast Keys (active blue card):</b> <code>[D]</code> Drop Ambiguous &nbsp;|&nbsp; <code>[S]</code> Swap Species &nbsp;|&nbsp; <code>[Space]</code> / <code>[&rarr;]</code> Keep &amp; Next &nbsp;|&nbsp; <code>[&larr;]</code> Prev &nbsp;|&nbsp; <code>[U]</code> Undo
  </div>
  <div id="stats" class="stats">Loading dataset...</div>
</header>

<main>
  <div id="grid" class="grid"></div>
  <div class="pager">
    <button onclick="changePage(-1)">&larr; Prev</button>
    <span id="pageInfo">Page 1</span>
    <button onclick="changePage(1)">Next &rarr;</button>
  </div>
</main>
<div id="toast" class="toast"></div>

<script>
let state = { species: 'house_rat', split: 'all', sort: 'confused', page: 1, pageSize: 48, items: [], total: 0, selectedIdx: 0 };

function toast(msg) {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.style.display = 'block';
  clearTimeout(window._t);
  window._t = setTimeout(() => { el.style.display = 'none'; }, 2800);
}

async function loadItems(keepSelected = false) {
  const q = `/api/items?species=${state.species}&split=${state.split}&sort=${state.sort}&page=${state.page}&page_size=${state.pageSize}`;
  const res = await fetch(q);
  const data = await res.json();
  state.items = data.items;
  state.total = data.total;
  if (!keepSelected) {
    state.selectedIdx = 0;
  } else if (state.items.length > 0) {
    state.selectedIdx = Math.max(0, Math.min(state.items.length - 1, state.selectedIdx));
  } else {
    state.selectedIdx = 0;
  }
  renderStats(data.counts);
  renderGrid();
}

function renderStats(c) {
  const h = c.house_rat, b = c.brown_rat, bn = c.bandicoot_rat, nr = c.not_rat;
  document.getElementById('stats').textContent =
    `Showing ${state.items.length} of ${state.total} | ` +
    `House: ${h.train} tr / ${h.val} val (${h.dropped} dropped) | ` +
    `Brown: ${b.train} tr / ${b.val} val (${b.dropped} dropped) | ` +
    `Bandicoot: ${bn.train} tr / ${bn.val} val | Not Rat: ${nr.train} tr / ${nr.val} val`;
  const totalPages = Math.max(1, Math.ceil(state.total / state.pageSize));
  document.getElementById('pageInfo').textContent = `Page ${state.page} / ${totalPages}`;
}

function renderGrid() {
  const grid = document.getElementById('grid');
  grid.innerHTML = '';
  const otherLabel = state.species === 'house_rat' ? 'Move → Brown [S]' : 'Move → House [S]';
  state.items.forEach((it, idx) => {
    const card = document.createElement('div');
    card.className = 'card' + (idx === state.selectedIdx ? ' selected' : '');
    const url = `/image/${it.split}/${it.species}/${encodeURIComponent(it.filename)}?t=${Date.now()}`;
    const confCls = it.confusion > 0.05 ? 'conf-high' : (it.confusion > -0.25 ? 'conf-mid' : 'conf-ok');
    const hintText = it.hint || 'Unscored';
    card.innerHTML = `
      <img src="${url}" loading="lazy" alt="${it.filename}" onclick="selectCard(${idx})" />
      <div class="meta">
        <span class="badge ${it.split}">${it.split}</span>
        <span>${it.filename}</span>
      </div>
      <div class="conf-line ${confCls}">${hintText}</div>
      <div class="btns">
        <button class="btn-drop" onclick="act('drop','${it.split}','${it.species}','${it.filename}', ${idx})">Drop [D]</button>
        <button class="btn-swap" onclick="act('swap','${it.split}','${it.species}','${it.filename}', ${idx})">${otherLabel}</button>
      </div>
    `;
    grid.appendChild(card);
  });
}

function selectCard(idx) {
  if (state.items.length === 0) return;
  state.selectedIdx = Math.max(0, Math.min(state.items.length - 1, idx));
  const cards = document.querySelectorAll('#grid .card');
  cards.forEach((el, i) => el.classList.toggle('selected', i === state.selectedIdx));
  if (cards[state.selectedIdx]) {
    cards[state.selectedIdx].scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }
}

async function act(action, split, species, filename, idx) {
  if (typeof idx === 'number') state.selectedIdx = idx;
  const res = await fetch('/api/action', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ action, split, species, filename })
  });
  const data = await res.json();
  if (!res.ok) { toast(data.error || 'Action failed'); return; }
  toast(data.message);
  loadItems(true);
}

async function undoLast() {
  const res = await fetch('/api/undo', { method: 'POST' });
  const data = await res.json();
  toast(data.message || data.error || 'Nothing to undo');
  loadItems(true);
}

async function rebalanceTrain() {
  const res = await fetch('/api/rebalance', { method: 'POST' });
  const data = await res.json();
  toast(data.message || 'Re-balanced');
  loadItems(true);
}

function setSpecies(sp) {
  state.species = sp;
  state.page = 1;
  state.selectedIdx = 0;
  document.getElementById('tab-house_rat').classList.toggle('active', sp === 'house_rat');
  document.getElementById('tab-brown_rat').classList.toggle('active', sp === 'brown_rat');
  loadItems();
}

function setSplit(sp) {
  state.split = sp;
  state.page = 1;
  state.selectedIdx = 0;
  loadItems();
}

function setSort(s) {
  state.sort = s;
  state.page = 1;
  state.selectedIdx = 0;
  loadItems();
}

function changePage(delta) {
  const totalPages = Math.max(1, Math.ceil(state.total / state.pageSize));
  const next = Math.max(1, Math.min(totalPages, state.page + delta));
  if (next !== state.page) { state.page = next; state.selectedIdx = 0; loadItems(); window.scrollTo(0, 0); }
}

document.addEventListener('keydown', (e) => {
  if (e.target && (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA' || e.target.tagName === 'SELECT')) return;
  const k = e.key.toLowerCase();
  const it = state.items[state.selectedIdx];
  if (k === 'd' && it) {
    e.preventDefault();
    act('drop', it.split, it.species, it.filename, state.selectedIdx);
  } else if (k === 's' && it) {
    e.preventDefault();
    act('swap', it.split, it.species, it.filename, state.selectedIdx);
  } else if (k === 'u') {
    e.preventDefault();
    undoLast();
  } else if (e.key === 'ArrowRight' || e.key === ' ' || k === 'k') {
    e.preventDefault();
    if (state.selectedIdx + 1 < state.items.length) {
      selectCard(state.selectedIdx + 1);
    } else {
      changePage(1);
    }
  } else if (e.key === 'ArrowLeft') {
    e.preventDefault();
    if (state.selectedIdx > 0) {
      selectCard(state.selectedIdx - 1);
    } else {
      changePage(-1);
    }
  }
});

loadItems();
</script>
</body>
</html>
"""


@app.get("/")
def index() -> Response:
    return Response(HTML_PAGE, mimetype="text/html")


@app.get("/image/<split>/<species>/<filename>")
def serve_image(split: str, species: str, filename: str):
    path = resolve_safe_image(split, species, filename)
    if path is None:
        return ("Not found", 404)
    return send_file(path)


@app.get("/api/items")
def api_items():
    species = request.args.get("species", "house_rat")
    split = request.args.get("split", "all")
    sort_mode = request.args.get("sort", "confused")
    page = max(1, int(request.args.get("page", 1)))
    page_size = max(12, min(120, int(request.args.get("page_size", 48))))
    if species not in TARGET_SPECIES:
        return jsonify({"error": "Invalid species"}), 400

    splits = ("train", "val") if split == "all" else (split,) if split in ("train", "val") else ("train", "val")
    all_items: list[dict[str, Any]] = []
    for sp in splits:
        for fname in list_unique_names(STAGE2_DIR / sp / species):
            sc = CONFUSION_CACHE.get((sp, species, fname), {})
            all_items.append({
                "split": sp,
                "species": species,
                "filename": fname,
                "confusion": sc.get("confusion", 0.0),
                "hint": sc.get("hint", "Unscored"),
            })

    if sort_mode == "confused" and CONFUSION_CACHE:
        all_items.sort(key=lambda x: (-float(x["confusion"]), x["split"], x["filename"]))

    start = (page - 1) * page_size
    return jsonify({
        "items": all_items[start:start + page_size],
        "total": len(all_items),
        "counts": _counts_summary(),
    })


@app.post("/api/action")
def api_action():
    payload = request.get_json(silent=True) or {}
    action = str(payload.get("action", ""))
    split = str(payload.get("split", ""))
    species = str(payload.get("species", ""))
    filename = str(payload.get("filename", ""))

    src = resolve_safe_image(split, species, filename)
    if src is None or species not in TARGET_SPECIES:
        return jsonify({"error": "Image not found"}), 404

    if action == "drop":
        dst_dir = TRASH_DIR / split / species
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / filename
        shutil.move(str(src), str(dst))
        UNDO_STACK.append({"src": str(src), "dst": str(dst), "desc": f"Restored {filename}"})
        return jsonify({"message": f"Dropped {filename} (can Undo)"})

    if action == "swap":
        target_sp = "brown_rat" if species == "house_rat" else "house_rat"
        dst_dir = STAGE2_DIR / split / target_sp
        dst_dir.mkdir(parents=True, exist_ok=True)
        stem = src.stem
        prefix = f"{target_sp}_{'val_' if split == 'val' else 'u_'}"
        dst_name = f"{prefix}{stem}{src.suffix}"
        dst = dst_dir / dst_name
        shutil.move(str(src), str(dst))
        old_sc = CONFUSION_CACHE.pop((split, species, filename), None)
        if old_sc is not None:
            new_own = float(old_sc.get("other_prob", 0.5))
            new_other = float(old_sc.get("own_prob", 0.5))
            CONFUSION_CACHE[(split, target_sp, dst_name)] = {
                "own_prob": new_own,
                "other_prob": new_other,
                "confusion": new_other - new_own,
                "hint": _format_hint(target_sp, new_own, new_other),
            }
        UNDO_STACK.append({
            "src": str(src), "dst": str(dst),
            "old_key": f"{split}|{species}|{filename}",
            "new_key": f"{split}|{target_sp}|{dst_name}",
            "desc": f"Moved {filename} back to {species}",
        })
        return jsonify({"message": f"Moved {filename} -> {target_sp}"})

    return jsonify({"error": "Unknown action"}), 400


@app.post("/api/undo")
def api_undo():
    if not UNDO_STACK:
        return jsonify({"error": "Nothing to undo"}), 400
    entry = UNDO_STACK.pop()
    dst = Path(entry["dst"])
    src = Path(entry["src"])
    if not dst.is_file():
        return jsonify({"error": "Undo target missing"}), 404
    src.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(dst), str(src))
    if "old_key" in entry and "new_key" in entry:
        sp_n, tsp_n, fn_n = entry["new_key"].split("|", 2)
        sp_o, tsp_o, fn_o = entry["old_key"].split("|", 2)
        moved_sc = CONFUSION_CACHE.pop((sp_n, tsp_n, fn_n), None)
        if moved_sc is not None:
            new_own = float(moved_sc.get("other_prob", 0.5))
            new_other = float(moved_sc.get("own_prob", 0.5))
            CONFUSION_CACHE[(sp_o, tsp_o, fn_o)] = {
                "own_prob": new_own,
                "other_prob": new_other,
                "confusion": new_other - new_own,
                "hint": _format_hint(tsp_o, new_own, new_other),
            }
    return jsonify({"message": entry["desc"]})


@app.post("/api/rebalance")
def api_rebalance():
    train_root = STAGE2_DIR / "train"
    for cls_name in ALL_CLASSES:
        cls_dir = train_root / cls_name
        if not cls_dir.is_dir():
            continue
        for p in list(cls_dir.iterdir()):
            if p.is_file() and _AUG_RE.search(p.name):
                p.unlink()

    uniq_by_cls = {cls_name: list_unique_names(train_root / cls_name) for cls_name in ALL_CLASSES}
    target_train = min(380, max(len(v) for v in uniq_by_cls.values()))
    if target_train <= 0:
        return jsonify({"error": "No training images found"}), 400

    for cls_name, uniq_files in uniq_by_cls.items():
        if not uniq_files:
            continue
        cls_dir = train_root / cls_name
        rng = random.Random(hash(cls_name) & 0xFFFF)
        need = max(0, target_train - len(uniq_files))
        for a_idx in range(need):
            src_name = uniq_files[a_idx % len(uniq_files)]
            mode = a_idx // len(uniq_files)
            factor = rng.uniform(0.55, 0.88)
            out_path = cls_dir / f"{cls_name}_a{a_idx + 1:04d}.jpg"
            with Image.open(cls_dir / src_name) as im:
                rgb = im.convert("RGB")
                if mode == 0:
                    var = ImageOps.mirror(rgb)
                elif mode == 1:
                    var = ImageEnhance.Brightness(rgb).enhance(factor)
                else:
                    var = ImageEnhance.Brightness(ImageOps.mirror(rgb)).enhance(factor)
                var.save(out_path, format="JPEG", quality=92)

    return jsonify({"message": f"Synced & balanced all 4 classes to {target_train} train images/class!"})


def _format_hint(species: str, own_p: float, other_p: float) -> str:
    other_name = "Brown" if species == "house_rat" else "House"
    own_name = "House" if species == "house_rat" else "Brown"
    diff = other_p - own_p
    if diff > 0.08:
        return f"AI leans {other_name} ({other_p * 100:.0f}% vs {own_p * 100:.0f}%)"
    if diff > -0.15:
        return f"Ambiguous ({own_name} {own_p * 100:.0f}% / {other_name} {other_p * 100:.0f}%)"
    return f"Clear {own_name} ({own_p * 100:.0f}%)"


def compute_confusion_scores() -> None:
    """Rank unique house_rat & brown_rat crops using Hybrid Sub-Clusters + YOLOv8s-cls."""
    yolo_path = MODELS_DIR / "rodent_species_cls.pt"
    bioclip_path = MODELS_DIR / "bioclip_best.pt"
    if not yolo_path.is_file() and not bioclip_path.is_file():
        print("[Curator] No Stage 2 checkpoints found; using filename order.")
        return

    items: list[tuple[str, str, str, Path]] = []
    for sp in ("train", "val"):
        for species in TARGET_SPECIES:
            folder = STAGE2_DIR / sp / species
            for fname in list_unique_names(folder):
                items.append((sp, species, fname, folder / fname))
    if not items:
        return

    print(f"[Curator] Scoring {len(items)} unique crops to rank Most Confused First...")
    yolo_probs: dict[int, tuple[float, float]] = {}
    if yolo_path.is_file():
        try:
            from ultralytics import YOLO
            cls_model = YOLO(str(yolo_path))
            name_to_idx = {v.lower(): k for k, v in cls_model.names.items()}
            idx_house = name_to_idx.get("house_rat", 2)
            idx_brown = name_to_idx.get("brown_rat", 1)

            paths = [str(x[3]) for x in items]
            batch_size = 64
            for start in range(0, len(paths), batch_size):
                batch_paths = paths[start:start + batch_size]
                results = cls_model.predict(batch_paths, imgsz=256, verbose=False)
                for j, r in enumerate(results):
                    probs_obj = getattr(r, "probs", None)
                    if probs_obj is None:
                        continue
                    p = probs_obj.data.float()
                    yolo_probs[start + j] = (float(p[idx_house].item()), float(p[idx_brown].item()))
        except Exception as exc:
            print(f"[Curator] YOLO scoring skipped ({exc}).")

    cluster_probs_map: dict[int, tuple[float, float]] = {}
    if bioclip_path.is_file():
        try:
            import torch
            import torch.nn.functional as F
            import open_clip
            import timm
            import timm.data

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            ckpt = torch.load(str(bioclip_path), map_location="cpu", weights_only=False)
            c_protos = ckpt.get("cluster_protos")
            c_ids = ckpt.get("cluster_cls_ids")
            bc_cls = [str(c).lower() for c in ckpt.get("classes", [])]
            if c_protos is not None and c_ids is not None and "house_rat" in bc_cls and "brown_rat" in bc_cls:
                c_protos = c_protos.to(device)
                c_ids = c_ids.to(device)
                i_house = bc_cls.index("house_rat")
                i_brown = bc_cls.index("brown_rat")

                bc_model, _, bc_tf = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip")
                bc_model = bc_model.to(device).eval()

                dino_name = ckpt.get("dinov2_model_name") or ""
                dino_model = None
                dino_tf = None
                if dino_name and c_protos.shape[1] > 512:
                    dino_model = timm.create_model(dino_name, pretrained=True, num_classes=0).to(device).eval()
                    d_cfg = timm.data.resolve_model_data_config(dino_model)
                    dino_tf = timm.data.create_transform(**d_cfg, is_training=False)

                batch_size = 24
                with torch.no_grad():
                    for start in range(0, len(items), batch_size):
                        chunk = items[start:start + batch_size]
                        bc_list = []
                        dn_list = []
                        for _, _, _, img_p in chunk:
                            with Image.open(img_p) as im:
                                rgb = im.convert("RGB")
                                bc_list.append(bc_tf(rgb))
                                if dino_tf is not None:
                                    gray = ImageOps.autocontrast(ImageOps.grayscale(rgb), cutoff=1).convert("RGB")
                                    dn_list.append(dino_tf(gray))
                        bc_t = torch.stack(bc_list, dim=0).to(device)
                        f_bc = F.normalize(bc_model.encode_image(bc_t), dim=-1)
                        if dino_model is not None and dn_list:
                            dn_t = torch.stack(dn_list, dim=0).to(device)
                            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                                f_dn = F.normalize(dino_model(dn_t).float(), dim=-1)
                            joint = F.normalize(torch.cat([f_bc, f_dn], dim=-1), dim=-1)
                        else:
                            joint = f_bc

                        if joint.shape[1] == c_protos.shape[1]:
                            sims = joint @ c_protos.T
                            logits = torch.stack(
                                [sims[:, c_ids == c].max(dim=-1).values for c in range(len(bc_cls))],
                                dim=-1,
                            )
                            probs = F.softmax(logits * 15.0, dim=-1)
                            for j in range(len(chunk)):
                                cluster_probs_map[start + j] = (
                                    float(probs[j, i_house].item()),
                                    float(probs[j, i_brown].item()),
                                )
                del bc_model, dino_model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        except Exception as exc:
            print(f"[Curator] Hybrid Sub-Cluster scoring skipped ({exc}); using YOLO only.")

    for idx, (sp, species, fname, _) in enumerate(items):
        yp = yolo_probs.get(idx)
        cp = cluster_probs_map.get(idx)
        if cp is not None and yp is not None:
            p_h = 0.75 * cp[0] + 0.25 * yp[0]
            p_b = 0.75 * cp[1] + 0.25 * yp[1]
        elif cp is not None:
            p_h, p_b = cp
        elif yp is not None:
            p_h, p_b = yp
        else:
            continue

        own_p = p_h if species == "house_rat" else p_b
        other_p = p_b if species == "house_rat" else p_h
        CONFUSION_CACHE[(sp, species, fname)] = {
            "own_prob": own_p,
            "other_prob": other_p,
            "confusion": other_p - own_p,
            "hint": _format_hint(species, own_p, other_p),
        }
    print(f"[Curator] Scored {len(CONFUSION_CACHE)} crops! Most ambiguous photos appear on Page 1.")


if __name__ == "__main__":
    if not STAGE2_DIR.is_dir():
        raise FileNotFoundError(f"stage2_dataset not found at {STAGE2_DIR}")
    compute_confusion_scores()
    print("\n============================================================")
    print("  Stage 2 Visual Gallery Curator Ready")
    print("  Open: http://127.0.0.1:5055")
    print("============================================================\n")
    app.run(host="127.0.0.1", port=5055, debug=False)
