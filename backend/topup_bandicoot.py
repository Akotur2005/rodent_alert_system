"""
Non-destructive Bandicoot Rat Top-Up Script (`stage2_dataset`).

Preserves all existing curated `house_rat`, `brown_rat`, `not_rat`, and `bandicoot_rat`
unique splits, while fetching additional unique `Bandicota bengalensis`, `Bandicota indica`,
`Bandicota savilei`, and `Nesokia indica` crops (deduplicated by dHash & split by
observation group ID) so `bandicoot_rat` grows beyond 108 unique training images.

Run:
  python topup_bandicoot.py
"""

import os
import random
import re
from concurrent.futures import ThreadPoolExecutor, as_completed

import cv2
import numpy as np
from ultralytics import YOLO

from prepare_stage2 import (
    SPECIES_SOURCES,
    STAGE1_MODEL_PATH,
    STAGE2_DIR,
    _apply_variant,
    decode_bgr,
    extract_quality_rat_crop,
    fetch_gbif_photos,
    fetch_inaturalist_photos,
    fetch_wikimedia_category,
    fetch_wikimedia_photos,
    http_get_bytes,
    image_dhash,
    save_crop,
    split_by_group,
)

ALL_CLASSES = ("bandicoot_rat", "brown_rat", "house_rat", "not_rat")
_AUG_RE = re.compile(r"_a\d+\.")
_UNIQ_RE = re.compile(r"_u\d+\.")
_IMG_EXTS = (".jpg", ".jpeg", ".png", ".webp")


def _is_near_dup(h_val: int, seen_hashes: list[int], max_bits: int = 5) -> bool:
    return any((h_val ^ old).bit_count() <= max_bits for old in seen_hashes)


def _unique_files(folder: str) -> list[str]:
    if not os.path.isdir(folder):
        return []
    files = [f for f in sorted(os.listdir(folder)) if f.lower().endswith(_IMG_EXTS)]
    u_files = [f for f in files if _UNIQ_RE.search(f)]
    if u_files:
        return u_files
    return [f for f in files if not _AUG_RE.search(f)]


def _next_index(existing: list[str], prefix: str) -> int:
    max_id = 0
    pat = re.compile(rf"^{re.escape(prefix)}(\d+)\.")
    for name in existing:
        m = pat.match(name)
        if m:
            max_id = max(max_id, int(m.group(1)))
    return max_id + 1


def _rebalance_train_class(cls_dir: str, cls_name: str, target_train: int) -> tuple[int, int]:
    for fname in os.listdir(cls_dir):
        if _AUG_RE.search(fname):
            try:
                os.remove(os.path.join(cls_dir, fname))
            except OSError:
                pass

    uniq_files = _unique_files(cls_dir)
    if not uniq_files:
        return 0, 0

    need = max(0, target_train - len(uniq_files))
    rng = random.Random(hash(cls_name) & 0xFFFF)
    for a_idx in range(need):
        src_path = os.path.join(cls_dir, uniq_files[a_idx % len(uniq_files)])
        src = cv2.imread(src_path)
        if src is None:
            continue
        mode = a_idx // len(uniq_files)
        factor = rng.uniform(0.55, 0.88)
        save_crop(_apply_variant(src, mode, factor), os.path.join(cls_dir, f"{cls_name}_a{a_idx + 1:04d}.jpg"))

    return len(uniq_files), len(uniq_files) + need


def main() -> None:
    if not os.path.isdir(STAGE2_DIR):
        raise FileNotFoundError(f"stage2_dataset not found at {STAGE2_DIR}")
    if not os.path.isfile(STAGE1_MODEL_PATH):
        raise FileNotFoundError(f"Stage 1 model not found: {STAGE1_MODEL_PATH}")

    tr_bandi_dir = os.path.join(STAGE2_DIR, "train", "bandicoot_rat")
    va_bandi_dir = os.path.join(STAGE2_DIR, "val", "bandicoot_rat")
    os.makedirs(tr_bandi_dir, exist_ok=True)
    os.makedirs(va_bandi_dir, exist_ok=True)

    seen_hashes: list[int] = []
    existing_tr = _unique_files(tr_bandi_dir)
    existing_va = _unique_files(va_bandi_dir)
    for folder, fnames in ((tr_bandi_dir, existing_tr), (va_bandi_dir, existing_va)):
        for fn in fnames:
            img = cv2.imread(os.path.join(folder, fn))
            if img is not None:
                seen_hashes.append(image_dhash(img))

    print(f"[TopUp] Existing unique bandicoot_rat: {len(existing_tr)} train | {len(existing_va)} val ({len(seen_hashes)} hashes)")

    cfg = SPECIES_SOURCES["bandicoot_rat"]
    source_items: list[tuple[str, str, str]] = []
    seen_urls: set[str] = set()

    def _add(db_name: str, pairs: list[tuple[str, str]]) -> int:
        added = 0
        for gkey, url in pairs:
            if url not in seen_urls:
                seen_urls.add(url)
                source_items.append((db_name, gkey, url))
                added += 1
        return added

    for taxon, n, qg in cfg["inat"]:
        u = fetch_inaturalist_photos(taxon, n, qg, max_per_obs=4, alive_only=False, strict_id=False)
        print(f"  [iNat]      {taxon}: {_add('inat', u)} new URLs", flush=True)

    for taxon, n in cfg["gbif"]:
        u = fetch_gbif_photos(taxon, n, max_per_occ=4)
        print(f"  [GBIF]      {taxon}: {_add('gbif', u)} new URLs", flush=True)

    for query, n in cfg["wiki"]:
        u = fetch_wikimedia_photos(query, n)
        print(f"  [Wikimedia] {query}: {_add('wiki', u)} new URLs", flush=True)

    for cat, n in cfg.get("wiki_cat", []):
        u = fetch_wikimedia_category(cat, n)
        print(f"  [WikiCat]   {cat}: {_add('wiki', u)} new URLs", flush=True)

    if not source_items:
        print("[TopUp] No candidate URLs fetched; exiting without changes.")
        return

    print(f"[TopUp] Loading Stage 1 detector: {STAGE1_MODEL_PATH}", flush=True)
    stage1_model = YOLO(STAGE1_MODEL_PATH)
    random.Random(909).shuffle(source_items)

    new_crops: list[tuple[str, np.ndarray]] = []
    db_counts = {"inat": 0, "gbif": 0, "wiki": 0}

    def _download_one(item: tuple[str, str, str]) -> tuple[str, str, np.ndarray | None]:
        db_name, gkey, url = item
        try:
            return db_name, gkey, decode_bgr(http_get_bytes(url, timeout=8))
        except Exception:
            return db_name, gkey, None

    processed = 0
    batch_size = 64
    for start in range(0, len(source_items), batch_size):
        if len(new_crops) >= 240:
            break
        chunk = source_items[start:start + batch_size]
        with ThreadPoolExecutor(max_workers=12) as pool:
            futures = [pool.submit(_download_one, item) for item in chunk]
            for fut in as_completed(futures):
                processed += 1
                db_name, gkey, img = fut.result()
                if img is None:
                    continue
                h_val = image_dhash(img)
                if _is_near_dup(h_val, seen_hashes, max_bits=4):
                    continue
                seen_hashes.append(h_val)

                res = next(iter(stage1_model(img, conf=0.50, iou=0.60, verbose=False)), None)
                boxes = getattr(res, "boxes", None)
                if boxes is None or len(boxes) == 0:
                    continue
                best_idx = int(boxes.conf.argmax().item())
                crop = extract_quality_rat_crop(
                    img,
                    boxes.xyxy[best_idx].tolist(),
                    pad_ratio=0.35,
                    strict_framing=False,
                )
                if crop is not None:
                    crop_hash = image_dhash(crop)
                    if _is_near_dup(crop_hash, seen_hashes, max_bits=5):
                        continue
                    seen_hashes.append(crop_hash)
                    new_crops.append((gkey, crop))
                    db_counts[db_name] += 1
                    if len(new_crops) >= 240:
                        break
        print(f"  Processed {processed}/{len(source_items)} -> {len(new_crops)} net-new crops {db_counts}", flush=True)

    if not new_crops:
        print("[TopUp] No net-new unique crops passed Stage 1 filter.")
        return

    new_tr, new_va = split_by_group(new_crops, train_frac=0.85, seed=909)
    tr_next = _next_index(existing_tr, "bandicoot_rat_u")
    va_next = _next_index(existing_va, "bandicoot_rat_val_")

    for i, crop in enumerate(new_tr):
        save_crop(crop, os.path.join(tr_bandi_dir, f"bandicoot_rat_u{tr_next + i:04d}.jpg"))
    for i, crop in enumerate(new_va):
        save_crop(crop, os.path.join(va_bandi_dir, f"bandicoot_rat_val_{va_next + i:04d}.jpg"))

    uniq_counts = {
        cls_name: len(_unique_files(os.path.join(STAGE2_DIR, "train", cls_name)))
        for cls_name in ALL_CLASSES
    }
    target_train = min(380, max(uniq_counts.values()))

    print(f"\n=== Stage 2 Bandicoot Top-Up Complete (+{len(new_tr)} train, +{len(new_va)} val) ===")
    for cls_name in ALL_CLASSES:
        cls_tr_dir = os.path.join(STAGE2_DIR, "train", cls_name)
        cls_va_dir = os.path.join(STAGE2_DIR, "val", cls_name)
        uniq_n, bal_n = _rebalance_train_class(cls_tr_dir, cls_name, target_train)
        va_n = len(_unique_files(cls_va_dir))
        print(f"  {cls_name:<15}: {uniq_n:3d} unique -> {bal_n:3d} train | {va_n:3d} val")


if __name__ == "__main__":
    main()
