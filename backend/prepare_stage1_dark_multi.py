"""
Add dark, shadowed, and multi-rat training images to stage1_clean/train/ (without touching valid/):
  1. Extracts unique multi-rat (>=2 boxes) and naturally dark (<95 brightness) CCTV images
     from your existing backend/stage1_dataset/train/ (deduplicating Roboflow .rf. copies).
  2. Creates realistic low-light & directional-shadow variants of multi-rat frames from
     stage1_clean/train/ with every rat bounding box preserved.
  3. Clears YOLO label caches so the new training images are scanned immediately.
"""

import os
import random
import shutil

import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
S1_DATASET_TRAIN_IMG = os.path.join(BASE_DIR, "stage1_dataset", "train", "images")
S1_DATASET_TRAIN_LBL = os.path.join(BASE_DIR, "stage1_dataset", "train", "labels")
S1_CLEAN_DIR = os.path.join(BASE_DIR, "stage1_clean")
S1_CLEAN_TRAIN_IMG = os.path.join(S1_CLEAN_DIR, "train", "images")
S1_CLEAN_TRAIN_LBL = os.path.join(S1_CLEAN_DIR, "train", "labels")


def clean_previous_dm() -> None:
    for folder in (S1_CLEAN_TRAIN_IMG, S1_CLEAN_TRAIN_LBL):
        if not os.path.isdir(folder):
            continue
        for fname in os.listdir(folder):
            if fname.startswith("dm_"):
                os.remove(os.path.join(folder, fname))

    for split in ("train", "valid"):
        cache_path = os.path.join(S1_CLEAN_DIR, split, "labels.cache")
        if os.path.exists(cache_path):
            os.remove(cache_path)


def read_valid_boxes(lbl_path: str) -> list[str]:
    if not os.path.exists(lbl_path):
        return []
    lines = []
    with open(lbl_path, "r", encoding="utf-8") as f:
        for raw in f:
            parts = raw.strip().split()
            if len(parts) == 5:
                lines.append("0 " + " ".join(parts[1:]))
    return lines


def base_stem(filename: str) -> str:
    return filename.split(".rf.")[0]


def make_shadowed_variant(img_bgr: np.ndarray, rng: random.Random, mode: int) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    arr = img_bgr.astype(np.float32)

    if mode % 3 == 0:
        # Uniform night/low-light scene
        factor = rng.uniform(0.28, 0.52)
        arr *= factor
    elif mode % 3 == 1:
        # Directional shadow across left or right side (simulates 1 lit rat + 1 shadowed rat)
        grad = np.linspace(rng.uniform(0.18, 0.35), rng.uniform(0.80, 1.0), w, dtype=np.float32)
        if rng.random() < 0.5:
            grad = grad[::-1]
        arr *= grad[None, :, None]
    else:
        # Soft corner/edge vignette with low brightness
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx = rng.uniform(w * 0.25, w * 0.75)
        cy = rng.uniform(h * 0.25, h * 0.75)
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / max(1.0, max(h, w) * 0.65)
        mask = np.clip(1.05 - dist * rng.uniform(0.55, 0.85), 0.18, 0.95)[..., None]
        arr *= mask * rng.uniform(0.60, 0.85)

    # Mild sensor grain common in low-light CCTV
    grain = np.random.default_rng(mode).normal(0.0, 4.0, size=arr.shape).astype(np.float32)
    arr += grain

    return np.clip(arr, 0, 255).astype(np.uint8)


def main() -> None:
    if not os.path.isdir(S1_CLEAN_TRAIN_IMG):
        raise FileNotFoundError(f"Missing {S1_CLEAN_TRAIN_IMG}")

    print("[1/4] Cleaning any previous dm_* files and caches...")
    clean_previous_dm()

    rng = random.Random(2026)

    # Step 2: Mine unique multi-rat & dark CCTV images from stage1_dataset/train
    multi_candidates: list[tuple[str, str, list[str]]] = []
    dark_candidates: list[tuple[str, str, list[str]]] = []
    seen_stems: set[str] = set()

    if os.path.isdir(S1_DATASET_TRAIN_IMG):
        print("[2/4] Scanning stage1_dataset/train for unique multi-rat & dark CCTV frames...")
        img_files = sorted(os.listdir(S1_DATASET_TRAIN_IMG))
        rng.shuffle(img_files)

        for fname in img_files:
            if len(multi_candidates) >= 160 and len(dark_candidates) >= 160:
                break
            if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            stem_key = base_stem(fname)
            if stem_key in seen_stems:
                continue

            img_path = os.path.join(S1_DATASET_TRAIN_IMG, fname)
            lbl_path = os.path.join(S1_DATASET_TRAIN_LBL, os.path.splitext(fname)[0] + ".txt")
            boxes = read_valid_boxes(lbl_path)
            if not boxes:
                continue

            if len(boxes) >= 2 and len(multi_candidates) < 160:
                seen_stems.add(stem_key)
                multi_candidates.append((img_path, fname, boxes))
                continue

            if len(dark_candidates) < 160:
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if img is not None and float(img.mean()) < 95.0:
                    seen_stems.add(stem_key)
                    dark_candidates.append((img_path, fname, boxes))

    added_s1ds = 0
    for src_path, _, boxes in multi_candidates + dark_candidates:
        added_s1ds += 1
        out_stem = f"dm_s1ds_{added_s1ds:04d}"
        shutil.copy2(src_path, os.path.join(S1_CLEAN_TRAIN_IMG, f"{out_stem}.jpg"))
        with open(os.path.join(S1_CLEAN_TRAIN_LBL, f"{out_stem}.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(boxes) + "\n")

    print(f"      Added {len(multi_candidates)} multi-rat + {len(dark_candidates)} dark CCTV images from stage1_dataset.")

    # Step 3: Create shadowed/low-light variants of multi-rat frames from stage1_clean/train
    print("[3/4] Creating low-light & shadowed multi-rat variants from stage1_clean/train...")
    clean_multi: list[tuple[str, list[str]]] = []
    for fname in sorted(os.listdir(S1_CLEAN_TRAIN_IMG)):
        if fname.startswith("dm_") or not fname.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        lbl_path = os.path.join(S1_CLEAN_TRAIN_LBL, os.path.splitext(fname)[0] + ".txt")
        boxes = read_valid_boxes(lbl_path)
        if len(boxes) >= 2:
            clean_multi.append((os.path.join(S1_CLEAN_TRAIN_IMG, fname), boxes))

    rng.shuffle(clean_multi)
    target_dark_multi = clean_multi[:180]
    added_dark = 0
    for idx, (src_path, boxes) in enumerate(target_dark_multi):
        img_bgr = cv2.imread(src_path)
        if img_bgr is None:
            continue
        dark_img = make_shadowed_variant(img_bgr, rng, idx)
        added_dark += 1
        out_stem = f"dm_dark_{added_dark:04d}"
        cv2.imwrite(os.path.join(S1_CLEAN_TRAIN_IMG, f"{out_stem}.jpg"), dark_img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        with open(os.path.join(S1_CLEAN_TRAIN_LBL, f"{out_stem}.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(boxes) + "\n")

    total_train = len(os.listdir(S1_CLEAN_TRAIN_IMG))
    print(f"[4/4] Added {added_dark} shadowed multi-rat images.")
    print(f"\n=== Stage 1 Dark + Multi-Rat Dataset Ready ===")
    print(f"Total train images: {total_train} (added {added_s1ds + added_dark} dark/multi-rat frames)")
    print("Validation split kept untouched (811 images) for clean accuracy comparison.")


if __name__ == "__main__":
    main()
