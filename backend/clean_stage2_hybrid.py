"""
Hybrid Stage 2 Data Auditor (5-Fold Out-of-Fold Cleanlab-Style Audit + Centroid Outlier Check).

Operates strictly on UNIQUE training images (`*_u*.jpg`), leaving `val/` 100% untouched.
Instead of blind k-NN neighbor deletion (which carves pockets in overlapping house/brown
morphs), this runs true 5-fold stratified Out-of-Fold cross-validation on BioCLIP
embeddings and quarantines only genuinely mislabeled / corrupted samples where the
out-of-fold models strongly disagree with the folder label.
"""

import os
import random
import re
import shutil

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageOps
from torch.utils.data import DataLoader, Dataset
import open_clip

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STAGE2_DIR = os.path.join(BASE_DIR, "stage2_dataset")
OUTLIER_DIR = os.path.join(BASE_DIR, "stage2_dataset_outliers")

ALL_CLASSES = ("bandicoot_rat", "brown_rat", "house_rat", "not_rat")
RAT_SPECIES = ("bandicoot_rat", "brown_rat", "house_rat")
_AUG_RE = re.compile(r"_a\d+\.")
_UNIQ_RE = re.compile(r"_u\d+\.")


class UniqueTrainDataset(Dataset):
    def __init__(self, samples: list[tuple[str, int, str]], preprocess):
        self.samples = samples
        self.preprocess = preprocess

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, cls_idx, _ = self.samples[index]
        with Image.open(path) as im:
            rgb = im.convert("RGB")
            t_orig = self.preprocess(rgb)
            t_flip = self.preprocess(ImageOps.mirror(rgb))
        return t_orig, t_flip, cls_idx


def list_unique_files(cls_dir: str) -> list[str]:
    if not os.path.isdir(cls_dir):
        return []
    files = [
        f for f in sorted(os.listdir(cls_dir))
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
    ]
    u_files = [f for f in files if _UNIQ_RE.search(f)]
    if u_files:
        return u_files
    return [f for f in files if not _AUG_RE.search(f)]


def remove_existing_aug(cls_dir: str) -> None:
    if not os.path.isdir(cls_dir):
        return
    for f in os.listdir(cls_dir):
        if _AUG_RE.search(f):
            try:
                os.remove(os.path.join(cls_dir, f))
            except OSError:
                pass


def apply_variant(img: Image.Image, mode: int, factor: float) -> Image.Image:
    if mode == 0:
        return ImageOps.mirror(img)
    if mode == 1:
        return ImageEnhance.Brightness(img).enhance(factor)
    return ImageEnhance.Brightness(ImageOps.mirror(img)).enhance(factor)


def save_variant(src_path: str, out_path: str, mode: int, factor: float) -> None:
    with Image.open(src_path) as im:
        rgb = im.convert("RGB")
        apply_variant(rgb, mode, factor).save(out_path, format="JPEG", quality=92)


def compute_oof_probs(feats: torch.Tensor, labels: torch.Tensor, num_classes: int, device: torch.device, n_folds: int = 5) -> torch.Tensor:
    """True stratified k-fold Out-of-Fold probabilities so no sample predicts on itself."""
    rng = random.Random(42)
    fold_assignments = [0] * len(labels)
    for c in range(num_classes):
        idxs = [i for i, y in enumerate(labels.tolist()) if y == c]
        rng.shuffle(idxs)
        for pos, i in enumerate(idxs):
            fold_assignments[i] = pos % n_folds

    oof_probs = torch.zeros((len(labels), num_classes), dtype=torch.float32)
    embed_dim = feats.shape[1]

    for fold in range(n_folds):
        tr_idx = [i for i, f in enumerate(fold_assignments) if f != fold]
        va_idx = [i for i, f in enumerate(fold_assignments) if f == fold]
        if not tr_idx or not va_idx:
            continue

        torch.manual_seed(42 + fold)
        head = nn.Linear(embed_dim, num_classes).to(device)
        tx = feats[tr_idx].to(device)
        ty = labels[tr_idx].to(device)
        opt = torch.optim.AdamW(head.parameters(), lr=0.005, weight_decay=0.18)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=320)
        crit = nn.CrossEntropyLoss(label_smoothing=0.06)

        head.train()
        for _ in range(320):
            opt.zero_grad()
            loss = crit(head(tx) * 10.0, ty)
            loss.backward()
            opt.step()
            sched.step()

        head.eval()
        with torch.no_grad():
            probs = F.softmax(head(feats[va_idx].to(device)) * 10.0, dim=-1).cpu()
        for pos, orig_i in enumerate(va_idx):
            oof_probs[orig_i] = probs[pos]
    return oof_probs


def main() -> None:
    train_root = os.path.join(STAGE2_DIR, "train")
    if not os.path.isdir(train_root):
        raise FileNotFoundError(f"stage2_dataset/train not found at {train_root}")

    if os.path.exists(OUTLIER_DIR):
        shutil.rmtree(OUTLIER_DIR)

    for cls_name in ALL_CLASSES:
        remove_existing_aug(os.path.join(train_root, cls_name))

    samples: list[tuple[str, int, str]] = []
    for cls_idx, cls_name in enumerate(ALL_CLASSES):
        cls_dir = os.path.join(train_root, cls_name)
        for fname in list_unique_files(cls_dir):
            samples.append((os.path.join(cls_dir, fname), cls_idx, fname))

    if len(samples) < 40:
        print("[OOF-Audit] Too few unique samples to audit.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[OOF-Audit] Loading BioCLIP on {device} for 5-Fold Out-of-Fold audit ({len(samples)} unique crops)...")
    model, _, preprocess = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip")
    model = model.to(device).eval()

    ds = UniqueTrainDataset(samples, preprocess)
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
    all_feats: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []
    with torch.no_grad():
        for t1, t2, lbl in loader:
            f1 = F.normalize(model.encode_image(t1.to(device)), dim=-1)
            f2 = F.normalize(model.encode_image(t2.to(device)), dim=-1)
            all_feats.append(F.normalize((f1 + f2) * 0.5, dim=-1).cpu())
            all_labels.append(lbl)

    feats = torch.cat(all_feats, dim=0)
    labels = torch.cat(all_labels, dim=0)
    oof_probs = compute_oof_probs(feats, labels, len(ALL_CLASSES), device, n_folds=5)
    not_rat_idx = ALL_CLASSES.index("not_rat")

    flagged_total = 0
    for c, sp in enumerate(RAT_SPECIES):
        cls_indices = [i for i, lbl in enumerate(labels.tolist()) if lbl == c]
        is_bandicoot = sp == "bandicoot_rat"
        min_keep = 130 if is_bandicoot else 150
        if len(cls_indices) <= min_keep:
            print(f"  [KeepAll] {sp}: {len(cls_indices)} unique crops (<= {min_keep}).")
            continue

        centroid = F.normalize(feats[cls_indices].mean(dim=0, keepdim=True), dim=-1).squeeze(0)
        own_sims = feats[cls_indices] @ centroid
        proto_thresh = float(own_sims.mean().item()) - 2.4 * float(own_sims.std(unbiased=False).item())

        candidates: list[tuple[float, int]] = []
        for pos, i in enumerate(cls_indices):
            p_row = oof_probs[i]
            p_given = float(p_row[c].item())
            p_not_rat = float(p_row[not_rat_idx].item())
            p_top = float(p_row.max().item())
            sim_c = float(own_sims[pos].item())

            bad_nonrat = p_given < 0.08 and p_not_rat > 0.70
            bad_mislabeled = (not is_bandicoot) and p_given < 0.12 and (p_top - p_given) > 0.55
            bad_corrupt = sim_c < proto_thresh

            if bad_nonrat or bad_mislabeled or bad_corrupt:
                score = (1.0 - p_given) + (0.0 if not bad_corrupt else (proto_thresh - sim_c) * 2.0)
                candidates.append((score, i))

        max_frac = 0.03 if is_bandicoot else 0.10
        max_remove = max(0, min(int(len(cls_indices) * max_frac), len(cls_indices) - min_keep))
        candidates.sort(key=lambda x: x[0], reverse=True)
        chosen = candidates[:max_remove]
        out_cls_dir = os.path.join(OUTLIER_DIR, "train", sp)
        if chosen:
            os.makedirs(out_cls_dir, exist_ok=True)
        for _, idx_drop in chosen:
            flagged_total += 1
            src_path, _, fname = samples[idx_drop]
            shutil.move(src_path, os.path.join(out_cls_dir, fname))

        print(f"  [{sp:<13}] {len(cls_indices):3d} unique -> quarantined {len(chosen):2d} OOF/corrupt outliers (kept {len(cls_indices) - len(chosen):3d})")

    unique_counts = {
        cls_name: len(list_unique_files(os.path.join(train_root, cls_name)))
        for cls_name in ALL_CLASSES
    }
    target_train = min(380, max(unique_counts.values()))
    print(f"\n[OOF-Audit] Re-balancing all 4 train classes equally to {target_train} images/class...")

    for cls_name in ALL_CLASSES:
        c_dir = os.path.join(train_root, cls_name)
        uniq_files = list_unique_files(c_dir)
        if not uniq_files:
            continue

        rng = random.Random(hash(cls_name) & 0xFFFF)
        need = max(0, target_train - len(uniq_files))
        for a_idx in range(need):
            src_name = uniq_files[a_idx % len(uniq_files)]
            mode = a_idx // len(uniq_files)
            factor = rng.uniform(0.55, 0.88)
            out_name = f"{cls_name}_a{a_idx + 1:04d}.jpg"
            src_path = os.path.join(c_dir, src_name)
            if os.path.isfile(src_path):
                save_variant(src_path, os.path.join(c_dir, out_name), mode, factor)

        total_now = len([f for f in os.listdir(c_dir) if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))])
        print(f"  {cls_name:<15}: {len(uniq_files):3d} clean unique -> {total_now:3d} train total")

    print(f"\n[OOF-Audit] Done! Moved {flagged_total} OOF outliers to {OUTLIER_DIR}")


if __name__ == "__main__":
    main()
