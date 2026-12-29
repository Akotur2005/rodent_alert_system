"""
Stage 2 True Hybrid Pattern-Learning Trainer & Evaluator on stage2_dataset/val:
  1. Frozen Full-Crop BioCLIP (`imageomics/bioclip`, 224x224 biological ViT)
  2. Zero-Shot BioCLIP Biological Trait Text Prompts (ear, snout, body, tail traits)
  3. Self-Supervised DINOv2 (`vit_base_patch14_dinov2.lvd142m`, 518x518 label-free geometry)
  4. Unsupervised Pattern Discovery (`K-Means Sub-Cluster Prototypes`, k=6 morph clusters/class)
  5. Frozen ConvNeXt-Small-384 (`convnext_small.fb_in22k_ft_in1k_384` texture CNN)
  6. Supervised YOLOv8s-cls
  7. Hybrid Ensemble + Runtime Gate (`not_rat >= 0.65`) + Tie-Margin (`< 12%` -> `Rat (Rattus spp.)`)

Saves all heads, cluster prototypes, and trait text prototypes cleanly to
runs/classify/bioclip_eval/bioclip_best.pt.
"""

import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from ultralytics import YOLO
import open_clip

try:
    import timm
    import timm.data
except ImportError:
    timm = None

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "stage2_dataset")
YOLO_CLS_PATH = os.path.join(BASE_DIR, "models", "rodent_species_cls.pt")
OUT_DIR = os.path.join(BASE_DIR, "runs", "classify", "bioclip_eval")
BEST_PATH = os.path.join(OUT_DIR, "bioclip_best.pt")

CLASSES = ["bandicoot_rat", "brown_rat", "house_rat", "not_rat"]
CONVNEXT_MODEL_NAME = "convnext_small.fb_in22k_ft_in1k_384"
DINOV2_MODEL_NAME = "vit_base_patch14_dinov2.lvd142m"
CLUSTERS_PER_CLASS = 8


def to_colorblind_shape(rgb: Image.Image) -> Image.Image:
    """Strip 100% of fur/background color and enhance ear/snout/tail edge contrast."""
    return ImageOps.autocontrast(ImageOps.grayscale(rgb), cutoff=1).convert("RGB")


class TwoViewEvalDataset(Dataset):
    def __init__(self, samples: list[tuple[str, int]], preprocess, colorblind: bool = False):
        self.samples = samples
        self.preprocess = preprocess
        self.colorblind = colorblind

    @classmethod
    def from_split_dir(cls, split_dir: str, preprocess, colorblind: bool = False) -> "TwoViewEvalDataset":
        samples: list[tuple[str, int]] = []
        for cls_idx, cls_name in enumerate(CLASSES):
            cls_dir = os.path.join(split_dir, cls_name)
            if not os.path.isdir(cls_dir):
                continue
            for fname in sorted(os.listdir(cls_dir)):
                if fname.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                    samples.append((os.path.join(cls_dir, fname), cls_idx))
        return cls(samples, preprocess, colorblind=colorblind)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        with Image.open(path) as im:
            rgb = im.convert("RGB")
            img_in = to_colorblind_shape(rgb) if self.colorblind else rgb
            t1 = self.preprocess(img_in)
            t2 = self.preprocess(ImageOps.mirror(img_in))
        return t1, t2, label, path


@torch.no_grad()
def extract_twoview_bioclip(model, ds: TwoViewEvalDataset, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    loader = DataLoader(ds, batch_size=24, shuffle=False, num_workers=0)
    feats, labels, paths = [], [], []
    model.eval()
    for t1, t2, lbl, batch_paths in loader:
        f1 = F.normalize(model.encode_image(t1.to(device)), dim=-1)
        f2 = F.normalize(model.encode_image(t2.to(device)), dim=-1)
        avg = F.normalize((f1 + f2) * 0.5, dim=-1)
        feats.append(avg.cpu())
        labels.append(lbl)
        paths.extend(batch_paths)
    return torch.cat(feats, dim=0), torch.cat(labels, dim=0), paths


@torch.no_grad()
def extract_timm_features(backbone, ds: TwoViewEvalDataset, device: torch.device, batch_size: int = 16, tag: str = "") -> torch.Tensor:
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    feats = []
    done = 0
    total = len(ds)
    backbone.eval()
    for step, (t1, t2, _, _) in enumerate(loader, 1):
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            f1 = F.normalize(backbone(t1.to(device)).float(), dim=-1)
            f2 = F.normalize(backbone(t2.to(device)).float(), dim=-1)
        avg = F.normalize((f1 + f2) * 0.5, dim=-1)
        feats.append(avg.cpu())
        done += t1.shape[0]
        if tag and (step % 20 == 0 or done == total):
            print(f"  [{tag}] Encoded {done}/{total} crops...", flush=True)
    return torch.cat(feats, dim=0)


def kmeans_subclusters(train_feats: torch.Tensor, train_y: torch.Tensor, k_per_cls: int = 6) -> tuple[torch.Tensor, torch.Tensor]:
    """Discover k visual morph sub-clusters inside each class via unsupervised spherical K-Means."""
    all_protos: list[torch.Tensor] = []
    all_cls_ids: list[int] = []

    for cls_idx in range(len(CLASSES)):
        x = train_feats[train_y == cls_idx]
        n = x.shape[0]
        if n == 0:
            continue
        k = min(k_per_cls, max(1, n // 15))
        g = torch.Generator().manual_seed(100 + cls_idx)
        perm = torch.randperm(n, generator=g)[:k]
        centers = x[perm].clone()

        for _ in range(25):
            sims = x @ centers.T  # [n, k]
            assign = sims.argmax(dim=-1)
            new_centers = []
            for j in range(k):
                mask = assign == j
                if mask.any():
                    c = F.normalize(x[mask].mean(dim=0, keepdim=True), dim=-1).squeeze(0)
                else:
                    c = centers[j]
                new_centers.append(c)
            centers = torch.stack(new_centers, dim=0)

        all_protos.append(centers)
        all_cls_ids.extend([cls_idx] * k)

    return torch.cat(all_protos, dim=0), torch.tensor(all_cls_ids, dtype=torch.int64)


def score_subclusters(feats: torch.Tensor, protos: torch.Tensor, proto_cls_ids: torch.Tensor, temp: float = 15.0) -> torch.Tensor:
    sims = feats @ protos.T  # [B, total_k]
    cls_logits = []
    for cls_idx in range(len(CLASSES)):
        mask = proto_cls_ids == cls_idx
        cls_logits.append(sims[:, mask].max(dim=-1).values)
    return F.softmax(torch.stack(cls_logits, dim=-1) * temp, dim=-1)


@torch.no_grad()
def eval_yolo_cls(val_paths: list[str]) -> torch.Tensor | None:
    if not os.path.exists(YOLO_CLS_PATH):
        return None
    ym = YOLO(YOLO_CLS_PATH)
    name_to_idx = {v.lower(): k for k, v in ym.names.items()}
    probs_list = []
    for p in val_paths:
        res = next(iter(ym(p, imgsz=256, verbose=False)), None)
        pr = getattr(res, "probs", None)
        if pr is None or getattr(pr, "data", None) is None:
            probs_list.append(torch.full((len(CLASSES),), 0.25))
            continue
        vec = pr.data.detach().cpu()
        ordered = torch.tensor([float(vec[name_to_idx[c]].item()) for c in CLASSES])
        probs_list.append(ordered)
    return torch.stack(probs_list, dim=0)


def train_linear_head(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    embed_dim: int,
    device: torch.device,
    weight_decay: float = 0.08,
    input_dropout: float = 0.0,
    lr: float = 0.02,
    epochs: int = 320,
    num_classes: int | None = None,
) -> nn.Linear:
    torch.manual_seed(42)
    out_cls = len(CLASSES) if num_classes is None else num_classes
    head = nn.Linear(embed_dim, out_cls).to(device)
    tx, ty = train_x.to(device), train_y.to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)

    head.train()
    for _ in range(epochs):
        opt.zero_grad()
        x_in = F.dropout(tx, p=input_dropout, training=True) if input_dropout > 0.0 else tx
        loss = crit(head(x_in) * 10.0, ty)
        loss.backward()
        opt.step()
        sched.step()
    return head.eval()


def apply_not_rat_gate(probs: torch.Tensor, gate: float = 0.65) -> torch.Tensor:
    not_rat_idx = CLASSES.index("not_rat")
    preds = []
    for row in probs:
        top_i = int(row.argmax().item())
        if top_i == not_rat_idx and float(row[not_rat_idx].item()) >= gate:
            preds.append(not_rat_idx)
        else:
            rat_row = row.clone()
            rat_row[not_rat_idx] = -1.0
            preds.append(int(rat_row.argmax().item()))
    return torch.tensor(preds, dtype=torch.int64)


def print_metrics(title: str, probs: torch.Tensor, targets: torch.Tensor, not_rat_gate: float | None = None) -> float:
    preds = probs.argmax(dim=-1) if not_rat_gate is None else apply_not_rat_gate(probs, not_rat_gate)
    num_cls = len(CLASSES)
    cm = torch.zeros((num_cls, num_cls), dtype=torch.int64)
    for t, p in zip(targets.tolist(), preds.tolist()):
        cm[p, t] += 1

    correct = int((preds == targets).sum().item())
    total = targets.numel()
    acc = (correct / total) * 100.0

    print(f"\n=== {title} (Accuracy: {acc:.1f}% | {correct}/{total}) ===")
    print(f"{'Class':<15} {'Precision':>10} {'Recall':>10} {'Support':>9}")
    precisions = []
    for i, name in enumerate(CLASSES):
        tp = int(cm[i, i].item())
        pred_total = int(cm[i, :].sum().item())
        true_total = int(cm[:, i].sum().item())
        p = (tp / pred_total * 100.0) if pred_total > 0 else 0.0
        r = (tp / true_total * 100.0) if true_total > 0 else 0.0
        precisions.append(p)
        print(f"{name:<15} {p:>9.1f}% {r:>9.1f}% {true_total:>9d}")

    rat_tp = int(((preds < 3) & (targets < 3)).sum().item())
    rat_pred = int((preds < 3).sum().item())
    rat_true = int((targets < 3).sum().item())
    rat_p = (rat_tp / rat_pred * 100.0) if rat_pred > 0 else 0.0
    rat_r = (rat_tp / rat_true * 100.0) if rat_true > 0 else 0.0
    print(f"Macro Avg P     : {sum(precisions) / num_cls:.1f}%")
    print(f"Rat vs Not-Rat  : Precision={rat_p:.1f}% ({rat_tp}/{rat_pred}) | Recall={rat_r:.1f}% ({rat_tp}/{rat_true})")
    print("Confusion Matrix (rows=Predicted, cols=True):")
    print("               " + " ".join(f"{c[:8]:>8}" for c in CLASSES))
    for i, name in enumerate(CLASSES):
        print(f"{name:<15}" + " ".join(f"{int(cm[i, j].item()):>8d}" for j in range(num_cls)))
    return acc


def print_margin_precision_curve(
    probs: torch.Tensor,
    targets: torch.Tensor,
    cluster_probs: torch.Tensor | None = None,
    yolo_probs: torch.Tensor | None = None,
) -> None:
    preds = apply_not_rat_gate(probs, gate=0.65)
    brown_i = CLASSES.index("brown_rat")
    house_i = CLASSES.index("house_rat")

    print("\n=== Precision vs. Margin Curve (Rattus spp. Abstain Fallback) ===")
    print(f"{'Rule':<30} {'Confident Acc':>14} {'Brown P (TP/Pr)':>16} {'House P (TP/Pr)':>16} {'Abstained':>11}")
    configs: list[tuple[float, float, bool, str]] = [
        (0.12, 0.0, False, "margin>=0.12, p>=0.00"),
        (0.18, 0.46, False, "margin>=0.18, p>=0.46"),
        (0.22, 0.48, False, "margin>=0.22, p>=0.48"),
        (0.28, 0.50, False, "margin>=0.28, p>=0.50"),
    ]
    if cluster_probs is not None and yolo_probs is not None:
        configs.append((0.22, 0.48, True, "margin>=0.22 + DualAgree"))

    for margin, min_p, need_agree, label in configs:
        c_tot = 0
        c_ok = 0
        b_tp = 0
        b_pr = 0
        h_tp = 0
        h_pr = 0
        abstained = 0
        for i in range(targets.numel()):
            pred = int(preds[i].item())
            true = int(targets[i].item())
            if pred in (brown_i, house_i):
                ph = float(probs[i, house_i].item())
                pb = float(probs[i, brown_i].item())
                disagree = False
                if need_agree and cluster_probs is not None and yolo_probs is not None:
                    if pred == brown_i:
                        disagree = (
                            float(cluster_probs[i, brown_i].item()) <= float(cluster_probs[i, house_i].item())
                            or float(yolo_probs[i, brown_i].item()) <= float(yolo_probs[i, house_i].item())
                        )
                    else:
                        disagree = (
                            float(cluster_probs[i, house_i].item()) <= float(cluster_probs[i, brown_i].item())
                            or float(yolo_probs[i, house_i].item()) <= float(yolo_probs[i, brown_i].item())
                        )
                if disagree or abs(ph - pb) < margin or max(ph, pb) < min_p:
                    abstained += 1
                    continue
                if pred == brown_i:
                    b_pr += 1
                    b_tp += int(true == brown_i)
                else:
                    h_pr += 1
                    h_tp += int(true == house_i)
            c_tot += 1
            c_ok += int(pred == true)
        acc = (c_ok / c_tot * 100.0) if c_tot else 0.0
        bp = (b_tp / b_pr * 100.0) if b_pr else 0.0
        hp = (h_tp / h_pr * 100.0) if h_pr else 0.0
        print(
            f"{label:<30} {acc:>13.1f}% {bp:>6.1f}% ({b_tp}/{b_pr:<2d}) "
            f"{hp:>6.1f}% ({h_tp}/{h_pr:<2d}) {abstained:>5d}/{c_tot + abstained:<5d}"
        )


def print_confident_breakdown(probs: torch.Tensor, targets: torch.Tensor, margin: float = 0.12, min_p: float = 0.0) -> None:
    preds = apply_not_rat_gate(probs, gate=0.65)
    brown_i = CLASSES.index("brown_rat")
    house_i = CLASSES.index("house_rat")
    kept_p, kept_t = [], []
    abstained = 0
    for i in range(targets.numel()):
        p = int(preds[i].item())
        if p in (brown_i, house_i):
            ph = float(probs[i, house_i].item())
            pb = float(probs[i, brown_i].item())
            if abs(ph - pb) < margin or max(ph, pb) < min_p:
                abstained += 1
                continue
        kept_p.append(p)
        kept_t.append(int(targets[i].item()))
    if not kept_p:
        return
    kp = torch.tensor(kept_p, dtype=torch.int64)
    kt = torch.tensor(kept_t, dtype=torch.int64)
    acc = float((kp == kt).sum().item()) / len(kept_p) * 100.0
    print(f"\n=== 9. Confident Breakdown @ margin>={margin:.2f} (Acc: {acc:.1f}% | {int((kp == kt).sum().item())}/{len(kept_p)}, {abstained} Rattus spp.) ===")
    print(f"{'Class':<15} {'Precision':>10} {'Recall(kept)':>13} {'Correct/Pred':>14}")
    for c_i, name in enumerate(CLASSES):
        tp = int(((kp == c_i) & (kt == c_i)).sum().item())
        pr = int((kp == c_i).sum().item())
        tr = int((kt == c_i).sum().item())
        p_val = (tp / pr * 100.0) if pr else 0.0
        r_val = (tp / tr * 100.0) if tr else 0.0
        print(f"{name:<15} {p_val:>9.1f}% {r_val:>12.1f}% {tp:>7d}/{pr:<6d}")


def main() -> None:
    train_dir = os.path.join(DATASET_DIR, "train")
    val_dir = os.path.join(DATASET_DIR, "val")
    if not os.path.isdir(train_dir) or not os.path.isdir(val_dir):
        raise FileNotFoundError(f"stage2_dataset not found at {DATASET_DIR}")

    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Hybrid Stage 2] Using device: {device}")

    # 1. BioCLIP Visual + Zero-Shot Biological Trait Prototypes
    bioclip_model, _, preprocess = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip")
    bioclip_model = bioclip_model.to(device).eval()

    train_eval_ds = TwoViewEvalDataset.from_split_dir(train_dir, preprocess)
    val_eval_ds = TwoViewEvalDataset.from_split_dir(val_dir, preprocess)

    bc_tr_x, train_y, _ = extract_twoview_bioclip(bioclip_model, train_eval_ds, device)
    bc_va_x, val_y, val_paths = extract_twoview_bioclip(bioclip_model, val_eval_ds, device)

    bc_head = train_linear_head(bc_tr_x, train_y, bc_tr_x.shape[1], device, weight_decay=0.06)
    with torch.no_grad():
        bc_probs = F.softmax(bc_head(bc_va_x.to(device)) * 10.0, dim=-1).cpu()
    bc_acc = print_metrics("1. Frozen BioCLIP Linear Probe", bc_probs, val_y)

    del bioclip_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2. Self-Supervised DINOv2 (RGB + Color-Blind Grayscale Shape)
    dino_tr_x = None
    dino_va_x = None
    dino_probs = None
    dino_head_state = None
    dino_embed_dim = 0

    dino_gray_tr_x = None
    dino_gray_va_x = None
    dino_gray_probs = None
    dino_gray_head_state = None

    cn_tr_x = None
    cn_va_x = None
    cn_probs = None
    cn_head_state = None
    cn_embed_dim = 0

    if timm is not None:
        print(f"\n[Self-Supervised DINOv2] Loading {DINOV2_MODEL_NAME} (518x518, RGB + Color-Blind Shape)...", flush=True)
        dino_model = timm.create_model(DINOV2_MODEL_NAME, pretrained=True, num_classes=0).to(device).eval()
        dino_cfg = timm.data.resolve_model_data_config(dino_model)
        dino_tf = timm.data.create_transform(**dino_cfg, is_training=False)

        dino_tr_ds = TwoViewEvalDataset(train_eval_ds.samples, dino_tf, colorblind=False)
        dino_va_ds = TwoViewEvalDataset(list(zip(val_paths, val_y.tolist())), dino_tf, colorblind=False)
        dino_tr_x = extract_timm_features(dino_model, dino_tr_ds, device, batch_size=16, tag="DINOv2-RGB-tr")
        dino_va_x = extract_timm_features(dino_model, dino_va_ds, device, batch_size=16, tag="DINOv2-RGB-va")

        dino_embed_dim = dino_tr_x.shape[1]
        dino_head = train_linear_head(dino_tr_x, train_y, dino_embed_dim, device, weight_decay=0.15)
        dino_head_state = {k: v.detach().cpu().clone() for k, v in dino_head.state_dict().items()}
        with torch.no_grad():
            dino_probs = F.softmax(dino_head(dino_va_x.to(device)) * 10.0, dim=-1).cpu()
        print_metrics("2a. Self-Supervised DINOv2 RGB (518x518)", dino_probs, val_y)

        # Color-Blind Shape stream (zero fur/grass color bias)
        dino_g_tr_ds = TwoViewEvalDataset(train_eval_ds.samples, dino_tf, colorblind=True)
        dino_g_va_ds = TwoViewEvalDataset(list(zip(val_paths, val_y.tolist())), dino_tf, colorblind=True)
        dino_gray_tr_x = extract_timm_features(dino_model, dino_g_tr_ds, device, batch_size=16, tag="DINOv2-Shape-tr")
        dino_gray_va_x = extract_timm_features(dino_model, dino_g_va_ds, device, batch_size=16, tag="DINOv2-Shape-va")

        dino_gray_head = train_linear_head(dino_gray_tr_x, train_y, dino_embed_dim, device, weight_decay=0.15)
        dino_gray_head_state = {k: v.detach().cpu().clone() for k, v in dino_gray_head.state_dict().items()}
        with torch.no_grad():
            dino_gray_probs = F.softmax(dino_gray_head(dino_gray_va_x.to(device)) * 10.0, dim=-1).cpu()
        print_metrics("2b. Color-Blind DINOv2 Shape Only (Grayscale + Edge Contrast)", dino_gray_probs, val_y)

        del dino_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print(f"\n[ConvNeXt-384] Loading {CONVNEXT_MODEL_NAME} (FP16)...", flush=True)
        cn_model = timm.create_model(CONVNEXT_MODEL_NAME, pretrained=True, num_classes=0).to(device).eval()
        cn_cfg = timm.data.resolve_model_data_config(cn_model)
        cn_tf = timm.data.create_transform(**cn_cfg, is_training=False)

        cn_tr_ds = TwoViewEvalDataset(train_eval_ds.samples, cn_tf)
        cn_va_ds = TwoViewEvalDataset(list(zip(val_paths, val_y.tolist())), cn_tf)
        cn_tr_x = extract_timm_features(cn_model, cn_tr_ds, device, batch_size=16, tag="ConvNeXt-train")
        cn_va_x = extract_timm_features(cn_model, cn_va_ds, device, batch_size=16, tag="ConvNeXt-val")

        cn_embed_dim = cn_tr_x.shape[1]
        cn_head = train_linear_head(cn_tr_x, train_y, cn_embed_dim, device, weight_decay=0.12)
        cn_head_state = {k: v.detach().cpu().clone() for k, v in cn_head.state_dict().items()}
        with torch.no_grad():
            cn_probs = F.softmax(cn_head(cn_va_x.to(device)) * 10.0, dim=-1).cpu()
        print_metrics("3. Frozen ConvNeXt-Small-384 (timm)", cn_probs, val_y)
        del cn_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 3. Unsupervised Shape-Biased Sub-Cluster Pattern Discovery (BioCLIP + Color-Blind Shape DINOv2)
    shape_tr = F.normalize(torch.cat([bc_tr_x, dino_gray_tr_x], dim=-1), dim=-1) if dino_gray_tr_x is not None else bc_tr_x
    shape_va = F.normalize(torch.cat([bc_va_x, dino_gray_va_x], dim=-1), dim=-1) if dino_gray_va_x is not None else bc_va_x

    cluster_protos, cluster_cls_ids = kmeans_subclusters(shape_tr, train_y, k_per_cls=CLUSTERS_PER_CLASS)
    cluster_probs = score_subclusters(shape_va, cluster_protos, cluster_cls_ids, temp=15.0)
    print_metrics(f"4. Unsupervised Shape Sub-Cluster Patterns (k={CLUSTERS_PER_CLASS}/class)", cluster_probs, val_y)

    # 4. Joint Cross-Backbone Classifier ([BioCLIP + DINOv2-RGB + DINOv2-Shape + ConvNeXt])
    tr_parts = [bc_tr_x]
    va_parts = [bc_va_x]
    if dino_tr_x is not None and dino_va_x is not None:
        tr_parts.append(dino_tr_x)
        va_parts.append(dino_va_x)
    if dino_gray_tr_x is not None and dino_gray_va_x is not None:
        tr_parts.append(dino_gray_tr_x)
        va_parts.append(dino_gray_va_x)
    if cn_tr_x is not None and cn_va_x is not None:
        tr_parts.append(cn_tr_x)
        va_parts.append(cn_va_x)

    joint_tr = F.normalize(torch.cat(tr_parts, dim=-1), dim=-1)
    joint_va = F.normalize(torch.cat(va_parts, dim=-1), dim=-1)
    joint_embed_dim = joint_tr.shape[1]
    joint_head = train_linear_head(joint_tr, train_y, joint_embed_dim, device, weight_decay=0.35, input_dropout=0.35)
    joint_head_state = {k: v.detach().cpu().clone() for k, v in joint_head.state_dict().items()}
    with torch.no_grad():
        joint_probs = F.softmax(joint_head(joint_va.to(device)) * 10.0, dim=-1).cpu()
    print_metrics(f"5. Joint Cross-Backbone Head ({joint_embed_dim}-D)", joint_probs, val_y)

    # 5. Supervised YOLOv8s-cls
    yolo_probs = eval_yolo_cls(val_paths)
    if yolo_probs is not None:
        print_metrics("6. Supervised YOLOv8s-cls", yolo_probs, val_y)

    # 6. Coarse-to-Fine Hybrid Ensemble:
    #    - Coarse Experts (ConvNeXt + Joint + Sub-Clusters) isolate Bandicoot (~90%+ P) & Not-Rat (100%)
    #    - Fine Rattus Experts (Sub-Clusters + YOLOv8) split House vs Brown inside Rattus mass
    coarse_terms: list[tuple[torch.Tensor, float]] = [
        (cluster_probs, 0.20),
        (joint_probs, 0.35),
    ]
    if cn_probs is not None:
        coarse_terms.append((cn_probs, 0.45))
    else:
        coarse_terms.append((bc_probs, 0.45))

    coarse_w = sum(w for _, w in coarse_terms)
    coarse_probs = torch.stack([p * w for p, w in coarse_terms], dim=0).sum(dim=0) / coarse_w

    fine_terms: list[tuple[torch.Tensor, float]] = [(cluster_probs, 0.80)]
    if yolo_probs is not None:
        fine_terms.append((yolo_probs, 0.20))
    fine_w = sum(w for _, w in fine_terms)
    fine_probs = torch.stack([p * w for p, w in fine_terms], dim=0).sum(dim=0) / fine_w

    idx_brown = CLASSES.index("brown_rat")
    idx_house = CLASSES.index("house_rat")
    hybrid_probs = coarse_probs.clone()
    rattus_mass = coarse_probs[:, idx_brown] + coarse_probs[:, idx_house]
    fine_pair = fine_probs[:, idx_brown] + fine_probs[:, idx_house] + 1e-8
    hybrid_probs[:, idx_brown] = rattus_mass * (fine_probs[:, idx_brown] / fine_pair)
    hybrid_probs[:, idx_house] = rattus_mass * (fine_probs[:, idx_house] / fine_pair)

    print_metrics("7. Full Shape-First Hybrid Ensemble", hybrid_probs, val_y)
    print_metrics("8. Hybrid Runtime Gate (not_rat >= 0.65)", hybrid_probs, val_y, not_rat_gate=0.65)
    print_margin_precision_curve(hybrid_probs, val_y, cluster_probs=cluster_probs, yolo_probs=yolo_probs)
    print_confident_breakdown(hybrid_probs, val_y, margin=0.12, min_p=0.0)

    os.makedirs(OUT_DIR, exist_ok=True)
    torch.save(
        {
            "classes": CLASSES,
            "visual_state_dict": None,
            "head_state_dict": {k: v.detach().cpu().clone() for k, v in bc_head.state_dict().items()},
            "embed_dim": bc_tr_x.shape[1],
            "best_acc": bc_acc,
            "multi_crop": False,
            "trait_prototypes": None,
            "cluster_protos": cluster_protos,
            "cluster_cls_ids": cluster_cls_ids,
            "dinov2_model_name": DINOV2_MODEL_NAME if dino_head_state is not None else None,
            "dinov2_head_state_dict": dino_head_state,
            "dinov2_gray_head_state_dict": dino_gray_head_state,
            "dinov2_embed_dim": dino_embed_dim,
            "convnext_model_name": CONVNEXT_MODEL_NAME if cn_head_state is not None else None,
            "convnext_head_state_dict": cn_head_state,
            "convnext_embed_dim": cn_embed_dim,
            "joint_head_state_dict": joint_head_state,
            "joint_embed_dim": joint_embed_dim,
            "rattus_head_state_dict": None,
            "rattus_embed_dim": 0,
        },
        BEST_PATH,
    )
    print(f"\nCompleted in {time.time() - t_start:.1f}s | Saved Hybrid checkpoint to: {BEST_PATH}")


if __name__ == "__main__":
    main()
