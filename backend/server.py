"""
Rodent Detection & Automated Alert System - Python YOLO Backend
Built for Student Projects & Research Surveillance
"""

import os
import json
import time
import base64
import smtplib
import ssl
from collections import deque
from datetime import datetime, timedelta
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

from flask import Flask, request, jsonify
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from ultralytics import YOLO

try:
    import open_clip
except ImportError:
    open_clip = None

try:
    import timm
    import timm.data
except ImportError:
    timm = None

app = Flask(__name__)

# ==============================================================================
# PRE-DEFINED ALERT CONFIGURATION (PERSISTED IN alert_config.json)
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_FILE = os.environ.get(
    "ALERT_CONFIG_FILE", os.path.join(BASE_DIR, "alert_config.json")
)
SMTP_SENDER_EMAIL = "koturaryan@gmail.com"

def load_alert_config():
    default_config = {
        "to_email": "",
        "smtp_enabled": False,
        "smtp_server": "smtp.gmail.com",
        "smtp_port": 587,
        "smtp_user": "",
        "smtp_password": "",
        "from_email": "",
    }
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, "r") as f:
                loaded = json.load(f)
                default_config.update(loaded)
            for key in (
                "to_phone",
                "sms_enabled",
                "twilio_account_sid",
                "twilio_auth_token",
                "twilio_from_phone",
                "whatsapp_phone",
                "twilio_whatsapp_from",
                "whatsapp_enabled",
            ):
                default_config.pop(key, None)
        except Exception as e:
            print("[Config] Error loading alert_config.json:", e)
    return default_config

def save_alert_config(cfg):
    try:
        config_dir = os.path.dirname(CONFIG_FILE)
        if config_dir:
            os.makedirs(config_dir, exist_ok=True)
        with open(CONFIG_FILE, "w") as f:
            json.dump(cfg, f, indent=2)
        print("[Config] Successfully saved to alert_config.json")
    except Exception as e:
        print("[Config] Error saving alert_config.json:", e)

ALERT_CONFIG = load_alert_config()
print(f"[Config] Email alerts enabled: {ALERT_CONFIG['smtp_enabled']}")

# ==============================================================================
# YOLO MODEL INITIALIZATION (STRICT RODENT ONLY DETECTION)
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "rodent_best.pt")
FALLBACK_MODEL_PATH = os.path.join(BASE_DIR, "models", "yolov8n.pt")

if os.path.exists(MODEL_PATH):
    print(f"[YOLO Core] Loading specialized rodent model from: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)# loades cnn 
    IS_SPECIALIZED = True
else:
    print(f"[YOLO Core] Falling back to standard YOLO model: {FALLBACK_MODEL_PATH}")
    model = YOLO(FALLBACK_MODEL_PATH)
    IS_SPECIALIZED = False

print(f"[YOLO Core] Model initialized successfully! Classes: {model.names}")

SPECIES_MODEL_PATH = os.path.join(BASE_DIR, "models", "rodent_species_cls.pt")
SPECIES_DISPLAY_NAMES = {
    "house_rat": "House Rat",
    "bandicoot_rat": "Bandicoot Rat",
    "brown_rat": "Brown Rat",
    "not_rat": "Not Rat",
}
if os.path.exists(SPECIES_MODEL_PATH):
    print(f"[YOLO Stage 2] Loading species classifier from: {SPECIES_MODEL_PATH}")
    species_model = YOLO(SPECIES_MODEL_PATH)
    print(f"[YOLO Stage 2] Species classes: {species_model.names}")
else:
    print(f"[YOLO Stage 2] Classifier not found ({SPECIES_MODEL_PATH}); running Stage 1 only.")
    species_model = None

BIOCLIP_HEAD_PATH = os.path.join(BASE_DIR, "models", "bioclip_best.pt")
BIOCLIP_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
bioclip_model = None
bioclip_preprocess = None
bioclip_head = None
bioclip_classes = []
bioclip_multicrop = False
trait_prototypes = None
cluster_protos = None
cluster_cls_ids = None
dinov2_model = None
dinov2_preprocess = None
dinov2_head = None
dinov2_gray_head = None
convnext_model = None
convnext_preprocess = None
convnext_head = None
joint_head = None
joint_embed_dim = 0
rattus_head = None
rattus_embed_dim = 0


def _load_timm_backbone_and_head(model_name: str, head_state: dict, embed_dim: int, num_classes: int, label: str):
    if timm is None or not model_name or not head_state or not embed_dim:
        return None, None, None
    try:
        print(f"[{label} Stage 2] Loading {model_name} ({BIOCLIP_DEVICE})...")
        backbone = timm.create_model(model_name, pretrained=True, num_classes=0).to(BIOCLIP_DEVICE).eval()
        cfg = timm.data.resolve_model_data_config(backbone)
        tf = timm.data.create_transform(**cfg, is_training=False)
        head = nn.Linear(embed_dim, num_classes)
        head.load_state_dict(head_state)
        head = head.to(BIOCLIP_DEVICE).eval()
        print(f"[{label} Stage 2] Ready!")
        return backbone, tf, head
    except Exception as exc:
        print(f"[{label} Stage 2] Skipped ({exc}).")
        return None, None, None


if open_clip is not None and os.path.exists(BIOCLIP_HEAD_PATH):
    try:
        print(f"[BioCLIP Stage 2] Loading Hybrid Stage 2 from: {BIOCLIP_HEAD_PATH} ({BIOCLIP_DEVICE})")
        ckpt = torch.load(BIOCLIP_HEAD_PATH, map_location="cpu", weights_only=False)
        bioclip_model, _, bioclip_preprocess = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip")
        if ckpt.get("visual_state_dict"):
            bioclip_model.visual.load_state_dict(ckpt["visual_state_dict"])
        bioclip_model = bioclip_model.to(BIOCLIP_DEVICE).eval()

        bioclip_classes = [str(c).lower() for c in ckpt["classes"]]
        bioclip_head = nn.Linear(int(ckpt["embed_dim"]), len(bioclip_classes))
        bioclip_head.load_state_dict(ckpt["head_state_dict"])
        bioclip_head = bioclip_head.to(BIOCLIP_DEVICE).eval()
        bioclip_multicrop = bool(ckpt.get("multi_crop", False))

        if ckpt.get("trait_prototypes") is not None:
            trait_prototypes = ckpt["trait_prototypes"].to(BIOCLIP_DEVICE)
        if ckpt.get("cluster_protos") is not None and ckpt.get("cluster_cls_ids") is not None:
            cluster_protos = ckpt["cluster_protos"].to(BIOCLIP_DEVICE)
            cluster_cls_ids = ckpt["cluster_cls_ids"].to(BIOCLIP_DEVICE)

        dinov2_model, dinov2_preprocess, dinov2_head = _load_timm_backbone_and_head(
            ckpt.get("dinov2_model_name", ""),
            ckpt.get("dinov2_head_state_dict"),
            ckpt.get("dinov2_embed_dim", 0),
            len(bioclip_classes),
            "DINOv2",
        )
        if dinov2_model is not None and ckpt.get("dinov2_gray_head_state_dict") and ckpt.get("dinov2_embed_dim"):
            dinov2_gray_head = nn.Linear(int(ckpt["dinov2_embed_dim"]), len(bioclip_classes))
            dinov2_gray_head.load_state_dict(ckpt["dinov2_gray_head_state_dict"])
            dinov2_gray_head = dinov2_gray_head.to(BIOCLIP_DEVICE).eval()

        convnext_model, convnext_preprocess, convnext_head = _load_timm_backbone_and_head(
            ckpt.get("convnext_model_name", ""),
            ckpt.get("convnext_head_state_dict"),
            ckpt.get("convnext_embed_dim", 0),
            len(bioclip_classes),
            "ConvNeXt",
        )

        if ckpt.get("joint_head_state_dict") and ckpt.get("joint_embed_dim"):
            joint_embed_dim = int(ckpt["joint_embed_dim"])
            joint_head = nn.Linear(joint_embed_dim, len(bioclip_classes))
            joint_head.load_state_dict(ckpt["joint_head_state_dict"])
            joint_head = joint_head.to(BIOCLIP_DEVICE).eval()

        if ckpt.get("rattus_head_state_dict") and ckpt.get("rattus_embed_dim"):
            rattus_embed_dim = int(ckpt["rattus_embed_dim"])
            rattus_head = nn.Linear(rattus_embed_dim, 2)
            rattus_head.load_state_dict(ckpt["rattus_head_state_dict"])
            rattus_head = rattus_head.to(BIOCLIP_DEVICE).eval()

        print(
            f"[BioCLIP Stage 2] Ready! Classes: {bioclip_classes} "
            f"(shape_dino={dinov2_gray_head is not None}, rattus_spec={rattus_head is not None}, clusters={cluster_protos is not None})"
        )
    except Exception as exc:
        print(f"[BioCLIP Stage 2] Failed to initialize ({exc}); falling back to YOLO Stage 2.")
        bioclip_model = None
        bioclip_preprocess = None
        bioclip_head = None
        bioclip_classes = []
        bioclip_multicrop = False
        trait_prototypes = None
        cluster_protos = None
        cluster_cls_ids = None
        dinov2_model = None
        dinov2_preprocess = None
        dinov2_head = None
        dinov2_gray_head = None
        convnext_model = None
        convnext_preprocess = None
        convnext_head = None
        joint_head = None
        joint_embed_dim = 0
        rattus_head = None
        rattus_embed_dim = 0
elif os.path.exists(BIOCLIP_HEAD_PATH):
    print("[BioCLIP Stage 2] open-clip-torch not installed; using YOLO Stage 2 only.")

# In-memory history and stats database (persisted to detection_history.json)
HISTORY_FILE = os.environ.get(
    "DETECTION_HISTORY_FILE", os.path.join(BASE_DIR, "detection_history.json")
)


def load_history():
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r") as f:
                return json.load(f)
        except Exception as e:
            print("[History] Error reading file:", e)
    return []


def save_history(history):
    try:
        history_dir = os.path.dirname(HISTORY_FILE)
        if history_dir:
            os.makedirs(history_dir, exist_ok=True)
        with open(HISTORY_FILE, "w") as f:
            json.dump(history[:100], f, indent=2)
    except Exception as e:
        print("[History] Error writing file:", e)


detection_history = load_history()
total_scans_count = len(detection_history)

# De-duplication: Non-Maximum Suppression (NMS) to prevent 1 rodent detected multiple times
def nms_boxes(boxes_list, iou_thresh=0.55):
    """
    Suppresses overlapping bounding boxes so 1 single rodent is never counted multiple times.
    """
    if not boxes_list:
        return []
    sorted_boxes = sorted(boxes_list, key=lambda b: b["confidence"], reverse=True)
    selected = []

    for box in sorted_boxes:
        b = box["bbox"]
        box_coords = [b["x"], b["y"], b["x"] + b["width"], b["y"] + b["height"]]
        is_duplicate = False

        for sel in selected:
            sb = sel["bbox"]
            sel_coords = [sb["x"], sb["y"], sb["x"] + sb["width"], sb["y"] + sb["height"]]

            x1 = max(box_coords[0], sel_coords[0])
            y1 = max(box_coords[1], sel_coords[1])
            x2 = min(box_coords[2], sel_coords[2])
            y2 = min(box_coords[3], sel_coords[3])

            inter = max(0, x2 - x1) * max(0, y2 - y1)
            area1 = (box_coords[2] - box_coords[0]) * (box_coords[3] - box_coords[1])
            area2 = (sel_coords[2] - sel_coords[0]) * (sel_coords[3] - sel_coords[1])
            union = area1 + area2 - inter

            iou = inter / union if union > 0 else 0
            if iou > iou_thresh:
                is_duplicate = True
                break

        if not is_duplicate:
            selected.append(box)

    return selected


VIDEO_SCORE_HISTORY: dict[str, tuple[float, deque]] = {}


def _is_video_stream(source_name: str) -> bool:
    low = (source_name or "").lower()
    return any(tok in low for tok in ("camera", "webcam", "video", "live", "stream", "rtsp"))


def _timm_embed_and_probs(backbone, tf, head, crop_rgb: Image.Image):
    if backbone is None or tf is None or head is None:
        return None, None
    batch = torch.stack([tf(crop_rgb), tf(ImageOps.mirror(crop_rgb))], dim=0).to(BIOCLIP_DEVICE)
    with torch.no_grad():
        feats = F.normalize(backbone(batch), dim=-1)
        avg = F.normalize(feats.mean(dim=0, keepdim=True), dim=-1)
        probs = F.softmax(head(avg) * 10.0, dim=-1)[0].tolist()
    return avg, {bioclip_classes[idx]: float(probs[idx]) for idx in range(len(bioclip_classes))}


def resolve_species_from_scores(class_scores: dict[str, float], stage1_conf: float):
    top_key = max(class_scores, key=lambda k: class_scores[k])
    not_rat_score = class_scores.get("not_rat", 0.0)
    if top_key == "not_rat" and not_rat_score >= 0.65 and stage1_conf < 0.75:
        return None, round(not_rat_score * 100, 1)

    rat_scores = {k: v for k, v in class_scores.items() if k != "not_rat"}
    if not rat_scores:
        return "Rodent (Mouse/Rat)", None

    best_rat = max(rat_scores, key=lambda k: rat_scores[k])
    if best_rat in ("house_rat", "brown_rat"):
        p_house = rat_scores.get("house_rat", 0.0)
        p_brown = rat_scores.get("brown_rat", 0.0)
        if abs(p_house - p_brown) < 0.18 or max(p_house, p_brown) < 0.46:
            return "Rat (Rattus spp.)", round((p_house + p_brown) * 100, 1)

    return SPECIES_DISPLAY_NAMES.get(best_rat, best_rat.replace("_", " ").title()), round(rat_scores[best_rat] * 100, 1)


def classify_rodent_crop_scores(img_bgr, x1, y1, x2, y2, pad_ratio=0.35) -> dict[str, float] | None:
    """Compute Hybrid Stage 2 class probability dictionary across all active signals."""
    if species_model is None and bioclip_model is None:
        return None

    h, w = img_bgr.shape[:2]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    px = bw * pad_ratio
    py = bh * pad_ratio
    cx1 = max(0, int(round(x1 - px)))
    cy1 = max(0, int(round(y1 - py)))
    cx2 = min(w, int(round(x2 + px)))
    cy2 = min(h, int(round(y2 + py)))

    if (cx2 - cx1) < 8 or (cy2 - cy1) < 8:
        return None

    crop = img_bgr[cy1:cy2, cx1:cx2]
    crop_rgb = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))

    yolo_scores = None
    if species_model is not None:
        cls_res = next(iter(species_model(crop, imgsz=256, verbose=False)), None)
        probs = getattr(cls_res, "probs", None)
        if probs is not None and getattr(probs, "data", None) is not None:
            scores = probs.data.tolist()
            yolo_scores = {
                species_model.names[idx].lower(): float(scores[idx])
                for idx in range(len(scores))
            }

    avg_bc = None
    bioclip_scores = None
    if bioclip_model is not None and bioclip_preprocess is not None and bioclip_head is not None:
        views = [crop_rgb, ImageOps.mirror(crop_rgb)]
        if bioclip_multicrop:
            cw, ch = crop_rgb.size
            mx, my = round(cw * 0.09), round(ch * 0.09)
            if (cw - 2 * mx) >= 16 and (ch - 2 * my) >= 16:
                zoom = crop_rgb.crop((mx, my, cw - mx, ch - my))
                views.extend([zoom, ImageOps.mirror(zoom)])
        batch_t = torch.stack([bioclip_preprocess(v) for v in views], dim=0).to(BIOCLIP_DEVICE)
        with torch.no_grad():
            feats = F.normalize(bioclip_model.encode_image(batch_t), dim=-1)
            avg_bc = F.normalize(feats.mean(dim=0, keepdim=True), dim=-1)
            bc_probs = F.softmax(bioclip_head(avg_bc) * 10.0, dim=-1)[0].tolist()
        bioclip_scores = {
            bioclip_classes[idx]: float(bc_probs[idx])
            for idx in range(len(bioclip_classes))
        }

    avg_dino = None
    avg_dino_gray = None
    dino_scores = None
    dino_gray_scores = None
    if dinov2_model is not None and dinov2_preprocess is not None and dinov2_head is not None:
        if dinov2_gray_head is not None:
            gray_img = ImageOps.autocontrast(ImageOps.grayscale(crop_rgb), cutoff=1).convert("RGB")
            batch_d = torch.stack([
                dinov2_preprocess(crop_rgb),
                dinov2_preprocess(ImageOps.mirror(crop_rgb)),
                dinov2_preprocess(gray_img),
                dinov2_preprocess(ImageOps.mirror(gray_img)),
            ], dim=0).to(BIOCLIP_DEVICE)
            with torch.no_grad():
                d_feats = F.normalize(dinov2_model(batch_d), dim=-1)
                avg_dino = F.normalize(d_feats[:2].mean(dim=0, keepdim=True), dim=-1)
                avg_dino_gray = F.normalize(d_feats[2:].mean(dim=0, keepdim=True), dim=-1)
                d_p = F.softmax(dinov2_head(avg_dino) * 10.0, dim=-1)[0].tolist()
                dg_p = F.softmax(dinov2_gray_head(avg_dino_gray) * 10.0, dim=-1)[0].tolist()
            dino_scores = {bioclip_classes[idx]: float(d_p[idx]) for idx in range(len(bioclip_classes))}
            dino_gray_scores = {bioclip_classes[idx]: float(dg_p[idx]) for idx in range(len(bioclip_classes))}
        else:
            avg_dino, dino_scores = _timm_embed_and_probs(dinov2_model, dinov2_preprocess, dinov2_head, crop_rgb)

    avg_cn, convnext_scores = _timm_embed_and_probs(convnext_model, convnext_preprocess, convnext_head, crop_rgb)

    joint_scores = None
    if joint_head is not None and avg_bc is not None:
        j_parts = [avg_bc]
        if avg_dino is not None:
            j_parts.append(avg_dino)
        if avg_dino_gray is not None:
            j_parts.append(avg_dino_gray)
        if avg_cn is not None:
            j_parts.append(avg_cn)
        j_cat = F.normalize(torch.cat(j_parts, dim=-1), dim=-1)
        if j_cat.shape[1] == joint_embed_dim:
            with torch.no_grad():
                jp = F.softmax(joint_head(j_cat) * 10.0, dim=-1)[0].tolist()
            joint_scores = {bioclip_classes[idx]: float(jp[idx]) for idx in range(len(bioclip_classes))}

    cluster_scores = None
    shape_embed = avg_dino_gray if avg_dino_gray is not None else avg_dino
    if avg_bc is not None and cluster_protos is not None and cluster_cls_ids is not None:
        with torch.no_grad():
            if shape_embed is not None and cluster_protos.shape[1] == (avg_bc.shape[1] + shape_embed.shape[1]):
                joint = F.normalize(torch.cat([avg_bc, shape_embed], dim=-1), dim=-1)
            elif cluster_protos.shape[1] == avg_bc.shape[1]:
                joint = avg_bc
            else:
                joint = None
            if joint is not None:
                sims = joint @ cluster_protos.T
                logits = torch.stack([sims[:, cluster_cls_ids == c].max(dim=-1).values for c in range(len(bioclip_classes))], dim=-1)
                cp = F.softmax(logits * 15.0, dim=-1)[0].tolist()
                cluster_scores = {bioclip_classes[idx]: float(cp[idx]) for idx in range(len(bioclip_classes))}

    coarse_sources: list[tuple[dict[str, float], float]] = []
    if cluster_scores is not None:
        coarse_sources.append((cluster_scores, 0.20))
    if joint_scores is not None:
        coarse_sources.append((joint_scores, 0.35))
    if convnext_scores is not None:
        coarse_sources.append((convnext_scores, 0.45))

    if coarse_sources and cluster_scores is not None:
        c_w = sum(w_val for _, w_val in coarse_sources)
        c_keys = set().union(*(src.keys() for src, _ in coarse_sources))
        scores = {
            k: sum(src.get(k, 0.0) * w_val for src, w_val in coarse_sources) / c_w
            for k in c_keys
        }
        fine_sources: list[tuple[dict[str, float], float]] = [(cluster_scores, 0.80)]
        if yolo_scores is not None:
            fine_sources.append((yolo_scores, 0.20))
        f_w = sum(w_val for _, w_val in fine_sources)
        fine_scores = {
            k: sum(src.get(k, 0.0) * w_val for src, w_val in fine_sources) / f_w
            for k in ("brown_rat", "house_rat")
        }
        if "brown_rat" in scores and "house_rat" in scores:
            rattus_mass = scores["brown_rat"] + scores["house_rat"]
            fine_pair = fine_scores["brown_rat"] + fine_scores["house_rat"]
            if fine_pair > 1e-8:
                scores["brown_rat"] = rattus_mass * (fine_scores["brown_rat"] / fine_pair)
                scores["house_rat"] = rattus_mass * (fine_scores["house_rat"] / fine_pair)
        return scores

    weighted_sources: list[tuple[dict[str, float], float]] = []
    if bioclip_scores is not None:
        weighted_sources.append((bioclip_scores, 0.25 if dino_scores is not None else 0.40))
    if dino_scores is not None:
        weighted_sources.append((dino_scores, 0.30))
    if cluster_scores is not None:
        weighted_sources.append((cluster_scores, 0.20))
    if convnext_scores is not None:
        weighted_sources.append((convnext_scores, 0.15 if dino_scores is not None else 0.35))
    if yolo_scores is not None:
        weighted_sources.append((yolo_scores, 0.10 if dino_scores is not None else 0.25))

    if not weighted_sources:
        return None

    total_w = sum(w_val for _, w_val in weighted_sources)
    all_keys = set().union(*(src.keys() for src, _ in weighted_sources))
    scores = {
        k: sum(src.get(k, 0.0) * w_val for src, w_val in weighted_sources) / total_w
        for k in all_keys
    }

    return scores


def classify_rodent_crop(img_bgr, x1, y1, x2, y2, stage1_conf, pad_ratio=0.35):
    """
    Run Hybrid Stage 2 classifier (BioCLIP + DINOv2 + Unsupervised Sub-Clusters +
    ConvNeXt + YOLOv8 + Trait Text) on a padded Stage 1 crop.
    """
    class_scores = classify_rodent_crop_scores(img_bgr, x1, y1, x2, y2, pad_ratio=pad_ratio)
    if class_scores is None:
        return "Rodent (Mouse/Rat)", None
    return resolve_species_from_scores(class_scores, stage1_conf)

# ==============================================================================
# EMAIL ALERT DISPATCHER
# ==============================================================================
def send_email_alert(recipient_email, incident_data):
    """
    Sends an automated email alarm when a rodent is detected.
    """
    timestamp = incident_data.get("timestamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    confidence = incident_data.get("confidence", 0)
    source = incident_data.get("source", "Camera Feed")
    count = incident_data.get("count", 1)

    subject = f"🚨 ALERT: Rodent Detected! ({count} detected at {timestamp})"

    body = f"""
==================================================
   RODENT DETECTION SYSTEM - EMERGENCY ALARM
==================================================

Target Status : RODENT DETECTED!
Rodents Count : {count}
Confidence    : {confidence}%
Timestamp     : {timestamp}
Source Stream : {source}

Action Required:
A rodent (mouse/rat) was detected in the surveillance area.
Immediate inspection or pest trap deployment is advised.

--------------------------------------------------
Student Project: Automated Rodent Vision Sentinel
==================================================
"""

    cfg = load_alert_config()
    recipient = (recipient_email or "").strip()
    user = SMTP_SENDER_EMAIL
    pwd = (cfg.get("smtp_password") or "").replace(" ", "").strip()
    server_addr = (cfg.get("smtp_server") or "smtp.gmail.com").strip()
    raw_port = cfg.get("smtp_port")
    try:
        port = int(str(raw_port).strip()) if raw_port not in (None, "") else 587
    except (TypeError, ValueError):
        port = 587

    if not recipient:
        print("[EMAIL SKIPPED] No recipient email configured.")
        return {
            "status": "simulated",
            "detail": "No receiving email address configured. Set one in Email settings."
        }

    if user and pwd and "your_" not in user.lower() and "your_" not in pwd.lower():
        try:
            msg = MIMEMultipart()
            msg["From"] = f"Rodent Sentinel System <{user}>"
            msg["To"] = recipient
            msg["Subject"] = subject
            msg.attach(MIMEText(body, "plain"))

            context = ssl.create_default_context()
            with smtplib.SMTP(server_addr, port, timeout=12) as server:
                server.ehlo()
                server.starttls(context=context)
                server.ehlo()
                try:
                    server.login(user, pwd)
                except Exception as login_err:
                    print(f"[EMAIL AUTH REJECTED ❌] Google rejected credentials for {user}: {login_err}")
                    return {
                        "status": "error",
                        "detail": f"Gmail rejected App Password (535 Bad Credentials). Google App Password was not accepted for {user}. Please generate a new 16-character App Password at https://myaccount.google.com/apppasswords (ensure 2-Step Verification is turned ON)."
                    }
                server.send_message(msg)

            print(f"[EMAIL SENT ✅] Successfully sent alert email to: {recipient}")
            return {"status": "sent", "detail": f"Dispatched to {recipient}"}
        except Exception as err:
            print(f"[EMAIL ERROR ❌] Failed to send email via SMTP: {err}")
            return {"status": "error", "detail": str(err)}
    else:
        print(f"[EMAIL SIMULATED 🔔] To: {recipient} | Subject: {subject}")
        return {
            "status": "simulated",
            "detail": f"Simulated email sent to pre-defined address: {recipient} (Configure SMTP in alert_config.json to send live)"
        }


# ==============================================================================
# FLASK CORS HEADERS
# ==============================================================================
@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
    return response


# ==============================================================================
# API ROUTES
# ==============================================================================
@app.route("/api/health", methods=["GET"])
def health():
    cfg = load_alert_config()
    if bioclip_model is not None and species_model is not None:
        m_type = "2-Stage Rodent + BioCLIP/YOLO Ensemble"
    elif bioclip_model is not None or species_model is not None:
        m_type = "2-Stage Rodent + Species Classifier"
    elif IS_SPECIALIZED:
        m_type = "Specialized Rodent YOLO"
    else:
        m_type = "Standard YOLO (Filtered)"

    return jsonify({
        "status": "ok",
        "service": "Rodent Detection Python YOLO Backend",
        "model_type": m_type,
        "model_file": os.path.basename(MODEL_PATH if IS_SPECIALIZED else FALLBACK_MODEL_PATH),
        "species_classifier": (species_model is not None) or (bioclip_model is not None),
        "bioclip_loaded": bioclip_model is not None,
        "species_classes": bioclip_classes if bioclip_model is not None else (list(species_model.names.values()) if species_model is not None else []),
        "classes": list(model.names.values()),
        "configured_email": cfg.get("to_email", ""),
    })


@app.route("/api/config", methods=["GET", "POST"])
def config_route():
    global ALERT_CONFIG
    ALERT_CONFIG = load_alert_config()
    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        for key in ["to_email", "smtp_server", "smtp_port"]:
            if key in data and data[key] is not None:
                ALERT_CONFIG[key] = data[key]
        if data.get("smtp_password"):
            ALERT_CONFIG["smtp_password"] = data["smtp_password"]

        save_alert_config(ALERT_CONFIG)
        print(
            f"[Config Saved ✅] Alert Email: {ALERT_CONFIG['to_email']}, "
            f"Sender: {SMTP_SENDER_EMAIL}"
        )
        return jsonify({
            "status": "updated",
            "config": {
                "to_email": ALERT_CONFIG["to_email"],
                "smtp_user": SMTP_SENDER_EMAIL,
                "has_smtp_password": bool(ALERT_CONFIG.get("smtp_password")),
                "smtp_configured": bool(SMTP_SENDER_EMAIL and ALERT_CONFIG.get("smtp_password")),
            }
        })

    return jsonify({
        "to_email": ALERT_CONFIG["to_email"],
        "smtp_user": SMTP_SENDER_EMAIL,
        "has_smtp_password": bool(ALERT_CONFIG.get("smtp_password")),
        "smtp_configured": bool(SMTP_SENDER_EMAIL and ALERT_CONFIG.get("smtp_password")),
    })


@app.route("/api/test-alert", methods=["POST"])
def test_alert():
    """Manual button to trigger a configured email test alert."""
    cfg = load_alert_config()
    test_incident = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "confidence": 98.5,
        "source": "Manual Test Alarm",
        "count": 1
    }
    email_res = send_email_alert(cfg["to_email"], test_incident)

    return jsonify({
        "status": "success",
        "message": "Test email dispatched",
        "email": email_res,
        "target_email": cfg["to_email"],
    })


@app.route("/api/test-email", methods=["POST"])
def test_email():
    """Send a test email without triggering the siren."""
    cfg = load_alert_config()
    test_incident = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "confidence": 98.5,
        "source": "Manual Email Test",
        "count": 1
    }
    email_result = send_email_alert(cfg["to_email"], test_incident)
    return jsonify({
        "status": email_result["status"],
        "email": email_result,
        "target_email": cfg["to_email"]
    }), 200 if email_result["status"] == "sent" else 502


@app.route("/api/detect", methods=["POST"])
def detect_route():
    """
    Main detection endpoint:
    Workflow:
      1. Receive image
      2. Run YOLO inference with NMS de-duplication
      3. STRICT RODENT ONLY filter:
         - If rodent detected: return 'Rodent Detected!' + trigger email alarm
         - If NO rodent: return 'No Rodent Detected'
    """
    global total_scans_count, detection_history

    total_scans_count += 1
    try:
        confidence_threshold = float(request.args.get("threshold", 0.35))
    except (TypeError, ValueError):
        return jsonify({"error": "Invalid threshold parameter"}), 400
    confidence_threshold = max(0.01, min(0.99, confidence_threshold))

    img = None
    source_name = "User Upload"
    json_data = request.get_json(silent=True)

    if "file" in request.files:
        file = request.files["file"]
        file_bytes = np.frombuffer(file.read(), np.uint8)
        if file_bytes.size > 0:
            img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        source_name = file.filename or "Uploaded File"
    elif isinstance(json_data, dict) and "image" in json_data:
        data_url = str(json_data["image"] or "")
        source_name = json_data.get("source", "Camera / Upload")
        if "," in data_url:
            data_url = data_url.split(",", 1)[1]
        try:
            img_bytes = base64.b64decode(data_url)
            np_arr = np.frombuffer(img_bytes, np.uint8)
            if np_arr.size > 0:
                img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        except Exception:
            return jsonify({"error": "Invalid base64 image data"}), 400

    if img is None:
        return jsonify({"error": "No valid image provided"}), 400

    orig_h, orig_w = img.shape[:2]

    # Run YOLO with IoU suppression to prevent duplicate candidate boxes while keeping adjacent rats
    results = model(img, conf=confidence_threshold, iou=0.60)
    first_res = next(iter(results), None)
    boxes = getattr(first_res, "boxes", None) or []

    raw_rodents = []
    for box in boxes:
        cls_id = int(box.cls[0])
        cls_name = model.names[cls_id].lower()
        conf = float(box.conf[0])

        is_rodent = False
        if IS_SPECIALIZED:
            if cls_name in ["mouse", "rat", "rodent"]:
                is_rodent = True
        else:
            if cls_name == "mouse":
                is_rodent = True

        # STRICT FILTER: ignore dogs, cats, humans, chairs, etc.
        if cls_name in ["dog", "cat", "person", "bird", "horse", "cow", "chair", "bed", "couch"]:
            is_rodent = False

        if is_rodent and conf >= confidence_threshold:
            xyxy = box.xyxy[0].tolist()
            x1, y1, x2, y2 = xyxy
            raw_rodents.append({
                "class": "Rodent (Mouse/Rat)",
                "confidence": round(conf * 100, 1),
                "raw_confidence": conf,
                "bbox": {
                    "x": round(x1),
                    "y": round(y1),
                    "width": round(x2 - x1),
                    "height": round(y2 - y1)
                }
            })

    # Apply NMS to deduplicate same-rat boxes while keeping side-by-side rats separate
    rodents_found = nms_boxes(raw_rodents, iou_thresh=0.55)

    # Stage 2 species classification + false-positive filtering (with temporal video frame voting)
    if (species_model is not None or bioclip_model is not None) and rodents_found:
        is_stream = _is_video_stream(source_name)
        now_ts = time.time()
        verified_rodents = []
        for idx_box, item in enumerate(rodents_found):
            b = item["bbox"]
            scores = classify_rodent_crop_scores(
                img,
                b["x"],
                b["y"],
                b["x"] + b["width"],
                b["y"] + b["height"],
            )
            if scores is None:
                species_label, sp_conf = "Rodent (Mouse/Rat)", None
            else:
                if is_stream and idx_box == 0:
                    last_ts, buf = VIDEO_SCORE_HISTORY.get(source_name, (0.0, deque(maxlen=5)))
                    if (now_ts - last_ts) > 3.0:
                        buf.clear()
                    buf.append(scores)
                    VIDEO_SCORE_HISTORY[source_name] = (now_ts, buf)
                    all_k = set().union(*(s.keys() for s in buf))
                    scores = {k: sum(s.get(k, 0.0) for s in buf) / len(buf) for k in all_k}
                species_label, sp_conf = resolve_species_from_scores(scores, item["raw_confidence"])

            if species_label is None:
                print(
                    f"[Stage 2 Filter] Dropped Stage 1 box ({item['confidence']}%) "
                    f"-> Not Rat ({sp_conf}%)"
                )
                continue
            item["class"] = species_label
            if sp_conf is not None:
                item["species_confidence"] = sp_conf
            verified_rodents.append(item)
        rodents_found = verified_rodents

    current_time_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    has_rodent = len(rodents_found) > 0

    if has_rodent:
        top_rodent = max(rodents_found, key=lambda r: r["confidence"])
        top_conf = top_rodent["confidence"]

        # Create thumbnail snapshot for history
        scale = min(1.0, 320 / max(1, orig_w))
        thumb_w, thumb_h = max(1, int(orig_w * scale)), max(1, int(orig_h * scale))
        thumb_img = cv2.resize(img, (thumb_w, thumb_h))

        for r in rodents_found:
            bx = int(r["bbox"]["x"] * scale)
            by = int(r["bbox"]["y"] * scale)
            bw = int(r["bbox"]["width"] * scale)
            bh = int(r["bbox"]["height"] * scale)
            cv2.rectangle(thumb_img, (bx, by), (bx + bw, by + bh), (0, 0, 255), 2)

        _, buf = cv2.imencode(".jpg", thumb_img, [cv2.IMWRITE_JPEG_QUALITY, 70])
        thumb_b64 = "data:image/jpeg;base64," + base64.b64encode(buf).decode("utf-8")

        cfg = load_alert_config()
        incident = {
            "id": f"RODENT-{int(time.time() * 1000)}",
            "status": "Rodent Detected!",
            "has_rodent": True,
            "count": len(rodents_found),
            "confidence": top_conf,
            "timestamp": current_time_str,
            "hour": datetime.now().strftime("%H:00"),
            "date": datetime.now().strftime("%Y-%m-%d"),
            "source": source_name,
            "detections": rodents_found,
            "snapshot": thumb_b64,
            "alarm_sent_to": {
                "email": cfg.get("to_email", "")
            }
        }

        email_result = send_email_alert(cfg.get("to_email", ""), incident)
        incident["email_result"] = email_result

        # Save to history
        detection_history.insert(0, incident)
        del detection_history[100:]
        save_history(detection_history)

        return jsonify({
            "status": "rodent_detected",
            "message": "Rodent Detected!",
            "has_rodent": True,
            "count": len(rodents_found),
            "confidence": top_conf,
            "timestamp": current_time_str,
            "image_width": orig_w,
            "image_height": orig_h,
            "detections": rodents_found,
            "alarm_status": {
                "email": email_result,
                "sent_to_email": cfg.get("to_email", "")
            }
        })
    else:
        return jsonify({
            "status": "no_rodent",
            "message": "No Rodent Detected",
            "has_rodent": False,
            "count": 0,
            "confidence": 0,
            "timestamp": current_time_str,
            "image_width": orig_w,
            "image_height": orig_h,
            "detections": []
        })


@app.route("/api/history", methods=["GET"])
def history_route():
    return jsonify({
        "total_records": len(detection_history),
        "history": detection_history
    })


@app.route("/api/history/clear", methods=["POST"])
@app.route("/api/reset-count", methods=["POST"])
def reset_counts():
    """Completely resets the rodent detected counts and history to 0."""
    global detection_history, total_scans_count
    detection_history = []
    total_scans_count = 0
    save_history([])
    print("[RESET ✅] All rodent counts, scans, and detection history have been reset to 0.")
    return jsonify({
        "status": "reset",
        "message": "Rodent count and history reset to 0",
        "total_detected": 0,
        "total_scans": 0,
        "history": []
    })


@app.route("/api/stats", methods=["GET"])
def stats_route():
    total_detected = sum(item.get("count", 1) for item in detection_history if item.get("has_rodent"))
    now = datetime.now()
    current_hour = now.replace(minute=0, second=0, microsecond=0)
    hour_starts = [current_hour - timedelta(hours=offset) for offset in range(23, -1, -1)]
    hourly_counts = {hour: 0 for hour in hour_starts}
    today = now.date()
    date_starts = [today - timedelta(days=offset) for offset in range(6, -1, -1)]
    daily_counts = {day: 0 for day in date_starts}

    for item in detection_history:
        if not item.get("has_rodent"):
            continue
        detected_at = None
        timestamp = item.get("timestamp")
        if timestamp:
            try:
                detected_at = datetime.fromisoformat(str(timestamp)).replace(tzinfo=None)
            except ValueError:
                pass
        if detected_at is None and item.get("date"):
            try:
                hour = str(item.get("hour", "00:00")).split(":")[0]
                detected_at = datetime.strptime(
                    f"{item['date']} {hour}:00", "%Y-%m-%d %H:%M"
                )
            except (TypeError, ValueError):
                continue
        if detected_at is None:
            continue

        hour_bucket = detected_at.replace(minute=0, second=0, microsecond=0)
        if hour_bucket in hourly_counts:
            hourly_counts[hour_bucket] += item.get("count", 1)
        if detected_at.date() in daily_counts:
            daily_counts[detected_at.date()] += item.get("count", 1)

    hourly_chart = [
        {
            "label": hour.strftime("%H"),
            "title": hour.strftime("%H:00"),
            "count": hourly_counts[hour],
        }
        for hour in hour_starts
    ]
    daily_chart = [
        {
            "label": day.strftime("%b %d"),
            "title": day.strftime("%Y-%m-%d"),
            "count": daily_counts[day],
        }
        for day in date_starts
    ]

    return jsonify({
        "total_detected": total_detected,
        "total_scans": total_scans_count,
        "incident_count": len(detection_history),
        "last_detected_time": detection_history[0]["timestamp"] if detection_history else "None Yet",
        "hourly_chart": hourly_chart,
        "daily_chart": daily_chart
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5001))
    print(f"\n==========================================================")
    print(f"🐀 Rodent Detection & Alert System (Python YOLO Backend)")
    print(f"==========================================================")
    print(f"• Pre-defined Alert Email: {ALERT_CONFIG['to_email']}")
    print(f"• YOLO Model: {'Specialized Rodent weights' if IS_SPECIALIZED else 'Standard YOLO'}")
    print(f"• Server running on: http://localhost:{port}")
    print(f"==========================================================\n")
    app.run(host="0.0.0.0", port=port, debug=False)
