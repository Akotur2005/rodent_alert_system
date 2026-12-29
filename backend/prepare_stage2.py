"""
Build a clean, class-balanced Stage 2 Species + False-Positive Filter dataset:
  backend/stage2_dataset/
    train/{house_rat,bandicoot_rat,brown_rat,not_rat}/
    val/{house_rat,bandicoot_rat,brown_rat,not_rat}/

Key upgrades:
  - Uses Research-Grade iNaturalist + curated Wikimedia for house_rat & brown_rat
    (dropping noisier unverified GBIF/WikiCat uploads that swap brown morphs).
  - Pulls multi-angle photos per observation for bandicoot_rat (Bandicota indica,
    bengalensis, savilei, Bandicota genus, Nesokia indica) and splits 80/20 strictly
    by observation group ID so zero individuals leak across train & val.
  - Restores crisp Stage 1 crop quality (conf >= 0.53, box >= 80px, area >= 4%,
    sharpness >= 58) while keeping the true grayscale check (chroma_diff >= 2.0)
    so real dark Black/House Rats are preserved and blurry blobs don't drop not_rat
    precision.
"""
import json
import os
import random
import shutil
import threading
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import cv2
import numpy as np
from ultralytics import YOLO

try:
    import requests
except ImportError:
    requests = None

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STAGE1_MODEL_PATH = os.path.join(BASE_DIR, "models", "rodent_best.pt")
STAGE1_CLEAN_DIR = os.path.join(BASE_DIR, "stage1_clean")
STAGE2_DIR = os.path.join(BASE_DIR, "stage2_dataset")
STAGE2_TMP_DIR = os.path.join(BASE_DIR, "stage2_dataset_tmp")
STAGE2_WIDE_DIR = os.path.join(BASE_DIR, "stage2_dataset_wide")

USER_AGENT = "RodentSentinelStage2Prep/3.1 (https://localhost; educational research)"
_THREAD_LOCAL = threading.local()

SPECIES_SOURCES = {
    "house_rat": {
        "max_photos_per_obs": 1,
        "alive_only": True,
        "strict_id": True,
        "strict_framing": True,
        "inat": [("Rattus rattus", 1800, "research")],
        "gbif": [],
        "wiki": [("Rattus rattus", 60)],
        "wiki_cat": [],
    },
    "bandicoot_rat": {
        "max_photos_per_obs": 4,
        "alive_only": False,
        "strict_id": False,
        "strict_framing": False,
        "inat": [
            ("Bandicota indica", 750, "research,needs_id"),
            ("Bandicota bengalensis", 350, "research,needs_id"),
            ("Bandicota savilei", 100, "research,needs_id"),
            ("Bandicota", 400, "research,needs_id"),
            ("Nesokia indica", 200, "research"),
        ],
        "gbif": [
            ("Bandicota indica", 250),
            ("Bandicota bengalensis", 200),
            ("Bandicota", 200),
            ("Nesokia indica", 150),
        ],
        "wiki": [
            ("Bandicota indica", 60),
            ("Bandicota bengalensis", 60),
            ("Bandicota", 60),
            ("Lesser bandicoot rat", 60),
            ("Greater bandicoot rat", 60),
            ("Indian mole rat", 60),
            ("Nesokia indica", 60),
        ],
        "wiki_cat": [("Bandicota", 100), ("Bandicota_indica", 80), ("Bandicota_bengalensis", 80), ("Nesokia_indica", 80)],
    },
    "brown_rat": {
        "max_photos_per_obs": 1,
        "alive_only": True,
        "strict_id": True,
        "strict_framing": True,
        "inat": [("Rattus norvegicus", 1800, "research")],
        "gbif": [],
        "wiki": [("Rattus norvegicus", 60)],
        "wiki_cat": [],
    },
}

DEAD_OR_JUNK_WORDS = (
    "dead", "roadkill", "killed", "carcass", "corpse", "mortalit",
    "skull", "skeleton", "bones", "teeth", "tooth", "taxidermy",
    "specimen", "museum", "map", "distribution", "diagram", "drawing",
    "illustration", "range", "stamp", "coin", "logo", "chart", "trap",
)

PET_OR_CLOSEUP_WORDS = (
    "pet ", "fancy rat", "hooded", "albino", "feeder", "cage",
    "laboratory", "lab rat", "domesticated",
)

NON_RAT_TAXA = [
    ("Felis catus", 100, "research"),
    ("Canis familiaris", 100, "research"),
    ("Columba livia", 70, "research"),
    ("Sciurus", 60, "research"),
]


def _get_session():
    if requests is None:
        return None
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update({"User-Agent": USER_AGENT})
        _THREAD_LOCAL.session = sess
    return sess


def http_get_bytes(url: str, timeout: int = 14, retries: int = 3) -> bytes:
    last_exc: Exception | None = None
    sess = _get_session()
    for attempt in range(retries):
        try:
            if sess is not None:
                resp = sess.get(url, timeout=timeout)
                resp.raise_for_status()
                return resp.content
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(1.2 * (attempt + 1))
    assert last_exc is not None
    raise last_exc


def decode_bgr(raw_bytes: bytes) -> np.ndarray | None:
    arr = np.frombuffer(raw_bytes, np.uint8)
    if arr.size == 0:
        return None
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None or min(img.shape[:2]) < 120:
        return None
    return img


def image_dhash(img_bgr: np.ndarray) -> int:
    gray = cv2.cvtColor(cv2.resize(img_bgr, (9, 8)), cv2.COLOR_BGR2GRAY)
    diff = gray[:, 1:] > gray[:, :-1]
    return sum(1 << i for i, v in enumerate(diff.flatten()) if v)


def has_junk_text(text: str) -> bool:
    low = text.lower()
    return any(w in low for w in DEAD_OR_JUNK_WORDS)


def fetch_inaturalist_photos(
    taxon_name: str,
    target_count: int,
    quality_grade: str = "research",
    max_per_obs: int = 1,
    alive_only: bool = False,
    strict_id: bool = False,
) -> list[tuple[str, str]]:
    """Return list of (obs_group_id, url). Enforces wild consensus IDs when strict_id=True."""
    items: list[tuple[str, str]] = []
    seen_urls: set[str] = set()
    allowed_genera = {"rattus"} if "rattus" in taxon_name.lower() else {"bandicota", "nesokia"}
    if any(k in taxon_name.lower() for k in ("felis", "canis", "columba", "sciurus")):
        allowed_genera = {taxon_name.split()[0].lower()}

    if strict_id:
        passes = [
            ({"term_id": "17", "term_value_id": "18", "captive": "false", "identifications": "most_agree"}, 2, False),
            ({"term_id_or_unknown": "17", "without_term_value_id": "19", "captive": "false", "identifications": "most_agree"}, 2, False),
            ({"term_id_or_unknown": "17", "without_term_value_id": "19", "captive": "false", "identifications": "most_agree"}, 1, True),
        ]
    elif alive_only:
        passes = [
            ({"term_id": "17", "term_value_id": "18"}, 0, False),
            ({"term_id_or_unknown": "17", "without_term_value_id": "19"}, 0, False),
        ]
    else:
        passes = [({"term_id_or_unknown": "17", "without_term_value_id": "19"}, 0, False)]

    for extra_params, min_agree, only_if_short in passes:
        if len(items) >= target_count:
            break
        if only_if_short and len(items) >= 400:
            break
        consec_fail = 0
        for page in range(1, 25):
            if len(items) >= target_count:
                break
            params = {
                "taxon_name": taxon_name,
                "photos": "true",
                "quality_grade": quality_grade,
                "per_page": "100",
                "page": str(page),
                "order": "votes",
                **extra_params,
            }
            api_url = "https://api.inaturalist.org/v1/observations?" + urllib.parse.urlencode(params)
            try:
                data = json.loads(http_get_bytes(api_url, timeout=15, retries=3).decode("utf-8"))
                consec_fail = 0
                results = data.get("results", [])
                if not results:
                    break
                for obs in results:
                    obs_taxon = str(obs.get("taxon", {}).get("name", "")).lower()
                    if not any(g in obs_taxon for g in allowed_genera):
                        continue
                    if strict_id:
                        if obs.get("captive"):
                            continue
                        if int(obs.get("num_identification_disagreements") or 0) > 0:
                            continue
                        if int(obs.get("num_identification_agreements") or 0) < min_agree:
                            continue
                    desc = f"{obs.get('description') or ''} {' '.join(obs.get('tags') or [])}"
                    if has_junk_text(desc):
                        continue
                    if strict_id and any(w in desc.lower() for w in PET_OR_CLOSEUP_WORDS):
                        continue
                    if any(
                        ann.get("controlled_value_id") == 19
                        or "dead" in str(ann.get("controlled_value", {}).get("label", "")).lower()
                        for ann in (obs.get("annotations") or [])
                    ):
                        continue

                    obs_id = obs.get("id") or obs.get("uuid") or len(items)
                    group_key = f"inat_{obs_id}"
                    for photo in obs.get("photos", [])[:max_per_obs]:
                        u = photo.get("url", "")
                        if not u:
                            continue
                        med_url = u.replace("square.", "medium.")
                        if med_url not in seen_urls:
                            seen_urls.add(med_url)
                            items.append((group_key, med_url))
                            if len(items) >= target_count:
                                break
                total_results = int(data.get("total_results") or 0)
                if total_results > 0 and page * 100 >= total_results:
                    break
            except Exception as exc:
                consec_fail += 1
                print(f"  [Warn] iNaturalist page {page} failed ({taxon_name}): {exc}")
                if consec_fail >= 3:
                    print(f"  [Warn] Stopping {taxon_name} early after {consec_fail} consecutive errors.")
                    break
                time.sleep(2.5)
            time.sleep(0.45)
    return items


def fetch_gbif_photos(scientific_name: str, target_count: int, max_per_occ: int = 2) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    seen_urls: set[str] = set()
    allowed = {"bandicota", "nesokia"}

    for offset in range(0, 800, 100):
        if len(items) >= target_count:
            break
        params = {
            "scientificName": scientific_name,
            "mediaType": "StillImage",
            "basisOfRecord": "HUMAN_OBSERVATION",
            "limit": "100",
            "offset": str(offset),
        }
        api_url = "https://api.gbif.org/v1/occurrence/search?" + urllib.parse.urlencode(params)
        try:
            data = json.loads(http_get_bytes(api_url).decode("utf-8"))
            results = data.get("results", [])
            if not results:
                break
            for occ in results:
                sp = f"{occ.get('species', '')} {occ.get('genus', '')}".lower()
                if not any(g in sp for g in allowed):
                    continue
                remarks = str(occ.get("occurrenceRemarks") or "")
                if has_junk_text(remarks):
                    continue
                occ_key = occ.get("key") or len(items)
                group_key = f"gbif_{occ_key}"
                for m in occ.get("media", [])[:max_per_occ]:
                    if m.get("type") != "StillImage":
                        continue
                    u = str(m.get("identifier", ""))
                    if not u.startswith(("http://", "https://")) or "inaturalist" in u.lower():
                        continue
                    if u not in seen_urls:
                        seen_urls.add(u)
                        items.append((group_key, u))
                        if len(items) >= target_count:
                            break
        except Exception as exc:
            print(f"  [Warn] GBIF offset {offset} failed ({scientific_name}): {exc}")
            time.sleep(0.3)
        time.sleep(0.15)
    return items


def fetch_wikimedia_photos(query: str, target_count: int) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    params = {
        "action": "query",
        "generator": "search",
        "gsrnamespace": "6",
        "gsrsearch": f"{query} filetype:bitmap",
        "gsrlimit": str(min(50, target_count + 20)),
        "prop": "imageinfo",
        "iiprop": "url|mime",
        "iiurlwidth": "640",
        "format": "json",
    }
    api_url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(params)
    try:
        data = json.loads(http_get_bytes(api_url).decode("utf-8"))
        pages = data.get("query", {}).get("pages", {})
        for idx, page in enumerate(pages.values()):
            title = str(page.get("title", ""))
            if has_junk_text(title):
                continue
            for info in page.get("imageinfo", []):
                mime = str(info.get("mime", ""))
                if mime not in ("image/jpeg", "image/png", "image/webp"):
                    continue
                u = info.get("thumburl") or info.get("url")
                if u:
                    items.append((f"wiki_{hash(u) & 0xFFFFFFFF}_{idx}", u))
                    break
            if len(items) >= target_count:
                break
    except Exception as exc:
        print(f"  [Warn] Wikimedia query failed ({query}): {exc}")
    time.sleep(0.25)
    return items


def fetch_wikimedia_category(category_name: str, target_count: int) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    gcmcontinue = None
    while len(items) < target_count:
        params = {
            "action": "query",
            "generator": "categorymembers",
            "gcmtitle": f"Category:{category_name}",
            "gcmtype": "file",
            "gcmlimit": "50",
            "prop": "imageinfo",
            "iiprop": "url|mime",
            "iiurlwidth": "640",
            "format": "json",
        }
        if gcmcontinue:
            params["gcmcontinue"] = gcmcontinue
        api_url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(params)
        try:
            data = json.loads(http_get_bytes(api_url).decode("utf-8"))
            pages = data.get("query", {}).get("pages", {})
            if not pages:
                break
            for idx, page in enumerate(pages.values()):
                title = str(page.get("title", ""))
                if has_junk_text(title):
                    continue
                for info in page.get("imageinfo", []):
                    mime = str(info.get("mime", ""))
                    if mime not in ("image/jpeg", "image/png", "image/webp"):
                        continue
                    u = info.get("thumburl") or info.get("url")
                    if u:
                        items.append((f"wikicat_{hash(u) & 0xFFFFFFFF}_{idx}", u))
                        break
                if len(items) >= target_count:
                    break
            gcmcontinue = data.get("continue", {}).get("gcmcontinue")
            if not gcmcontinue:
                break
        except Exception as exc:
            print(f"  [Warn] Wikimedia category failed ({category_name}): {exc}")
            break
        time.sleep(0.25)
    return items


def extract_quality_rat_crop(
    img: np.ndarray,
    xyxy: list[float],
    pad_ratio: float = 0.35,
    strict_framing: bool = False,
) -> np.ndarray | None:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = xyxy
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)

    min_box = 90 if strict_framing else 80
    if bw < min_box or bh < min_box:
        return None
    area_frac = (bw * bh) / max(1.0, w * h)
    if area_frac < (0.05 if strict_framing else 0.04):
        return None
    if strict_framing:
        if area_frac > 0.62:
            return None
        margin = max(4.0, 0.015 * min(w, h))
        edge_touches = (
            int(x1 <= margin)
            + int(y1 <= margin)
            + int(x2 >= w - margin)
            + int(y2 >= h - margin)
        )
        if edge_touches >= 3:
            return None
    if max(bw / bh, bh / bw) > 3.2:
        return None

    px = bw * pad_ratio
    py = bh * pad_ratio
    cx1 = max(0, round(x1 - px))
    cy1 = max(0, round(y1 - py))
    cx2 = min(w, round(x2 + px))
    cy2 = min(h, round(y2 + py))
    crop = img[cy1:cy2, cx1:cx2]
    if min(crop.shape[:2]) < 100:
        return None

    # True grayscale check: drops B&W IR night-vision frames while keeping dark/black House Rats
    b, g, r = cv2.split(crop.astype(np.float32))
    chroma_diff = float(np.maximum(np.abs(r - g), np.abs(g - b)).mean())
    if chroma_diff < 2.0:
        return None

    # Skip blurry out-of-focus silhouettes that cause not_rat false rejections
    sharpness = float(cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
    min_sharp = 70.0 if strict_framing else 58.0
    if sharpness < min_sharp:
        return None

    return crop


def save_crop(img_bgr: np.ndarray, out_path: str, max_side: int = 384) -> None:
    h, w = img_bgr.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        img_bgr = cv2.resize(img_bgr, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    cv2.imwrite(out_path, img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])


def collect_species_crops(
    stage1_model: YOLO, species_key: str, cfg: dict
) -> list[tuple[str, np.ndarray]]:
    print(f"\n=== Collecting clean grouped crops: {species_key} ===", flush=True)
    max_per_obs = int(cfg.get("max_photos_per_obs", 1))
    source_items: list[tuple[str, str, str]] = []  # (db_name, group_key, url)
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
        u = fetch_inaturalist_photos(
            taxon,
            n,
            qg,
            max_per_obs=max_per_obs,
            alive_only=bool(cfg.get("alive_only", False)),
            strict_id=bool(cfg.get("strict_id", False)),
        )
        cnt = _add("inat", u)
        print(f"  [iNat]      {taxon}: {cnt} URLs", flush=True)

    for taxon, n in cfg["gbif"]:
        u = fetch_gbif_photos(taxon, n, max_per_occ=2)
        cnt = _add("gbif", u)
        print(f"  [GBIF]      {taxon}: {cnt} URLs", flush=True)

    for query, n in cfg["wiki"]:
        u = fetch_wikimedia_photos(query, n)
        cnt = _add("wiki", u)
        print(f"  [Wikimedia] {query}: {cnt} URLs", flush=True)

    for cat, n in cfg.get("wiki_cat", []):
        u = fetch_wikimedia_category(cat, n)
        cnt = _add("wiki", u)
        print(f"  [WikiCat]   {cat}: {cnt} URLs", flush=True)

    random.Random(202).shuffle(source_items)
    crops: list[tuple[str, np.ndarray]] = []
    seen_hashes: set[int] = set()
    db_counts = {"inat": 0, "gbif": 0, "wiki": 0}

    def _download_one(item: tuple[str, str, str]) -> tuple[str, str, np.ndarray | None]:
        db_name, gkey, url = item
        try:
            return db_name, gkey, decode_bgr(http_get_bytes(url, timeout=6))
        except Exception:
            return db_name, gkey, None

    batch_size = 64
    processed = 0
    for start in range(0, len(source_items), batch_size):
        if len(crops) >= 520:
            break
        chunk = source_items[start:start + batch_size]
        with ThreadPoolExecutor(max_workers=16) as pool:
            futures = [pool.submit(_download_one, item) for item in chunk]
            for fut in as_completed(futures):
                processed += 1
                db_name, gkey, img = fut.result()
                if img is None:
                    continue
                h_val = image_dhash(img)
                if h_val in seen_hashes:
                    continue
                seen_hashes.add(h_val)

                strict_framing = bool(cfg.get("strict_framing", False))
                det_conf = 0.58 if strict_framing else 0.53
                res = next(iter(stage1_model(img, conf=det_conf, iou=0.60, verbose=False)), None)
                boxes = getattr(res, "boxes", None)
                if boxes is None or len(boxes) == 0:
                    continue
                best_idx = int(boxes.conf.argmax().item())
                crop = extract_quality_rat_crop(
                    img,
                    boxes.xyxy[best_idx].tolist(),
                    pad_ratio=0.35,
                    strict_framing=strict_framing,
                )
                if crop is not None:
                    crops.append((gkey, crop))
                    db_counts[db_name] += 1
                    if len(crops) >= 520:
                        break
        print(f"  Processed {processed}/{len(source_items)} -> {len(crops)} clean crops {db_counts}", flush=True)

    print(f"  Collected {len(crops)} clean crops for {species_key} {db_counts}", flush=True)
    return crops


def _extract_cctv_bg_negatives(seen_hashes: set[int], target_n: int = 220) -> list[np.ndarray]:
    """Pull zero-rat-overlap background patches from stage1_clean for CCTV not_rat robustness."""
    neg_crops: list[np.ndarray] = []
    img_dir = os.path.join(STAGE1_CLEAN_DIR, "train", "images")
    lbl_dir = os.path.join(STAGE1_CLEAN_DIR, "train", "labels")
    if not os.path.isdir(img_dir) or not os.path.isdir(lbl_dir):
        return neg_crops

    rng = random.Random(707)
    files = [f for f in sorted(os.listdir(img_dir)) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    rng.shuffle(files)

    for fname in files:
        if len(neg_crops) >= target_n:
            break
        stem = os.path.splitext(fname)[0]
        lbl_path = os.path.join(lbl_dir, f"{stem}.txt")
        if not os.path.isfile(lbl_path):
            continue
        img = cv2.imread(os.path.join(img_dir, fname))
        if img is None:
            continue
        h, w = img.shape[:2]
        if min(h, w) < 260:
            continue

        gt_boxes: list[tuple[float, float, float, float]] = []
        with open(lbl_path, "r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cx, cy, bw, bh = map(float, parts[1:5])
                pad_w, pad_h = bw * 1.15, bh * 1.15
                gt_boxes.append((
                    (cx - pad_w * 0.5) * w,
                    (cy - pad_h * 0.5) * h,
                    (cx + pad_w * 0.5) * w,
                    (cy + pad_h * 0.5) * h,
                ))

        win = max(140, min(260, int(min(h, w) * 0.40)))
        for _ in range(5):
            x1 = rng.randint(0, max(0, w - win))
            y1 = rng.randint(0, max(0, h - win))
            x2, y2 = x1 + win, y1 + win
            if any(not (x2 <= gx1 or x1 >= gx2 or y2 <= gy1 or y1 >= gy2) for gx1, gy1, gx2, gy2 in gt_boxes):
                continue
            patch = img[y1:y2, x1:x2]
            if float(patch.std()) < 18.0:
                continue
            sharp = float(cv2.Laplacian(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
            if sharp < 45.0:
                continue
            h_val = image_dhash(patch)
            if h_val in seen_hashes:
                continue
            seen_hashes.add(h_val)
            neg_crops.append(patch)
            break
    return neg_crops


def load_existing_not_rat() -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Preserve unique not_rat images from stage2_dataset or rebuild from CCTV bg + iNat taxa."""
    train_imgs: list[np.ndarray] = []
    val_imgs: list[np.ndarray] = []
    seen_hashes: set[int] = set()

    for split_name, dst in (("train", train_imgs), ("val", val_imgs)):
        folder = os.path.join(STAGE2_DIR, split_name, "not_rat")
        if not os.path.isdir(folder):
            continue
        for fname in sorted(os.listdir(folder)):
            stem = os.path.splitext(fname)[0]
            tail = stem.split("_")[-1]
            if len(tail) >= 2 and tail[0] == "a" and tail[1:].isdigit():
                continue
            img = cv2.imread(os.path.join(folder, fname))
            if img is None:
                continue
            h_val = image_dhash(img)
            if h_val not in seen_hashes:
                seen_hashes.add(h_val)
                dst.append(img)

    if len(train_imgs) < 280:
        bg_crops = _extract_cctv_bg_negatives(seen_hashes, target_n=220)
        bg_split = int(len(bg_crops) * 0.80)
        train_imgs.extend(bg_crops[:bg_split])
        val_imgs.extend(bg_crops[bg_split:])
        print(f"       Extracted {len(bg_crops)} zero-rat CCTV background patches from stage1_clean.", flush=True)

    if len(train_imgs) < 280:
        cand_items: list[tuple[str, str]] = []
        for taxon, count, qg in NON_RAT_TAXA:
            cand_items.extend(fetch_inaturalist_photos(taxon, count, qg))
        print(f"       Replenishing not_rat from {len(cand_items)} iNat URLs...", flush=True)

        def _dl_nr(pair: tuple[str, str]) -> np.ndarray | None:
            try:
                return decode_bgr(http_get_bytes(pair[1], timeout=8))
            except Exception:
                return None

        extra: list[np.ndarray] = []
        with ThreadPoolExecutor(max_workers=12) as pool:
            for img in pool.map(_dl_nr, cand_items):
                if img is not None:
                    h_val = image_dhash(img)
                    if h_val not in seen_hashes:
                        seen_hashes.add(h_val)
                        extra.append(img)
        split_idx = int(len(extra) * 0.80)
        train_imgs.extend(extra[:split_idx])
        val_imgs.extend(extra[split_idx:])

    return train_imgs, val_imgs


def _apply_variant(src: np.ndarray, mode: int, factor: float) -> np.ndarray:
    if mode == 0:
        return cv2.flip(src, 1)
    if mode == 1:
        return np.clip(src.astype(np.float32) * factor, 0, 255).astype(np.uint8)
    return np.clip(cv2.flip(src, 1).astype(np.float32) * factor, 0, 255).astype(np.uint8)


def split_by_group(items: list[tuple[str, np.ndarray]], train_frac: float = 0.80, seed: int = 404) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Split grouped (obs_id, crop) strictly at group level so val has zero animal overlap."""
    grouped: dict[str, list[np.ndarray]] = defaultdict(list)
    for gkey, img in items:
        grouped[gkey].append(img)
    groups = list(grouped.keys())
    random.Random(seed).shuffle(groups)

    total = len(items)
    target_tr = max(1, int(total * train_frac))
    train_imgs: list[np.ndarray] = []
    val_imgs: list[np.ndarray] = []
    for g in groups:
        if len(train_imgs) < target_tr or not val_imgs and len(groups) == 1:
            train_imgs.extend(grouped[g])
        else:
            val_imgs.extend(grouped[g])
    return train_imgs, val_imgs


def main() -> None:
    if not os.path.exists(STAGE1_MODEL_PATH):
        raise FileNotFoundError(f"Stage 1 model not found: {STAGE1_MODEL_PATH}")

    print("[Init] Preparing not_rat images (preserving existing or replenishing)...", flush=True)
    not_rat_train, not_rat_val = load_existing_not_rat()
    print(f"       Ready: {len(not_rat_train)} train, {len(not_rat_val)} val not_rat images.", flush=True)

    if os.path.exists(STAGE2_TMP_DIR):
        shutil.rmtree(STAGE2_TMP_DIR)

    print(f"[Init] Loading Stage 1 detector: {STAGE1_MODEL_PATH}", flush=True)
    stage1_model = YOLO(STAGE1_MODEL_PATH)

    raw_by_species: dict[str, list[tuple[str, np.ndarray]]] = {}
    for sp_key, cfg in SPECIES_SOURCES.items():
        collected = collect_species_crops(stage1_model, sp_key, cfg)
        if len(collected) < 25:
            raise RuntimeError(f"Too few crops collected for {sp_key} ({len(collected)}); keeping existing stage2_dataset untouched.")
        raw_by_species[sp_key] = collected

    train_splits: dict[str, list[np.ndarray]] = {}
    val_splits: dict[str, list[np.ndarray]] = {}
    for sp_key, items in raw_by_species.items():
        tr, va = split_by_group(items, train_frac=0.80, seed=404 + (hash(sp_key) & 0xFF))
        train_splits[sp_key] = tr
        val_splits[sp_key] = va

    # Keep house_rat & brown_rat balanced so neither overwhelms the other
    house_cap = min(380, max(len(train_splits["house_rat"]) + 20, 220))
    if len(train_splits["brown_rat"]) > house_cap:
        print(f"[Balance] Capping brown_rat unique train {len(train_splits['brown_rat'])} -> {house_cap}")
        train_splits["brown_rat"] = train_splits["brown_rat"][:house_cap]
    if len(train_splits["house_rat"]) > 380:
        train_splits["house_rat"] = train_splits["house_rat"][:380]

    rng = random.Random(404)
    rng.shuffle(not_rat_train)
    rng.shuffle(not_rat_val)

    # Cap target_train at 380 so bandicoot_rat isn't stretched 5x
    target_train = min(380, max(len(train_splits["house_rat"]), len(train_splits["brown_rat"]), len(train_splits["bandicoot_rat"])))
    not_rat_train_cap = not_rat_train[:target_train]
    not_rat_val_cap = not_rat_val[:100]

    summary: dict[str, tuple[int, int, int]] = {}
    for sp_key in SPECIES_SOURCES:
        tr_dir = os.path.join(STAGE2_TMP_DIR, "train", sp_key)
        va_dir = os.path.join(STAGE2_TMP_DIR, "val", sp_key)
        os.makedirs(tr_dir, exist_ok=True)
        os.makedirs(va_dir, exist_ok=True)

        uniq = train_splits[sp_key]
        aug_needed = max(0, target_train - len(uniq))
        for i, crop in enumerate(uniq, 1):
            save_crop(crop, os.path.join(tr_dir, f"{sp_key}_u{i:04d}.jpg"))

        aug_rng = random.Random(hash(sp_key) & 0xFFFF)
        for a_idx in range(aug_needed):
            src = uniq[a_idx % len(uniq)]
            mode = a_idx // len(uniq)
            factor = aug_rng.uniform(0.55, 0.88)
            save_crop(_apply_variant(src, mode, factor), os.path.join(tr_dir, f"{sp_key}_a{a_idx + 1:04d}.jpg"))

        for i, crop in enumerate(val_splits[sp_key], 1):
            save_crop(crop, os.path.join(va_dir, f"{sp_key}_val_{i:04d}.jpg"))
        summary[sp_key] = (len(uniq), len(uniq) + aug_needed, len(val_splits[sp_key]))

    nr_tr_dir = os.path.join(STAGE2_TMP_DIR, "train", "not_rat")
    nr_va_dir = os.path.join(STAGE2_TMP_DIR, "val", "not_rat")
    os.makedirs(nr_tr_dir, exist_ok=True)
    os.makedirs(nr_va_dir, exist_ok=True)
    for i, img in enumerate(not_rat_train_cap, 1):
        save_crop(img, os.path.join(nr_tr_dir, f"not_rat_u{i:04d}.jpg"))
    nr_aug_needed = max(0, target_train - len(not_rat_train_cap))
    nr_rng = random.Random(909)
    for a_idx in range(nr_aug_needed):
        src = not_rat_train_cap[a_idx % len(not_rat_train_cap)]
        mode = a_idx // len(not_rat_train_cap)
        factor = nr_rng.uniform(0.55, 0.88)
        save_crop(_apply_variant(src, mode, factor), os.path.join(nr_tr_dir, f"not_rat_a{a_idx + 1:04d}.jpg"))
    for i, img in enumerate(not_rat_val_cap, 1):
        save_crop(img, os.path.join(nr_va_dir, f"not_rat_val_{i:04d}.jpg"))
    summary["not_rat"] = (len(not_rat_train_cap), len(not_rat_train_cap) + nr_aug_needed, len(not_rat_val_cap))

    for d in (STAGE2_DIR, STAGE2_WIDE_DIR):
        if os.path.exists(d):
            shutil.rmtree(d)
    os.replace(STAGE2_TMP_DIR, STAGE2_DIR)

    print("\n=== Stage 2 Clean Research-Grade Balanced Dataset Ready ===")
    for k, (uniq_tr, bal_tr, va) in summary.items():
        print(f"  {k:<15}: {uniq_tr:3d} unique -> {bal_tr:3d} train | {va:3d} val")


if __name__ == "__main__":
    main()
