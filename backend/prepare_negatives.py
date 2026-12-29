"""
Prepare empty-background and non-rat ("negative") images for Stage 1 fine-tuning.
Adds ~220 negative images to stage1_clean/train and ~60 to stage1_clean/valid
with empty .txt YOLO labels, then clears YOLO label caches so they are scanned.
"""

import json
import os
import random
import time
import urllib.parse
import urllib.request
from io import BytesIO

import numpy as np
from PIL import Image, ImageFilter

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "stage1_clean")
TRAIN_IMG_DIR = os.path.join(DATASET_DIR, "train", "images")
TRAIN_LBL_DIR = os.path.join(DATASET_DIR, "train", "labels")
VAL_IMG_DIR = os.path.join(DATASET_DIR, "valid", "images")
VAL_LBL_DIR = os.path.join(DATASET_DIR, "valid", "labels")

USER_AGENT = "RodentSentinelDatasetPrep/1.0 (https://localhost; educational research)"
BLOCKED_WORDS = (
    "rat", "mouse", "mice", "rodent", "rattus", "mus", "bandicota",
    "hamster", "gerbil", "vole", "squirrel", "guinea", "capybara", "beaver",
)


def http_get_bytes(url: str, timeout: int = 15) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def validate_and_resize_jpeg(raw_bytes: bytes, max_side: int = 640) -> bytes | None:
    try:
        with Image.open(BytesIO(raw_bytes)) as im:
            im = im.convert("RGB")
            w, h = im.size
            if min(w, h) < 120:
                return None
            scale = min(1.0, max_side / max(w, h))
            if scale < 1.0:
                im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
            out = BytesIO()
            im.save(out, format="JPEG", quality=90)
            return out.getvalue()
    except Exception:
        return None


def fetch_inaturalist_urls(taxon_id: int | None, iconic_taxa: str | None, limit: int) -> list[str]:
    urls: list[str] = []
    params = {
        "without_taxon_id": "43698",  # Strictly exclude Rodentia
        "photos": "true",
        "quality_grade": "research",
        "per_page": str(min(50, limit + 15)),
        "order": "votes",
    }
    if taxon_id is not None:
        params["taxon_id"] = str(taxon_id)
    if iconic_taxa is not None:
        params["iconic_taxa"] = iconic_taxa

    api_url = "https://api.inaturalist.org/v1/observations?" + urllib.parse.urlencode(params)
    try:
        data = json.loads(http_get_bytes(api_url).decode("utf-8"))
        for obs in data.get("results", []):
            taxon_name = str(obs.get("taxon", {}).get("name", "")).lower()
            if any(w in taxon_name for w in BLOCKED_WORDS):
                continue
            for p in obs.get("photos", [])[:1]:
                u = p.get("url", "")
                if u:
                    urls.append(u.replace("square.", "medium."))
                if len(urls) >= limit:
                    return urls
    except Exception as exc:
        print(f"[Warn] iNaturalist query failed ({taxon_id or iconic_taxa}): {exc}")
    return urls


def fetch_wikimedia_urls(query: str, limit: int) -> list[str]:
    urls: list[str] = []
    params = {
        "action": "query",
        "generator": "search",
        "gsrnamespace": "6",
        "gsrsearch": f"{query} filetype:bitmap",
        "gsrlimit": str(min(30, limit + 10)),
        "prop": "imageinfo",
        "iiprop": "url|mime",
        "iiurlwidth": "640",
        "format": "json",
    }
    api_url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(params)
    try:
        data = json.loads(http_get_bytes(api_url).decode("utf-8"))
        pages = data.get("query", {}).get("pages", {})
        for page in pages.values():
            title = str(page.get("title", "")).lower()
            if any(w in title for w in BLOCKED_WORDS):
                continue
            for info in page.get("imageinfo", []):
                mime = str(info.get("mime", ""))
                if mime not in ("image/jpeg", "image/png", "image/webp"):
                    continue
                u = info.get("thumburl") or info.get("url")
                if u:
                    urls.append(u)
                    break
            if len(urls) >= limit:
                break
    except Exception as exc:
        print(f"[Warn] Wikimedia query failed ({query}): {exc}")
    return urls


def make_hard_blur_dark_variants(source_jpegs: list[bytes], count: int) -> list[bytes]:
    """Create dark/blurry/bokeh crops from confirmed non-rat photos to suppress background false boxes."""
    variants: list[bytes] = []
    if not source_jpegs:
        return variants

    rng = random.Random(42)
    for i in range(count):
        raw = source_jpegs[i % len(source_jpegs)]
        try:
            with Image.open(BytesIO(raw)) as im:
                im = im.convert("RGB")
                w, h = im.size
                cw = max(120, int(w * rng.uniform(0.45, 0.85)))
                ch = max(120, int(h * rng.uniform(0.45, 0.85)))
                x0 = rng.randint(0, max(0, w - cw))
                y0 = rng.randint(0, max(0, h - ch))
                crop = im.crop((x0, y0, x0 + cw, y0 + ch)).resize((640, 480), Image.Resampling.BILINEAR)

                # Apply out-of-focus blur + low-light vignette similar to blurry wall/bokeh patches
                radius = rng.uniform(4.0, 12.0)
                crop = crop.filter(ImageFilter.GaussianBlur(radius=radius))

                arr = np.asarray(crop, dtype=np.float32)
                brightness = rng.uniform(0.30, 0.85)
                arr *= brightness

                # Radial dark shadow vignette on half the patches
                if i % 2 == 0:
                    yy, xx = np.mgrid[0:480, 0:640]
                    cx = rng.uniform(160, 480)
                    cy = rng.uniform(120, 360)
                    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / 360.0
                    vignette = np.clip(1.15 - dist * rng.uniform(0.7, 1.15), 0.08, 1.0)[..., None]
                    arr *= vignette

                arr = np.clip(arr, 0, 255).astype(np.uint8)
                buf = BytesIO()
                Image.fromarray(arr).save(buf, format="JPEG", quality=88)
                variants.append(buf.getvalue())
        except Exception:
            continue
    return variants


def clean_existing_negatives() -> None:
    for folder in (TRAIN_IMG_DIR, TRAIN_LBL_DIR, VAL_IMG_DIR, VAL_LBL_DIR):
        os.makedirs(folder, exist_ok=True)
        for name in os.listdir(folder):
            if name.startswith("neg_"):
                os.remove(os.path.join(folder, name))

    for cache_path in (
        os.path.join(DATASET_DIR, "train", "labels.cache"),
        os.path.join(DATASET_DIR, "valid", "labels.cache"),
    ):
        if os.path.exists(cache_path):
            os.remove(cache_path)


def main() -> None:
    if not os.path.exists(os.path.join(DATASET_DIR, "data.yaml")):
        raise FileNotFoundError(f"Missing stage1_clean/data.yaml at {DATASET_DIR}")

    print("[1/4] Cleaning any previous neg_* files and label caches...")
    clean_existing_negatives()

    print("[2/4] Gathering guaranteed non-rat image URLs...")
    candidate_urls: list[str] = []

    # Real non-rat animals & outdoor natural textures (strictly excluding Rodentia)
    candidate_urls += fetch_inaturalist_urls(118552, None, 35)       # Cats
    candidate_urls += fetch_inaturalist_urls(47114, None, 35)        # Dogs
    candidate_urls += fetch_inaturalist_urls(3, None, 30)            # Birds
    candidate_urls += fetch_inaturalist_urls(None, "Fungi", 30)      # Mushrooms / bark / forest floor
    candidate_urls += fetch_inaturalist_urls(None, "Plantae", 30)    # Foliage / branches

    # Indoor rooms, dark corners, walls, textures, bokeh backgrounds
    wikimedia_queries = [
        "empty kitchen interior",
        "dark hallway room interior",
        "wooden wall bark texture",
        "bokeh background light blur",
        "concrete floor basement corner",
        "living room sofa interior",
    ]
    for q in wikimedia_queries:
        candidate_urls += fetch_wikimedia_urls(q, 20)
        time.sleep(0.15)

    # Deduplicate URLs while preserving order
    seen: set[str] = set()
    unique_urls = [u for u in candidate_urls if not (u in seen or seen.add(u))]
    print(f"      Found {len(unique_urls)} candidate non-rat URLs. Downloading...")

    downloaded: list[bytes] = []
    # Also include bundled clean kitchen sample if present
    clean_sample = os.path.join(BASE_DIR, "..", "frontend", "public", "samples", "clean_kitchen.jpg")
    if os.path.exists(clean_sample):
        with open(clean_sample, "rb") as f:
            resized = validate_and_resize_jpeg(f.read())
            if resized:
                downloaded.append(resized)

    for idx, url in enumerate(unique_urls, 1):
        try:
            raw = http_get_bytes(url, timeout=10)
            resized = validate_and_resize_jpeg(raw)
            if resized:
                downloaded.append(resized)
        except Exception:
            pass
        if idx % 25 == 0:
            print(f"      Downloaded {len(downloaded)} valid images (checked {idx}/{len(unique_urls)})...")
        if len(downloaded) >= 220:
            break
        time.sleep(0.05)

    print(f"[3/4] Generating hard-negative blurry/dark background crops from {len(downloaded)} real photos...")
    hard_negs = make_hard_blur_dark_variants(downloaded, count=min(70, max(30, len(downloaded) // 3)))
    all_negatives = downloaded + hard_negs
    random.Random(2026).shuffle(all_negatives)

    val_count = max(20, int(len(all_negatives) * 0.21))
    val_imgs = all_negatives[:val_count]
    train_imgs = all_negatives[val_count:]

    print(f"[4/4] Writing {len(train_imgs)} train negatives and {len(val_imgs)} val negatives...")
    for i, img_bytes in enumerate(train_imgs, 1):
        stem = f"neg_bg_{i:04d}"
        with open(os.path.join(TRAIN_IMG_DIR, f"{stem}.jpg"), "wb") as f:
            f.write(img_bytes)
        with open(os.path.join(TRAIN_LBL_DIR, f"{stem}.txt"), "w", encoding="utf-8"):
            pass

    for i, img_bytes in enumerate(val_imgs, 1):
        stem = f"neg_val_{i:04d}"
        with open(os.path.join(VAL_IMG_DIR, f"{stem}.jpg"), "wb") as f:
            f.write(img_bytes)
        with open(os.path.join(VAL_LBL_DIR, f"{stem}.txt"), "w", encoding="utf-8"):
            pass

    total_train = len(os.listdir(TRAIN_IMG_DIR))
    total_val = len(os.listdir(VAL_IMG_DIR))
    print("\n=== Negatives Added to stage1_clean ===")
    print(f"Train negatives added : {len(train_imgs)} (Total train images: {total_train})")
    print(f"Val negatives added   : {len(val_imgs)} (Total val images:   {total_val})")
    print("Label caches cleared so YOLO will scan all new negative examples.")


if __name__ == "__main__":
    main()
