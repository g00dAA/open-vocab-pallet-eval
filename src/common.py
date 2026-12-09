"""Shared paths and helpers for the pallet open-vocabulary detection study."""
from __future__ import annotations

import io
import json
import zipfile
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
EVAL = ROOT / "data" / "eval"
WORK = ROOT / "work"
RESULTS = ROOT / "results"

LOCO_ZIP = RAW / "dataset.zip"
LOCO_JSON = RAW / "loco-all-v1.json"
PALLET_CAT = 7  # LOCO category id for "pallet"
IN_SCOPE = 0.15  # evaluated pallets: box width >= 15% of image width


@lru_cache(maxsize=1)
def loco():
    """LOCO annotations (COCO format) plus convenience indexes."""
    d = json.loads(LOCO_JSON.read_text())
    imgs = {i["id"]: i for i in d["images"]}
    anns: dict[int, list] = {}
    for a in d["annotations"]:
        if a["category_id"] == PALLET_CAT:
            anns.setdefault(a["image_id"], []).append(a)
    return imgs, anns


@lru_cache(maxsize=1)
def _zip():
    return zipfile.ZipFile(LOCO_ZIP)


def read_loco_image(img: dict):
    """Read one LOCO image straight from the zip (no full extraction needed)."""
    from PIL import Image

    data = _zip().read(img["path"].lstrip("/"))
    return Image.open(io.BytesIO(data)).convert("RGB")


def image_ok(img: dict) -> bool:
    """False if the zip entry is unreadable (part of the archive is corrupted)."""
    try:
        _zip().read(img["path"].lstrip("/"))
        return True
    except Exception:
        return False


def load_json(p: Path):
    return json.loads(Path(p).read_text())


def save_json(obj, p: Path):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(p)  # atomic: a crash never leaves a half-written file


def in_scope_boxes(iid):
    """In-scope pallet annotations of an image, in the order they are numbered on sheets (1-based)."""
    imgs, anns = loco()
    w = imgs[iid]["width"]
    sel = [a for a in anns.get(iid, []) if a["bbox"][2] / w >= IN_SCOPE]
    return sorted(sel, key=lambda a: (a["bbox"][0], a["bbox"][1]))


def font(size):
    from PIL import ImageFont

    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except OSError:
        return ImageFont.load_default(size)
