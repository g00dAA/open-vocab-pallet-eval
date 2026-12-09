"""Label audit: are the top-scoring "false positives" really false?

usage: python 07_fp_audit.py MODEL "PROMPT" [N]
Renders the N highest-scoring false positives (lenient match, all thresholds) of
one config as a numbered sheet (work/fp_audit_<model>.jpg) and writes their
details to work/fp_audit_<model>.json, to be tagged by hand into
data/eval/fp_audit.json as {"model":..., "prompt":..., "verdicts": {rank: "pallet"|"pallet-like"|"other"}}.
"""
import importlib
import sys
from collections import defaultdict

from PIL import Image, ImageDraw

from common import EVAL, RESULTS, WORK, font, load_json, save_json

ev = importlib.import_module("05_evaluate")


def main():
    model, prompt = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 48
    gt = load_json(EVAL / "gt.json")
    cp = ev.configs(load_json(RESULTS / "preds" / f"{model}.json"))[prompt]
    by = defaultdict(list)
    for a in gt["annotations"]:
        by[a["image_id"]].append(a)
    fps = []
    for img in gt["images"]:
        _, events = ev.match_image(cp.get(str(img["id"]), []), by[img["id"]], img["width"], "lenient")
        fps += [(s, img, d) for s, d in events]
    fps = sorted(fps, key=lambda t: -t[0])[:n]

    tile, cols = 320, 8
    sheet = Image.new("RGB", (cols * tile, ((n + cols - 1) // cols) * tile), (40, 40, 40))
    dr, f = ImageDraw.Draw(sheet), font(22)
    rows = []
    for k, (s, img, d) in enumerate(fps):
        im = Image.open(EVAL / img["file_name"]).convert("RGB")
        x, y, w, h = d[:4]
        pad = 0.35 * max(w, h)
        box = (max(0, x - pad), max(0, y - pad), min(im.width, x + w + pad), min(im.height, y + h + pad))
        c = im.crop(tuple(map(int, box)))
        ImageDraw.Draw(c).rectangle([x - box[0], y - box[1], x - box[0] + w, y - box[1] + h], outline=(255, 0, 255), width=4)
        c.thumbnail((tile - 4, tile - 4))
        X, Y = (k % cols) * tile, (k // cols) * tile
        sheet.paste(c, (X + (tile - c.width) // 2, Y + (tile - c.height) // 2))
        dr.rectangle([X, Y, X + 110, Y + 28], fill="black")
        dr.text((X + 4, Y + 2), f"{k}  {s:.2f}", fill="yellow", font=f)
        rows.append({"rank": k, "score": s, "image_id": img["id"], "bbox": d[:4]})
    sheet.save(WORK / f"fp_audit_{model}.jpg", quality=88)
    save_json(rows, WORK / f"fp_audit_{model}.json")
    print(WORK / f"fp_audit_{model}.jpg", f"| score range {fps[-1][0]:.2f}-{fps[0][0]:.2f}")


if __name__ == "__main__":
    main()
