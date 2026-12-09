"""Render numbered crops of every in-scope pallet in the eval images, for tagging.

Each crop shows the pallet (green box) plus the space above it where the load
sits, so stretch film is visible. Crops are numbered with a global pallet index.
usage: python 02b_pallet_crops.py            -> work/crops/crops_000.jpg, ...
Writes work/pallet_index.json: [[image_id, annotation_id], ...] (index = label).
"""
from PIL import Image, ImageDraw

from common import EVAL, WORK, font, in_scope_boxes, load_json, loco, read_loco_image, save_json

COLS, ROWS, TILE = 6, 4, 320


def crop(im, bbox):
    x, y, w, h = bbox
    box = (max(0, x - 0.2 * w), max(0, y - 1.3 * w), min(im.width, x + 1.2 * w), min(im.height, y + h + 0.3 * h))
    c = im.crop(tuple(map(int, box))).copy()
    ImageDraw.Draw(c).rectangle([x - box[0], y - box[1], x - box[0] + w, y - box[1] + h], outline=(0, 255, 0), width=3)
    c.thumbnail((TILE, TILE), Image.LANCZOS)
    return c


def main():
    ids = load_json(EVAL / "eval_ids.json")
    imgs, _ = loco()
    index, tiles = [], []
    for iid in ids:
        im = read_loco_image(imgs[iid])
        for a in in_scope_boxes(iid):
            index.append([iid, a["id"]])
            tiles.append(crop(im, a["bbox"]))
    save_json(index, WORK / "pallet_index.json")

    out = WORK / "crops"
    out.mkdir(parents=True, exist_ok=True)
    f = font(22)
    per = COLS * ROWS
    for s in range(0, len(tiles), per):
        sheet = Image.new("RGB", (COLS * TILE, ROWS * TILE), (40, 40, 40))
        dr = ImageDraw.Draw(sheet)
        for k, t in enumerate(tiles[s:s + per]):
            x, y = (k % COLS) * TILE, (k // COLS) * TILE
            sheet.paste(t, (x + (TILE - t.width) // 2, y + (TILE - t.height) // 2))
            dr.rectangle([x, y, x + 62, y + 28], fill="black")
            dr.text((x + 4, y + 2), str(s + k), fill="yellow", font=f)
            dr.rectangle([x, y, x + TILE - 1, y + TILE - 1], outline=(90, 90, 90))
        sheet.save(out / f"crops_{s:03d}.jpg", quality=88)
    print(f"{len(tiles)} pallets on {(len(tiles) + per - 1) // per} sheets in {out}")


if __name__ == "__main__":
    main()
