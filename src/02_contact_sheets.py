"""Render numbered contact sheets of candidate images for manual tagging.

usage: python 02_contact_sheets.py START COUNT [--cols 3] [--tile 640] [--boxes]
Writes work/sheets/sheet_<start>.jpg; tile labels are the candidate indexes.
"""
import argparse

from PIL import Image, ImageDraw

from common import WORK, font, in_scope_boxes, load_json, loco, read_loco_image


def tile(iid, w, boxes, numbered=False):
    imgs, _ = loco()
    img = imgs[iid]
    im = read_loco_image(img)
    if boxes or numbered:
        dr = ImageDraw.Draw(im)
        lw = max(2, img["width"] // 400)
        f = font(max(16, img["width"] // 40))
        for n, a in enumerate(in_scope_boxes(iid), 1):
            x, y, bw, bh = a["bbox"]
            dr.rectangle([x, y, x + bw, y + bh], outline=(0, 255, 0), width=lw)
            if numbered:
                dr.rectangle([x, y, x + f.size * 1.4, y + f.size * 1.15], fill=(0, 0, 0))
                dr.text((x + 3, y), str(n), fill=(255, 80, 255), font=f)
    h = round(im.height * w / im.width)
    return im.resize((w, h), Image.LANCZOS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("start", type=int)
    ap.add_argument("count", type=int)
    ap.add_argument("--cols", type=int, default=3)
    ap.add_argument("--tile", type=int, default=640)
    ap.add_argument("--boxes", action="store_true")
    ap.add_argument("--numbered", action="store_true", help="number in-scope boxes (implies --boxes)")
    ap.add_argument("--ids", help="comma-separated candidate indexes instead of a range")
    args = ap.parse_args()

    cand = load_json(WORK / "candidates.json")
    idx = [int(x) for x in args.ids.split(",")] if args.ids else list(range(args.start, args.start + args.count))
    tiles = [(i, tile(cand[i], args.tile, args.boxes, args.numbered)) for i in idx]
    th = max(t.height for _, t in tiles)
    rows = (len(tiles) + args.cols - 1) // args.cols
    sheet = Image.new("RGB", (args.cols * args.tile, rows * th), "black")
    dr = ImageDraw.Draw(sheet)
    f = font(36)
    for k, (i, t) in enumerate(tiles):
        x, y = (k % args.cols) * args.tile, (k // args.cols) * th
        sheet.paste(t, (x, y))
        dr.rectangle([x, y, x + 90, y + 46], fill="black")
        dr.text((x + 6, y + 4), str(i), fill="yellow", font=f)
    tag = ("ids_" + args.ids.replace(",", "-")[:40]) if args.ids else str(args.start)
    out = WORK / "sheets" / f"sheet_{tag}{'_num' if args.numbered else ''}.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=85)
    print(out)


if __name__ == "__main__":
    main()
