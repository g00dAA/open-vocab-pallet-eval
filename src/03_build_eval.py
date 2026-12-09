"""Assemble the evaluation set: 200 LOCO images + manual wrapped/unclear tags.

Inputs : data/eval/eval_ids.json (the 200 image ids, as chosen by 01_candidates.py; committed,
                                  because the choice skips images that were unreadable in our download)
         data/eval/tags.json (manual tags, keyed by LOCO annotation id)
Outputs: data/eval/images/<image id>.jpg and data/eval/gt.json
"""
from common import EVAL, IN_SCOPE, in_scope_boxes, load_json, loco, read_loco_image, save_json


def main():
    ids = load_json(EVAL / "eval_ids.json")
    tags = load_json(EVAL / "tags.json")
    wrapped, unclear = set(tags["wrapped_ann_ids"]), set(tags["unclear_ann_ids"])
    imgs, anns = loco()

    out_imgs, out_anns = [], []
    (EVAL / "images").mkdir(parents=True, exist_ok=True)
    for iid in ids:
        img = imgs[iid]
        fn = f"images/{iid}.jpg"
        if not (EVAL / fn).exists():
            read_loco_image(img).save(EVAL / fn, quality=95)
        scope = {a["id"] for a in in_scope_boxes(iid)}
        out_imgs.append({"id": iid, "file_name": fn, "width": img["width"], "height": img["height"],
                         "loco_path": img["path"]})
        for a in anns.get(iid, []):
            out_anns.append({"id": a["id"], "image_id": iid, "bbox": a["bbox"], "in_scope": a["id"] in scope,
                             "wrapped": a["id"] in wrapped, "unclear": a["id"] in unclear})

    tagged = wrapped | unclear
    assert tagged <= {a["id"] for a in out_anns if a["in_scope"]}, "a tag points at a pallet outside the eval set"
    gt = {"images": out_imgs, "annotations": out_anns,
          "info": {"source": "LOCO dataset, subset-5 (CC0) https://github.com/tum-fml/loco",
                   "in_scope": f"pallet box width >= {IN_SCOPE:.0%} of image width; smaller pallets are ignore regions",
                   "tags": tags["how"]}}
    save_json(gt, EVAL / "gt.json")
    ins = [a for a in out_anns if a["in_scope"]]
    nw = sum(a["wrapped"] for a in ins)
    nu = sum(a["unclear"] for a in ins)
    print(f"{len(out_imgs)} images | {len(ins)} in-scope pallets: {nw} wrapped, {len(ins) - nw - nu} not wrapped, "
          f"{nu} unclear | {sum(any(a['wrapped'] for a in ins if a['image_id'] == i['id']) for i in out_imgs)} "
          f"images contain a wrapped pallet | {len(out_anns) - len(ins)} small pallets ignored")


if __name__ == "__main__":
    main()
