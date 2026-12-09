"""Pick images.

  python 01_candidates.py          -> work/eval_ids.json   (the 200 evaluation images)
  python 01_candidates.py --browse -> work/candidates.json (all warehouses, for browsing)

Evaluation set ("one pallet station"): all 200 images come from ONE warehouse,
LOCO subset-5 (a food/beverage distribution centre with many stretch-wrapped
pallets), so wrapped and unwrapped pallets share lighting, cameras and clutter.
Rules: image readable, >= 1 in-scope pallet, and frames of the same camera
sequence at least MIN_GAP_S apart (LOCO is recorded while walking, neighbouring
frames are near-duplicates). Shuffled with a fixed seed, first 200 kept.

The committed list is data/eval/eval_ids.json. Our copy of the LOCO zip had ~350
unreadable images, which "image readable" skips, so with a clean download this script
picks a different 200; compare against the committed file instead of overwriting it.
"""
import random
import sys
from collections import defaultdict

from common import WORK, image_ok, in_scope_boxes, loco, save_json

SEED = 0
N_EVAL = 200


def timestamp(file_name: str) -> float:
    """File names are unix times: '1579163807.913.jpg' (s) or '1579165733176,6.jpg' (ms)."""
    t = float(file_name.rsplit(".", 1)[0].replace(",", "."))
    return t / 1000 if t > 1e11 else t


def spaced(image_ids, min_gap_s):
    """Keep frames at least min_gap_s apart within each camera sequence."""
    imgs, _ = loco()
    by_seq = defaultdict(list)
    for iid in image_ids:
        seq = "/".join(imgs[iid]["path"].split("/")[2:-1])
        by_seq[seq].append((timestamp(imgs[iid]["file_name"]), iid))
    kept = []
    for frames in by_seq.values():
        last = -1e18
        for t, iid in sorted(frames):
            if t - last >= min_gap_s:
                kept.append(iid)
                last = t
    return kept


def main():
    imgs, anns = loco()
    if "--browse" in sys.argv:
        pool = [i for i, al in anns.items()
                if any(a["bbox"][2] / imgs[i]["width"] >= 0.15 for a in al) and image_ok(imgs[i])]
        pool = spaced(pool, 10.0)
        random.Random(SEED).shuffle(pool)
        save_json(pool, WORK / "candidates.json")
        print(f"{len(pool)} browse candidates")
        return

    pool = [iid for iid, img in imgs.items()
            if img["path"].split("/")[2] == "subset-5" and image_ok(img) and in_scope_boxes(iid)]
    pool = spaced(pool, 3.0)
    random.Random(SEED).shuffle(pool)
    save_json(pool[:N_EVAL], WORK / "eval_ids.json")
    print(f"pool {len(pool)} -> {min(N_EVAL, len(pool))} evaluation images")


if __name__ == "__main__":
    main()
