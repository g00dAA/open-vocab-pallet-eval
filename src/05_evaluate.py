"""Score every (model, prompt) configuration against the ground truth.

Ground truth (data/eval/gt.json): every LOCO pallet box, flagged
  in_scope - box width >= 10% of image width (the pallets a robot at a station needs)
  wrapped  - the pallet carries a stretch/shrink-wrapped load (manually tagged)
  unclear  - film nearby but not certain it wraps this load: counted in "all", not in wrapped/plain
Out-of-scope pallets are "ignore" regions: hitting them is neither a TP nor an FP.

Two match criteria (see README for why):
  strict  - IoU >= 0.5 with the LOCO box
  lenient - strict, OR the prediction covers >= 70% of the pallet box and overlaps
            it >= 50% horizontally (box includes the load on top of the pallet)

Matching is COCO-style greedy in score order, computed once; any threshold is
then a prefix of that order, so full recall-vs-FP curves come for free.
Writes results/metrics.csv and results/curves.json.
"""
import csv
import random
from collections import defaultdict

import numpy as np

from common import EVAL, IN_SCOPE, RESULTS, load_json, save_json

FP_BUDGETS = (0.5, 1.0, 2.0)          # false positives per image
GENERIC = ["pallet", "wooden pallet", "euro pallet"]
NMS_IOU = 0.5


def iou(a, b):
    ax1, ay1, bx1, by1 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax1, bx1) - max(a[0], b[0]))
    ih = max(0.0, min(ay1, by1) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def covers(p, g):
    iw = max(0.0, min(p[0] + p[2], g[0] + g[2]) - max(p[0], g[0]))
    ih = max(0.0, min(p[1] + p[3], g[1] + g[3]) - max(p[1], g[1]))
    io_gt = iw * ih / max(g[2] * g[3], 1e-9)
    x_iou = iw / max(max(p[0] + p[2], g[0] + g[2]) - min(p[0], g[0]), 1e-9)
    return io_gt >= 0.7 and x_iou >= 0.5


def hit(p, g, criterion):
    return iou(p, g) >= 0.5 or (criterion == "lenient" and covers(p, g))


def nms_union(lists):
    """Union detections from several prompts, greedy NMS keeping the max score."""
    dets = sorted((d for l in lists for d in l), key=lambda d: -d[4])
    kept = []
    for d in dets:
        if all(iou(d, k) < NMS_IOU for k in kept):
            kept.append(d)
    return kept


def match_image(dets, gts, width, criterion):
    """Returns ({matched gt id: score}, [(score, detection) for each false positive])."""
    dets = sorted(dets, key=lambda d: -d[4])
    matched = {}
    events = []
    for d in dets:
        best, best_iou = None, -1
        for g in gts:
            if g["in_scope"] and g["id"] not in matched and hit(d, g["bbox"], criterion):
                v = iou(d, g["bbox"])
                if v > best_iou:
                    best, best_iou = g, v
        if best is not None:
            matched[best["id"]] = d[4]
            continue
        on_ignored = any(not g["in_scope"] and hit(d, g["bbox"], criterion) for g in gts)
        duplicate = any(g["id"] in matched and hit(d, g["bbox"], criterion) for g in gts)
        if on_ignored or (d[2] < IN_SCOPE * width and not duplicate):
            continue  # outside the evaluated size range: ignore
        events.append((d[4], d))  # (score, the false-positive detection)
    return matched, events


def evaluate(cfg_preds, gt, criterion):
    by_img = defaultdict(list)
    for a in gt["annotations"]:
        by_img[a["image_id"]].append(a)
    gt_scores = {}                       # gt id -> score at which it is found (None = never)
    fp_scores = []
    per_image_fp = {}
    for img in gt["images"]:
        gts = by_img[img["id"]]
        matched, events = match_image(cfg_preds.get(str(img["id"]), []), gts, img["width"], criterion)
        for g in gts:
            if g["in_scope"]:
                gt_scores[g["id"]] = matched.get(g["id"])
        fps = [s for s, _ in events]
        fp_scores += fps
        per_image_fp[img["id"]] = fps
    return gt_scores, np.array(sorted(fp_scores, reverse=True)), per_image_fp


def recall_at(gt_scores, ids, thr):
    if not ids:
        return float("nan")
    return sum(1 for i in ids if gt_scores[i] is not None and gt_scores[i] >= thr) / len(ids)


def threshold_for_budget(fp_scores, n_images, budget):
    """Lowest threshold whose FP/image stays <= budget."""
    allowed = int(budget * n_images)
    if len(fp_scores) <= allowed:
        return 0.0
    return float(fp_scores[allowed]) + 1e-9


def bootstrap_ci(gt_scores, ids_by_image, thr, n=1000, seed=0):
    imgs = [k for k, v in ids_by_image.items() if v]
    rng = random.Random(seed)
    vals = []
    for _ in range(n):
        sample = [rng.choice(imgs) for _ in imgs]
        ids = [i for im in sample for i in ids_by_image[im]]
        vals.append(recall_at(gt_scores, ids, thr))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def configs(preds):
    """Every single prompt, plus two prompt ensembles."""
    prompts = preds["prompts"]
    out = {p: {i: d[p] for i, d in preds["images"].items()} for p in prompts}
    if len(prompts) > 1:
        gen = [p for p in prompts if p in GENERIC]
        if gen:
            out["ensemble: generic"] = {i: nms_union([d[p] for p in gen]) for i, d in preds["images"].items()}
        out["ensemble: all"] = {i: nms_union([d[p] for p in prompts]) for i, d in preds["images"].items()}
    return out


def main():
    gt = load_json(EVAL / "gt.json")
    n_img = len(gt["images"])
    wrapped = [a["id"] for a in gt["annotations"] if a["in_scope"] and a["wrapped"]]
    plain = [a["id"] for a in gt["annotations"] if a["in_scope"] and not a["wrapped"] and not a.get("unclear")]
    everything = [a["id"] for a in gt["annotations"] if a["in_scope"]]
    wrapped_by_img = defaultdict(list)
    for a in gt["annotations"]:
        if a["in_scope"] and a["wrapped"]:
            wrapped_by_img[a["image_id"]].append(a["id"])
    print(f"{n_img} images | in-scope pallets: {len(wrapped)} wrapped, {len(plain)} not wrapped, "
          f"{len(everything) - len(wrapped) - len(plain)} unclear")

    rows, curves = [], {}
    for pf in sorted((RESULTS / "preds").glob("*.json")):
        preds = load_json(pf)
        for cfg, cp in configs(preds).items():
            for crit in ("strict", "lenient"):
                gs, fps, _ = evaluate(cp, gt, crit)
                key = f"{preds['model']} | {cfg} | {crit}"
                row = {
                    "model": preds["model"], "prompt": cfg, "criterion": crit,
                    "ms_one_prompt": preds.get("ms_per_image_one_prompt"),
                    "max_recall_wrapped": recall_at(gs, wrapped, 0.0),
                    "max_recall_plain": recall_at(gs, plain, 0.0),
                }
                for b in FP_BUDGETS:
                    thr = threshold_for_budget(fps, n_img, b)
                    row[f"thr@{b}fp"] = round(thr, 4)
                    row[f"wrapped@{b}fp"] = recall_at(gs, wrapped, thr)
                    row[f"plain@{b}fp"] = recall_at(gs, plain, thr)
                    row[f"all@{b}fp"] = recall_at(gs, everything, thr)
                    if b == 1.0:
                        lo, hi = bootstrap_ci(gs, wrapped_by_img, thr)
                        row["wrapped@1.0fp_ci95"] = f"{lo:.2f}-{hi:.2f}"
                rows.append(row)
                # curve: sweep thresholds over all observed scores
                thrs = sorted({s for s in gs.values() if s is not None} | set(fps.tolist()), reverse=True)
                thrs = thrs[:: max(1, len(thrs) // 200)] + [0.0]
                curves[key] = {
                    "fp_per_image": [float((fps >= t).sum() / n_img) for t in thrs],
                    "recall_wrapped": [recall_at(gs, wrapped, t) for t in thrs],
                    "recall_plain": [recall_at(gs, plain, t) for t in thrs],
                    "thresholds": thrs,
                    "gt_scores": {str(k): v for k, v in gs.items()},
                }

    with open(RESULTS / "metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    save_json(curves, RESULTS / "curves.json")

    # console summary: best config per model at 1 FP/image, lenient
    print(f"\n{'model':<16}{'prompt':<36}{'crit':<9}{'wrapped@1fp':>12}{'plain@1fp':>11}{'max wr':>8}{'ms':>7}")
    for crit in ("lenient", "strict"):
        for m in sorted({r["model"] for r in rows}):
            rs = [r for r in rows if r["model"] == m and r["criterion"] == crit]
            for r in sorted(rs, key=lambda r: -(r["wrapped@1.0fp"] + r["plain@1.0fp"]))[:3]:
                print(f"{m:<16}{r['prompt'][:35]:<36}{crit:<9}{r['wrapped@1.0fp']:>12.2f}{r['plain@1.0fp']:>11.2f}"
                      f"{r['max_recall_wrapped']:>8.2f}{r['ms_one_prompt'] or 0:>7.0f}")


if __name__ == "__main__":
    main()
