"""Figures and tables for the morning summary.

  results/figures/curves.png        recall vs false positives/image, wrapped vs not, one panel per model
  results/figures/wrapped_<m>.jpg   every wrapped pallet: found / missed by the best config of model m
  results/figures/false_pos_<m>.jpg highest-scoring false positives of model m
  results/summary.md                headline table (best prompt per model)
Best config per model = highest recall on ALL in-scope pallets at 1 FP/image
(lenient criterion), so it is not tuned on the wrapped subset.
"""
import csv
import importlib
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from common import EVAL, RESULTS, font, load_json  # noqa: E402

ev = importlib.import_module("05_evaluate")
FIG = RESULTS / "figures"
BUDGET = 1.0                       # operating point: 1 false positive per image
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
C_PLAIN, C_WRAP = "#257de0", "#f47230"   # categorical slots 1 and 2 (validated pair)
MODEL_NAMES = {"owlv2": "OWLv2 (base)", "gdino-tiny": "Grounding DINO (tiny)", "gdino-base": "Grounding DINO (base)",
               "yoloworld": "YOLO-World v2 (L)", "yoloe": "YOLOE-11 (L)", "owlv2-fewshot": "OWLv2 + 3 example crops"}
ORDER = ["owlv2", "owlv2-fewshot", "gdino-base", "gdino-tiny", "yoloe", "yoloworld"]


def load_rows():
    with open(RESULTS / "metrics.csv") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
    return rows


def best_configs(rows, crit="lenient"):
    best = {}
    for r in rows:
        if r["criterion"] != crit:
            continue
        m = r["model"]
        if m not in best or r[f"all@{BUDGET}fp"] > best[m][f"all@{BUDGET}fp"]:
            best[m] = r
    return {m: best[m] for m in ORDER if m in best}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_curves(best, curves):
    n = len(best)
    cols = min(n, 3)
    rows_ = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows_, cols, figsize=(3.3 * cols, 3.2 * rows_ + 0.5), sharey=True, dpi=160, squeeze=False)
    axes = axes.ravel()
    for ax in axes[n:]:
        ax.set_visible(False)
    for ax, (m, r) in zip(axes, best.items()):
        c = curves[f"{m} | {r['prompt']} | lenient"]
        x = c["fp_per_image"]
        ends = []
        for key, col, label in (("recall_plain", C_PLAIN, "not wrapped"), ("recall_wrapped", C_WRAP, "wrapped")):
            y = [100 * v for v in c[key]]
            pts = sorted(zip(x, y))
            xs = [p[0] for p in pts if p[0] <= 3] or [0]
            ys = [p[1] for p in pts if p[0] <= 3] or [0]
            ax.step(xs, ys, where="post", color=col, linewidth=2)
            ends.append([xs[-1], ys[-1], label])
        # direct labels at line ends, nudged apart when the lines finish close together
        lo, hi = sorted(ends, key=lambda e: e[1])
        lo[1] = max(lo[1], 2)
        hi[1] = max(hi[1], lo[1] + 8)
        for xe, ye, lab in ends:
            ax.annotate(lab, (xe, ye), xytext=(4, 0), textcoords="offset points", color=INK, fontsize=8.5, va="center")
        ax.axvline(BUDGET, color=INK2, linewidth=0.8, linestyle=(0, (2, 2)))
        ax.set_xlim(0, 3.9)
        ax.set_ylim(0, 100)
        ax.set_title(f"{MODEL_NAMES.get(m, m)}\nprompt: {r['prompt']}", fontsize=9, color=INK, loc="left")
        ax.set_xlabel("false positives per image", fontsize=9, color=INK2)
        style(ax)
    for ax in axes[::cols]:
        ax.set_ylabel("pallets found (%)", fontsize=9, color=INK2)
    fig.suptitle("Pallets found vs false alarms (200 images, lenient match)\n"
                 "dashed line = operating point of 1 false positive per image",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "curves.png", facecolor="white")
    plt.close(fig)


def config_preds(model, prompt):
    preds = load_json(RESULTS / "preds" / f"{model}.json")
    return ev.configs(preds)[prompt]


def crop_with_boxes(im, gtb, pred, label, ok, tile=300, draw_gt=True):
    x, y, w, h = gtb
    box = (max(0, x - 0.25 * w), max(0, y - 1.4 * w), min(im.width, x + 1.25 * w), min(im.height, y + h + 0.4 * h))
    c = im.crop(tuple(map(int, box))).copy()
    dr = ImageDraw.Draw(c)
    ox, oy = box[0], box[1]
    if draw_gt:
        dr.rectangle([x - ox, y - oy, x - ox + w, y - oy + h], outline=(0, 220, 0), width=3)
    if pred:
        px, py, pw, ph, s = pred
        dr.rectangle([px - ox, py - oy, px - ox + pw, py - oy + ph], outline=(255, 0, 255), width=3)
    c.thumbnail((tile, tile), Image.LANCZOS)
    out = Image.new("RGB", (tile, tile + 34), "white")
    out.paste(c, ((tile - c.width) // 2, 34 + (tile - c.height) // 2))
    d = ImageDraw.Draw(out)
    d.rectangle([0, 0, tile, 32], fill=(0, 130, 60) if ok else (200, 40, 40))
    d.text((6, 5), label, fill="white", font=font(17))
    return out


def grid(tiles, cols, path):
    if not tiles:
        return
    tw, th = tiles[0].size
    rows = (len(tiles) + cols - 1) // cols
    g = Image.new("RGB", (cols * (tw + 6), rows * (th + 6)), "white")
    for k, t in enumerate(tiles):
        g.paste(t, ((k % cols) * (tw + 6), (k // cols) * (th + 6)))
    g.save(path, quality=88)


def galleries(m, r, gt):
    thr = r[f"thr@{BUDGET}fp"]
    cp = config_preds(m, r["prompt"])
    by_img = defaultdict(list)
    for a in gt["annotations"]:
        by_img[a["image_id"]].append(a)
    imgs = {i["id"]: i for i in gt["images"]}

    found_tiles, missed_tiles, fp_list = [], [], []
    for iid, anns in by_img.items():
        dets = cp.get(str(iid), [])
        matched, events = ev.match_image([d for d in dets if d[4] >= thr], anns, imgs[iid]["width"], "lenient")
        wrapped = [a for a in anns if a["in_scope"] and a["wrapped"]]
        im = None
        if wrapped:
            im = Image.open(EVAL / imgs[iid]["file_name"]).convert("RGB")
            for a in wrapped:
                hits = [d for d in dets if ev.hit(d, a["bbox"], "lenient")]
                best = max(hits, key=lambda d: d[4]) if hits else None
                if a["id"] in matched:
                    found_tiles.append(crop_with_boxes(im, a["bbox"], best, f"found  {matched[a['id']]:.2f}", True))
                else:
                    lab = f"missed (best {best[4]:.2f})" if best else "missed (no box)"
                    missed_tiles.append(crop_with_boxes(im, a["bbox"], best, lab, False))
        # false positives at the operating threshold
        for s, d in events:
            fp_list.append((s, iid, d))

    grid(missed_tiles + found_tiles, 8, FIG / f"wrapped_{m}.jpg")
    fp_tiles = []
    for s, iid, d in sorted(fp_list, key=lambda t: -t[0])[:16]:
        im = Image.open(EVAL / imgs[iid]["file_name"]).convert("RGB")
        x, y, w, h = d[:4]
        fp_tiles.append(crop_with_boxes(im, [x, y + h * 0.7, w, h * 0.3], d, f"false pos {s:.2f}", False,
                                        draw_gt=False))
    grid(fp_tiles, 8, FIG / f"false_pos_{m}.jpg")
    return len(found_tiles), len(missed_tiles)


def contexts(gt):
    """Scene context of each in-scope pallet, from its box alone:
    rack or stack - another pallet box directly above/below it (rack levels, stacks of empty
                    pallets), or its bottom edge in the upper 65% of the image (rack levels)
    floor         - otherwise (standing on the ground, incl. the bottom bay of a rack)
    Spot-checked by eye: all 64 wrapped pallets (floor 42/42 right, rack or stack 19/22) and
    48 random unwrapped ones (floor 24/24, rack or stack 18/24; the misses are floor pallets)."""
    imgs = {i["id"]: i for i in gt["images"]}
    by = defaultdict(list)
    for a in gt["annotations"]:
        by[a["image_id"]].append(a)

    def xiou(a, b):
        inter = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
        return inter / (max(a[0] + a[2], b[0] + b[2]) - min(a[0], b[0]))

    ctx = {}
    for iid, al in by.items():
        for a in al:
            if not a["in_scope"]:
                continue
            x, y, w, h = a["bbox"]
            stacked = any(o["id"] != a["id"] and xiou(a["bbox"], o["bbox"]) > 0.6 and
                          (abs(o["bbox"][1] + o["bbox"][3] - y) < 0.6 * h or abs(y + h - o["bbox"][1]) < 0.6 * h)
                          for o in al)
            ctx[a["id"]] = "floor" if not stacked and (y + h) / imgs[iid]["height"] > 0.65 else "rack or stack"
    return ctx


def breakdown(best, curves, gt):
    ctx = contexts(gt)
    groups = defaultdict(list)
    for a in gt["annotations"]:
        if a["in_scope"] and not a["unclear"]:
            groups[("wrapped" if a["wrapped"] else "not wrapped", ctx[a["id"]])].append(str(a["id"]))
    order = [(g, c) for c in ("floor", "rack or stack") for g in ("wrapped", "not wrapped")]
    head = "| Model | " + " | ".join(f"{c}: {g} (n={len(groups[(g, c)])})" for g, c in order) + " |"
    lines = ["### Is it the wrap, or the scene? (recall at 1 FP/image, lenient)", "",
             "Context is derived from the boxes: *rack or stack* = another pallet box directly above/below, "
             "or bottom edge in the upper 65% of the image; *floor* = everything else. "
             "Spot-checked by eye: right for 61/64 wrapped and 42/48 sampled unwrapped pallets.", "",
             head, "|---" * (len(order) + 1) + "|"]
    for m, r in best.items():
        gs = curves[f"{m} | {r['prompt']} | lenient"]["gt_scores"]
        thr = r[f"thr@{BUDGET}fp"]
        cells = []
        for key in order:
            ids = groups[key]
            found = sum(1 for i in ids if gs[i] is not None and gs[i] >= thr)
            cells.append(f"{100 * found / len(ids):.0f}% ({found}/{len(ids)})" if ids else "-")
        lines.append(f"| {MODEL_NAMES.get(m, m)} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def fp_audit_table():
    path = EVAL / "fp_audit.json"
    if not path.exists():
        return ""
    au = load_json(path)
    counts = defaultdict(int)
    for d in au["detections"]:
        counts[d["verdict"]] += 1
    n = len(au["detections"])
    lines = [f"### What are the false positives? ({MODEL_NAMES.get(au['model'], au['model'])}, `{au['prompt']}`)", "",
             f"Hand audit of the {n} highest-scoring false positives (scores 0.23-0.40):", "",
             "| What the box is on | Count |", "|---|---|"]
    lines += [f"| {k} | {v} ({100 * v / n:.0f}%) |" for k, v in sorted(counts.items(), key=lambda kv: -kv[1])]
    return "\n".join(lines) + "\n"


def pct(v):
    return f"{100 * v:.0f}%"


def ci(txt):
    lo, hi = (float(v) for v in txt.split("-"))
    return f"{100 * lo:.0f}–{100 * hi:.0f}%"


def summary(best, best_strict, rows):
    preds_meta = {m: load_json(RESULTS / "preds" / f"{m}.json") for m in best}
    strict = {(r["model"], r["prompt"]): r for r in rows if r["criterion"] == "strict"}
    lines = ["| Model | Best prompt | Wrapped found (95% CI) | Not wrapped found | All found | "
             "All found, strict IoU ≥ 0.5 | Wrapped found at any threshold | ms / image (1 prompt) |",
             "|---|---|---|---|---|---|---|---|"]
    for m, r in best.items():
        s = strict[(m, r["prompt"])]
        lines.append(f"| {MODEL_NAMES.get(m, m)} | `{r['prompt']}` | {pct(r[f'wrapped@{BUDGET}fp'])} "
                     f"({ci(r['wrapped@1.0fp_ci95'])}) | {pct(r[f'plain@{BUDGET}fp'])} | "
                     f"{pct(r[f'all@{BUDGET}fp'])} | {pct(s[f'all@{BUDGET}fp'])} | {pct(r['max_recall_wrapped'])} | "
                     f"{preds_meta[m].get('ms_per_image_one_prompt', 0):.0f} |")
    lines += ["", "Each model at the threshold that gives 1 false positive per image (lenient match unless noted). "
              "Timings: GTX 1660 Ti, fp32, batch 1.", "",
              "### Every prompt (lenient, 1 FP/image)", "",
              "| Model | Prompt | Wrapped | Not wrapped | All |", "|---|---|---|---|---|"]
    for r in rows:
        if r["criterion"] == "lenient":
            lines.append(f"| {MODEL_NAMES.get(r['model'], r['model'])} | `{r['prompt']}` | {pct(r[f'wrapped@{BUDGET}fp'])} "
                         f"| {pct(r[f'plain@{BUDGET}fp'])} | {pct(r[f'all@{BUDGET}fp'])} |")
    (RESULTS / "summary.md").write_text("\n".join(lines) + "\n")


def main():
    rows = load_rows()
    curves = load_json(RESULTS / "curves.json")
    gt = load_json(EVAL / "gt.json")
    best = best_configs(rows, "lenient")
    best_strict = {m: next(r for r in rows if r["model"] == m and r["prompt"] == b["prompt"] and r["criterion"] == "strict")
                   for m, b in best.items()}
    plot_curves(best, curves)
    for m, r in best.items():
        f, mi = galleries(m, r, gt)
        print(f"{m:<14} best prompt {r['prompt']!r:<36} wrapped found {f}, missed {mi}")
    summary(best, best_strict, rows)
    with open(RESULTS / "summary.md", "a") as f:
        f.write("\n" + breakdown(best, curves, gt))
        f.write("\n" + fp_audit_table())
    txt = (RESULTS / "summary.md").read_text()
    print(txt.split("### Every")[0])
    print("### Is it" + txt.split("### Is it")[1])


if __name__ == "__main__":
    main()
