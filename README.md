# Do open-vocabulary detectors find stretch-wrapped pallets?

A one-evening evaluation. The question comes from a hiring side quest: *200 camera images
from a pallet station, 30 of them with stretch-wrapped pallets that classical detection
struggles with. How would you find out in one evening whether an open-vocabulary model
detects all pallets, the wrapped ones included, and what would you show the team the
next morning?*

This repo runs that plan for real on public data: six open-vocabulary detectors,
200 images from one warehouse, and every close-range pallet tagged as wrapped or not.

## The morning summary

- **No: out of the box, none of them finds all pallets.** The best model (OWLv2) finds
  **53% of wrapped and 34% of unwrapped pallets** at 1 false alarm per image.
- **The stretch film is not the problem; the scene is.** Pallets standing on the floor
  are found about equally often wrapped or not: OWLv2 finds 71% of wrapped and 63% of
  unwrapped ones. On racks and in stacks every model collapses, wrapped or not: OWLv2
  finds **18% of wrapped and 19% of unwrapped** pallets there.
- **The models see most pallets but aren't confident about them.** Accept 10 false boxes
  per image and OWLv2 finds **86% of wrapped and 77% of unwrapped** pallets; accept every
  box and it reaches 88%. Most misses are low-confidence boxes buried among false alarms,
  not pallets the model can't see.
- **The fast, robot-friendly models don't know the word "pallet".** YOLO-World (35 ms)
  finds 4% of pallets. It detects people at 0.95 confidence and boxes at 0.73 in the same
  images, so this is a vocabulary gap. YOLOE (39 ms) does better at 21%, but it never
  goes beyond 42% of wrapped pallets at any threshold.
- **Most of the top "false positives" are on real pallets.** I checked OWLv2's 48
  highest-scoring false alarms by hand: only 17 are on something that isn't a pallet.
  The other 31 sit on real pallets but don't match the labels: a box drawn differently
  (12), a second box on a pallet already found (8), one box around a whole stack (8), or
  no label at all (3). Before tuning thresholds, agree on what a "pallet box" is: only
  the wooden base, or base plus load.
- **Recommendation:** don't deploy zero-shot. Use OWLv2 at a low threshold as an
  **auto-labeler**: at about 10 false boxes per image it pre-draws roughly 80% of pallets,
  and deleting a wrong box is much faster than drawing a missing one. Then fine-tune a
  fast detector (such as YOLO) on those site images. Spend the labelling effort on
  pallets on racks and in stacks, not on wrapped ones. Collect more wrapped examples
  before drawing conclusions: 64 pallets give a ±15-point confidence interval.

![recall vs false positives](results/figures/curves.png)

## Results

All 200 images, every model at the threshold that gives **1 false positive per image**:

| Model | Best prompt | Wrapped found (95% CI) | Not wrapped found | All found | All found, strict IoU ≥ 0.5 | Wrapped found at any threshold | ms / image (1 prompt) |
|---|---|---|---|---|---|---|---|
| OWLv2 (base) | `wooden pallet` | 53% (38–69%) | 34% | 34% | 23% | 88% | 648 |
| OWLv2 + 3 example crops | `example crop 1` | 50% (38–64%) | 14% | 18% | 0% | 77% | 631 |
| Grounding DINO (base) | `wooden pallet` | 48% (35–63%) | 28% | 28% | 16% | 91% | 890 |
| Grounding DINO (tiny) | `wooden pallet` | 48% (37–62%) | 24% | 25% | 6% | 92% | 746 |
| YOLOE-11 (L) | `ensemble: all` | 42% (29–57%) | 21% | 21% | 8% | 42% | 39 |
| YOLO-World v2 (L) | `ensemble: all` | 8% (2–15%) | 4% | 4% | 2% | 8% | 35 |

YOLO-World and YOLOE never output enough boxes to reach 1 false positive per image, so
their row shows every box they produce. Timings are on a laptop GTX 1660 Ti (6 GB), fp32,
batch 1. Every prompt for every model
is listed in [results/summary.md](results/summary.md), and the raw numbers are in
[results/metrics.csv](results/metrics.csv).

### Is it the wrap, or the scene?

Overall, wrapped pallets come out *ahead* (53% vs 34%). That is only because two-thirds
of them stand on the floor, where every model does best, while two-thirds of the unwrapped
ones sit on racks or in stacks of empty pallets. Split by scene, the wrap makes little
difference:

| Model | floor: wrapped (n=42) | floor: not wrapped (n=173) | rack or stack: wrapped (n=22) | rack or stack: not wrapped (n=338) |
|---|---|---|---|---|
| OWLv2 (base) | 71% | 63% | 18% | 19% |
| Grounding DINO (base) | 67% | 55% | 14% | 14% |
| Grounding DINO (tiny) | 62% | 43% | 23% | 14% |
| YOLOE-11 (L) | 60% | 42% | 9% | 11% |

The scene is derived from the boxes. *rack or stack*: another pallet box directly above or
below, or the bottom edge in the upper 65% of the image. *floor*: everything else. I
checked this rule by eye. It is right for 61 of the 64 wrapped pallets, and for 42 of 48
randomly sampled unwrapped ones; every miss was a floor pallet put in "rack or stack". The
groups are still not perfectly matched: the wrapped floor pallets are mostly in open
staging areas, while many unwrapped ones stand in the bottom bay of a rack, where they are
harder to see. With 22 to 42 wrapped pallets per group, the confidence intervals are wide.

### What the misses and false alarms look like

- [results/figures/wrapped_owlv2.jpg](results/figures/wrapped_owlv2.jpg) shows every wrapped
  pallet: red tiles are missed, green are found. The green box is the label, the magenta
  box the model's best guess. About half the misses are loads on rack levels, where the
  model boxes the whole wrapped load at a score a little below the 0.17 cut-off. Black
  crate stacks on the floor are another common miss. There is one gallery per model.
- [results/figures/false_pos_owlv2.jpg](results/figures/false_pos_owlv2.jpg) shows the
  16 highest-scoring false alarms. The hand audit of the top 48
  ([data/eval/fp_audit.json](data/eval/fp_audit.json)) found:

| What the box is on | Count |
|---|---|
| real pallet, box drawn differently from the LOCO label (IoU 0.28–0.5) | 12 |
| not a pallet (shelf section, side of a crate stack, aisle) | 11 |
| second box on a pallet that was already found | 8 |
| one box around a stack or row of several pallets | 8 |
| pallet-like object (roll cage, pallet truck, trolley) | 6 |
| real pallet with no label at all | 3 |

### Things that did not help

- **Wrap-specific prompts.** For OWLv2 and Grounding DINO, `stretch-wrapped pallet` and
  `pallet wrapped in plastic film` find wrapped pallets no better than plain `pallet`
  (OWLv2: 55% and 45% vs 55%; DINO base: 41% and 41% vs 45%). `shrink-wrapped goods on a
  pallet` is worse for both. YOLOE is the exception: it barely knows `pallet` (3%), but
  `stretch-wrapped pallet` gets 27% of wrapped pallets.
- **Prompt ensembles** (several prompts merged) raise the any-threshold ceiling to 94–95%
  for OWLv2 and Grounding DINO. At 1 false positive per image, though, they find fewer
  pallets overall than the best single prompt, because they add false alarms too. Only for YOLOE, whose single
  prompts are weak, does the ensemble come out best.
- **Image examples instead of text** (OWLv2 image-guided, 3 crops of wrapped loads from
  another LOCO warehouse, [query_crops.jpg](results/figures/query_crops.jpg)). The best
  crop matches text prompts on wrapped pallets (50%) but finds only 14% of unwrapped ones:
  it matches "wrapped load", not "pallet". Merging the three crops makes it worse, because
  each crop's scores sit on a different scale.

## Caveats

- **Small numbers.** 64 wrapped pallets in 44 images. The 95% confidence intervals
  (bootstrapped over images) are about ±15 points, so differences of under about 10
  points between models are noise.
- **One warehouse.** All images come from LOCO subset 5, chosen as the "one pallet station"
  stand-in because it has many wrapped pallets. The camera is handheld and moving, not
  a fixed station camera, so there is more blur and more pallets on racks than a station
  would see.
- **The wrap tags are mine, the boxes are LOCO's.** Wrapped or not was tagged visually
  from crops (procedure below). 79 pallets where it was unclear are left out of the
  wrapped/unwrapped split but count in "All".
- **The threshold is picked on the test images.** The 1-false-positive-per-image threshold
  is set on the same 200 images it is measured on. That favours every model equally, but
  on new data the numbers would be a little lower.
- **LOCO labels only the wooden base**, not the load. A box around pallet plus load is a
  correct detection for a robot but fails IoU ≥ 0.5. That is why the main numbers use a
  lenient match (below), and the strict numbers are reported next to them.

## Method

**Data.** [LOCO](https://github.com/tum-fml/loco) (Logistics Objects in Context, TU Munich)
is a set of real warehouse images with COCO-format boxes. Its pallet category labels
the pallet base.

**Evaluation set** ([src/01_candidates.py](src/01_candidates.py)). 200 images from subset 5,
taken at least 3 s apart in each camera sequence (LOCO is recorded while walking, so
neighbouring frames are near-duplicates), shuffled with seed 0. The list is committed as
[data/eval/eval_ids.json](data/eval/eval_ids.json). The script also skips images that are
unreadable, and about 350 were corrupt in my download, so a clean download would make it
pick a different 200.

**Scope.** A pallet counts if its box is at least 15% of the image width, i.e. it is
close enough that a robot at the station would act on it. That gives 654 pallets. The
3,347 smaller, far-away pallets are *ignore regions*: detecting them is neither rewarded
nor penalised.

**Wrap tags** ([src/02b_pallet_crops.py](src/02b_pallet_crops.py),
[data/eval/tags.json](data/eval/tags.json)). Every in-scope pallet was rendered as a
numbered crop that includes the space above it, so the load and any film are visible.
Each was tagged *wrapped* (64), *not wrapped* (511) or *unclear* (79). Dark crate stacks
were re-checked at full resolution.

**Detectors** ([src/04_detect.py](src/04_detect.py)). Six prompts (`pallet`,
`wooden pallet`, `euro pallet`, `stretch-wrapped pallet`, `pallet wrapped in plastic
film`, `shrink-wrapped goods on a pallet`), plus two ensembles: the 3 generic prompts,
and all 6. Each model keeps every box down to a score of 0.01, so the full
recall-versus-false-alarm curve can be computed afterwards without re-running the model.

| Model | Checkpoint | How prompts are run |
|---|---|---|
| OWLv2 | `google/owlv2-base-patch16-ensemble` | all prompts in one pass |
| OWLv2 image-guided | same, queries = 3 crops from LOCO subset 2 | one pass |
| Grounding DINO | `IDEA-Research/grounding-dino-{tiny,base}` | one pass per prompt |
| YOLO-World v2 | `yolov8l-worldv2.pt` (ultralytics) | text embedded once, one pass |
| YOLOE-11 | `yoloe-11l-seg.pt` (ultralytics) | text embedded once, one pass |

**Matching** ([src/05_evaluate.py](src/05_evaluate.py)). COCO-style greedy matching by
score. *strict*: IoU ≥ 0.5 with the label. *lenient*: strict, **or** the box covers at
least 70% of the labelled base with at least 50% horizontal overlap. This counts
"pallet plus load" boxes, which a robot can still use. A second box on an already-matched
pallet is a false positive.

**Operating point.** Recall at the score threshold that gives 0.5, 1 or 2 false positives
per image; 1 is reported. A 95% CI on wrapped recall comes from a bootstrap over images.

## Reproduce

Needs Python 3.12 and an NVIDIA GPU with at least 3 GB of memory (the biggest model,
Grounding DINO base, peaks at 2.2 GB). All six detectors take about 45 minutes on a
GTX 1660 Ti; OWLv2 alone takes about 3.

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt

# LOCO images (~770 MB) and labels
mkdir -p data/raw
curl -L -o data/raw/dataset.zip "https://webdisk.ads.mwn.de/Handlers/AnonymousDownload.ashx?folder=73e976ba&path=LOCO%5Cv1%5Cdataset.zip"
curl -L -o data/raw/loco-all-v1.json https://raw.githubusercontent.com/tum-fml/loco/main/rgb/loco-all-v1.json

cd src
python 03_build_eval.py              # -> data/eval/images/, data/eval/gt.json
                                     #    (from the committed data/eval/eval_ids.json and tags.json)
for m in owlv2 owlv2-fewshot gdino-tiny gdino-base yoloworld yoloe; do
    python 04_detect.py $m           # -> results/preds/<model>.json
done
python 05_evaluate.py                # -> results/metrics.csv, results/curves.json
python 06_report.py                  # -> results/summary.md, results/figures/
```

The model predictions are committed in `results/preds/`, so steps 05 and 06 run without
a GPU. Run `python 04_detect.py MODEL 3` to smoke-test a model on 3 images.

| Script | What it does |
|---|---|
| `common.py` | paths, LOCO loading (images read straight from the zip), in-scope rule |
| `01_candidates.py` | picks the 200 evaluation images |
| `02_contact_sheets.py`, `02b_pallet_crops.py` | numbered sheets of images and pallet crops, for tagging |
| `03_build_eval.py` | writes the evaluation set: images plus `gt.json` with wrap tags |
| `04_detect.py` | runs one detector with all prompts, saves every box down to a score of 0.01 |
| `05_evaluate.py` | matching, recall-versus-false-alarm curves, operating points, bootstrap CI |
| `06_report.py` | summary tables, curves, miss and false-alarm galleries |
| `07_fp_audit.py` | renders the top false alarms of one model for the hand audit |

## Credits

Images and boxes: [LOCO](https://github.com/tum-fml/loco) (CC0-1.0), TU Munich, Chair of Materials
Handling, Material Flow, Logistics. Models: OWLv2 and Grounding DINO through Hugging Face
`transformers`; YOLO-World and YOLOE through `ultralytics` (AGPL-3.0).

## License

The code and the tags in this repo are released under the [MIT License](LICENSE). The LOCO
images and boxes are CC0. The models and libraries keep their own licences.
