| Model | Best prompt | Wrapped found (95% CI) | Not wrapped found | All found | All found, strict IoU ≥ 0.5 | Wrapped found at any threshold | ms / image (1 prompt) |
|---|---|---|---|---|---|---|---|
| OWLv2 (base) | `wooden pallet` | 53% (38–69%) | 34% | 34% | 23% | 88% | 648 |
| OWLv2 + 3 example crops | `example crop 1` | 50% (38–64%) | 14% | 18% | 0% | 77% | 631 |
| Grounding DINO (base) | `wooden pallet` | 48% (35–63%) | 28% | 28% | 16% | 91% | 890 |
| Grounding DINO (tiny) | `wooden pallet` | 48% (37–62%) | 24% | 25% | 6% | 92% | 746 |
| YOLOE-11 (L) | `ensemble: all` | 42% (29–57%) | 21% | 21% | 8% | 42% | 39 |
| YOLO-World v2 (L) | `ensemble: all` | 8% (2–15%) | 4% | 4% | 2% | 8% | 35 |

Each model at the threshold that gives 1 false positive per image (lenient match unless noted). Timings: GTX 1660 Ti, fp32, batch 1.

### Every prompt (lenient, 1 FP/image)

| Model | Prompt | Wrapped | Not wrapped | All |
|---|---|---|---|---|
| Grounding DINO (base) | `pallet` | 45% | 24% | 25% |
| Grounding DINO (base) | `wooden pallet` | 48% | 28% | 28% |
| Grounding DINO (base) | `euro pallet` | 47% | 17% | 19% |
| Grounding DINO (base) | `stretch-wrapped pallet` | 41% | 20% | 22% |
| Grounding DINO (base) | `pallet wrapped in plastic film` | 41% | 11% | 14% |
| Grounding DINO (base) | `shrink-wrapped goods on a pallet` | 14% | 9% | 10% |
| Grounding DINO (base) | `ensemble: generic` | 50% | 23% | 25% |
| Grounding DINO (base) | `ensemble: all` | 38% | 19% | 20% |
| Grounding DINO (tiny) | `pallet` | 53% | 23% | 25% |
| Grounding DINO (tiny) | `wooden pallet` | 48% | 24% | 25% |
| Grounding DINO (tiny) | `euro pallet` | 50% | 19% | 22% |
| Grounding DINO (tiny) | `stretch-wrapped pallet` | 47% | 21% | 23% |
| Grounding DINO (tiny) | `pallet wrapped in plastic film` | 55% | 16% | 19% |
| Grounding DINO (tiny) | `shrink-wrapped goods on a pallet` | 20% | 9% | 11% |
| Grounding DINO (tiny) | `ensemble: generic` | 50% | 21% | 23% |
| Grounding DINO (tiny) | `ensemble: all` | 50% | 18% | 21% |
| OWLv2 + 3 example crops | `example crop 1` | 50% | 14% | 18% |
| OWLv2 + 3 example crops | `example crop 2` | 6% | 3% | 3% |
| OWLv2 + 3 example crops | `example crop 3` | 23% | 8% | 9% |
| OWLv2 + 3 example crops | `ensemble: all` | 23% | 8% | 9% |
| OWLv2 (base) | `pallet` | 55% | 32% | 32% |
| OWLv2 (base) | `wooden pallet` | 53% | 34% | 34% |
| OWLv2 (base) | `euro pallet` | 48% | 28% | 29% |
| OWLv2 (base) | `stretch-wrapped pallet` | 55% | 33% | 33% |
| OWLv2 (base) | `pallet wrapped in plastic film` | 45% | 26% | 27% |
| OWLv2 (base) | `shrink-wrapped goods on a pallet` | 48% | 18% | 20% |
| OWLv2 (base) | `ensemble: generic` | 50% | 29% | 29% |
| OWLv2 (base) | `ensemble: all` | 50% | 24% | 26% |
| YOLOE-11 (L) | `pallet` | 3% | 2% | 2% |
| YOLOE-11 (L) | `wooden pallet` | 8% | 10% | 9% |
| YOLOE-11 (L) | `euro pallet` | 5% | 3% | 3% |
| YOLOE-11 (L) | `stretch-wrapped pallet` | 27% | 12% | 12% |
| YOLOE-11 (L) | `pallet wrapped in plastic film` | 0% | 0% | 0% |
| YOLOE-11 (L) | `shrink-wrapped goods on a pallet` | 17% | 4% | 5% |
| YOLOE-11 (L) | `ensemble: generic` | 14% | 13% | 12% |
| YOLOE-11 (L) | `ensemble: all` | 42% | 21% | 21% |
| YOLO-World v2 (L) | `pallet` | 0% | 0% | 0% |
| YOLO-World v2 (L) | `wooden pallet` | 0% | 1% | 1% |
| YOLO-World v2 (L) | `euro pallet` | 0% | 0% | 0% |
| YOLO-World v2 (L) | `stretch-wrapped pallet` | 0% | 0% | 0% |
| YOLO-World v2 (L) | `pallet wrapped in plastic film` | 0% | 0% | 0% |
| YOLO-World v2 (L) | `shrink-wrapped goods on a pallet` | 8% | 2% | 2% |
| YOLO-World v2 (L) | `ensemble: generic` | 0% | 1% | 1% |
| YOLO-World v2 (L) | `ensemble: all` | 8% | 4% | 4% |

### Is it the wrap, or the scene? (recall at 1 FP/image, lenient)

Context is derived from the boxes: *rack or stack* = another pallet box directly above/below, or bottom edge in the upper 65% of the image; *floor* = everything else. Spot-checked by eye: right for 61/64 wrapped and 42/48 sampled unwrapped pallets.

| Model | floor: wrapped (n=42) | floor: not wrapped (n=173) | rack or stack: wrapped (n=22) | rack or stack: not wrapped (n=338) |
|---|---|---|---|---|
| OWLv2 (base) | 71% (30/42) | 63% (109/173) | 18% (4/22) | 19% (64/338) |
| OWLv2 + 3 example crops | 69% (29/42) | 23% (39/173) | 14% (3/22) | 10% (35/338) |
| Grounding DINO (base) | 67% (28/42) | 55% (95/173) | 14% (3/22) | 14% (49/338) |
| Grounding DINO (tiny) | 62% (26/42) | 43% (74/173) | 23% (5/22) | 14% (49/338) |
| YOLOE-11 (L) | 60% (25/42) | 42% (72/173) | 9% (2/22) | 11% (37/338) |
| YOLO-World v2 (L) | 12% (5/42) | 4% (7/173) | 0% (0/22) | 3% (11/338) |

### What are the false positives? (OWLv2 (base), `wooden pallet`)

Hand audit of the 48 highest-scoring false positives (scores 0.23-0.40):

| What the box is on | Count |
|---|---|
| real pallet, box does not line up with the LOCO label (IoU 0.28-0.5) | 12 (25%) |
| not a pallet (shelf section, side of a crate stack, aisle) | 11 (23%) |
| second box on a pallet that was already found (duplicate) | 8 (17%) |
| one box around a stack/row of several pallets | 8 (17%) |
| pallet-like object (roll cage, pallet truck, trolley) | 6 (12%) |
| real pallet with no label at all | 3 (6%) |
