"""Run open-vocabulary detectors on the evaluation set and save every raw detection.

usage: python 04_detect.py MODEL [N]    MODEL in: owlv2, owlv2-fewshot, gdino-tiny, gdino-base, yoloworld, yoloe
                                        N: smoke test on the first N images (-> results/smoke/)

Each prompt is scored independently, so prompt sets can be compared (and
ensembled) later in 05_evaluate.py without rerunning anything.
Output: results/preds/<MODEL>.json
  {"model": ..., "prompts": [...], "ms_per_image": float,
   "images": {image_id: {prompt: [[x, y, w, h, score], ...]}}}
Runs one image at a time to keep RAM/VRAM low (this laptop has 6 GB for WSL).
"""
import sys
import time

import torch
from PIL import Image
from torchvision.ops import batched_nms, nms

from common import EVAL, RESULTS, load_json, save_json

PROMPTS = [
    "pallet",
    "wooden pallet",
    "euro pallet",
    "stretch-wrapped pallet",
    "pallet wrapped in plastic film",
    "shrink-wrapped goods on a pallet",
]
MIN_SCORE = 0.01   # keep low: thresholds are swept later
MAX_DET = 100      # per prompt per image, after NMS
NMS_IOU = 0.5
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def to_list(boxes_xyxy, scores):
    """NMS, cap and convert to [[x, y, w, h, score], ...]."""
    keep = scores >= MIN_SCORE
    boxes_xyxy, scores = boxes_xyxy[keep], scores[keep]
    keep = nms(boxes_xyxy, scores, NMS_IOU)[:MAX_DET]
    out = []
    for (x0, y0, x1, y1), s in zip(boxes_xyxy[keep].tolist(), scores[keep].tolist()):
        out.append([round(x0, 1), round(y0, 1), round(x1 - x0, 1), round(y1 - y0, 1), round(s, 4)])
    return out


def cxcywh_to_xyxy(b, sx, sy):
    cx, cy, w, h = b.unbind(-1)
    return torch.stack([(cx - w / 2) * sx, (cy - h / 2) * sy, (cx + w / 2) * sx, (cy + h / 2) * sy], -1)


# ---------------------------------------------------------------- OWLv2
class OWLv2:
    name = "owlv2"
    passes = 1  # all prompts share one forward pass

    def __init__(self):
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        mid = "google/owlv2-base-patch16-ensemble"
        self.proc = Owlv2Processor.from_pretrained(mid)
        self.model = Owlv2ForObjectDetection.from_pretrained(mid).to(DEV).eval()

    @torch.no_grad()
    def __call__(self, im):
        inp = self.proc(text=[PROMPTS], images=im, return_tensors="pt").to(DEV)
        out = self.model(**inp)
        scores = out.logits[0].sigmoid()                      # (N boxes, n prompts)
        side = max(im.size)                                   # image is padded to a square
        boxes = cxcywh_to_xyxy(out.pred_boxes[0], side, side)
        boxes[:, 0::2] = boxes[:, 0::2].clamp(0, im.width)
        boxes[:, 1::2] = boxes[:, 1::2].clamp(0, im.height)
        return {p: to_list(boxes.cpu(), scores[:, k].cpu()) for k, p in enumerate(PROMPTS)}


# ---------------------------------------------------------------- Grounding DINO
class GDINO:
    def __init__(self, size):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.name = f"gdino-{size}"
        self.passes = len(PROMPTS)  # one forward pass per prompt
        mid = f"IDEA-Research/grounding-dino-{size}"
        self.proc = AutoProcessor.from_pretrained(mid)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(mid).to(DEV).eval()
        special = set(self.proc.tokenizer.all_special_ids) | set(self.proc.tokenizer.convert_tokens_to_ids(["."]))
        self.special = special

    @torch.no_grad()
    def __call__(self, im):
        res = {}
        for p in PROMPTS:  # one prompt per pass: no interference between phrases
            inp = self.proc(images=im, text=p.lower() + ".", return_tensors="pt").to(DEV)
            out = self.model(**inp)
            ids = inp["input_ids"][0]
            mask = torch.tensor([int(t) not in self.special for t in ids], device=DEV)
            logits = out.logits[0].sigmoid()[:, : len(ids)]   # (900 queries, tokens)
            scores = logits[:, mask].max(-1).values
            boxes = cxcywh_to_xyxy(out.pred_boxes[0], im.width, im.height)
            res[p] = to_list(boxes.cpu(), scores.cpu())
        return res


# ---------------------------------------------------------------- YOLO-World
class YOLOWorld:
    """All prompts as classes in one pass. YOLO-World scores every class with an
    independent sigmoid and its NMS is per class, so this equals one pass per
    prompt - without re-encoding the text on every image (which costs ~6 s)."""

    name = "yoloworld"
    passes = 1

    def __init__(self):
        from ultralytics import YOLOWorld as YW

        self.model = YW("yolov8l-worldv2.pt")
        self.model.set_classes(PROMPTS)   # text embeddings computed once

    def __call__(self, im):
        r = self.model.predict(im, conf=MIN_SCORE, iou=NMS_IOU, max_det=MAX_DET * len(PROMPTS),
                               agnostic_nms=False, verbose=False, device=0 if DEV == "cuda" else "cpu")[0]
        b = r.boxes
        boxes, conf, cls = b.xyxy.cpu(), b.conf.cpu(), b.cls.cpu().long()
        return {p: to_list(boxes[cls == k], conf[cls == k]) for k, p in enumerate(PROMPTS)}


class OWLv2FewShot(OWLv2):
    """OWLv2 with image queries: crops of wrapped pallets from ANOTHER warehouse
    (LOCO subset-2, never in the eval set). OWLv2 embeds the most object-like box
    inside each crop and scores every predicted box against it."""

    name = "owlv2-fewshot"
    passes = 1
    # (LOCO image id, crop x0, y0, x1, y1): whole wrapped unit = pallet + load
    QUERIES = [(34698, (20, 60, 440, 710)), (34685, (410, 230, 790, 705)), (35270, (640, 0, 1220, 940))]

    def __init__(self):
        super().__init__()
        from common import loco, read_loco_image

        imgs, _ = loco()
        embeds, self.crops = [], []
        for iid, box in self.QUERIES:
            crop = read_loco_image(imgs[iid]).crop(box)
            self.crops.append(crop)
            q = self.proc(images=crop, return_tensors="pt").to(DEV)
            with torch.no_grad():
                fm = self.model.image_embedder(pixel_values=q["pixel_values"])[0]
                b, h, w, d = fm.shape
                feats = fm.reshape(b, h * w, d)
                _, class_embeds = self.model.class_predictor(feats)
                qboxes = self.model.box_predictor(feats, fm)[0]
            # HF's default takes the most "object-like" box, which can be a small part
            # of the crop; take the predicted box that best matches the whole crop instead.
            side = max(crop.size)
            whole = torch.tensor([[0, 0, crop.width / side, crop.height / side]], device=DEV)
            from torchvision.ops import box_iou
            idx = int(box_iou(cxcywh_to_xyxy(qboxes, 1, 1), whole)[:, 0].argmax())
            cx, cy, bw, bh = qboxes[idx].tolist()
            print(f"query {iid}: using box covering {bw * side / crop.width:.0%} x {bh * side / crop.height:.0%} of the crop")
            embeds.append(class_embeds[0, idx])
        self.queries = torch.stack(embeds)[None]                 # (1, K, D)
        self.prompts = [f"example crop {k + 1}" for k in range(len(embeds))]

    @torch.no_grad()
    def __call__(self, im):
        inp = self.proc(images=im, return_tensors="pt").to(DEV)
        fm = self.model.image_embedder(pixel_values=inp["pixel_values"])[0]
        b, h, w, d = fm.shape
        feats = fm.reshape(b, h * w, d)
        boxes = self.model.box_predictor(feats, fm)[0]
        logits, _ = self.model.class_predictor(feats, self.queries)
        scores = logits[0].sigmoid()                                # (N boxes, K queries)
        side = max(im.size)
        xyxy = cxcywh_to_xyxy(boxes, side, side)
        xyxy[:, 0::2] = xyxy[:, 0::2].clamp(0, im.width)
        xyxy[:, 1::2] = xyxy[:, 1::2].clamp(0, im.height)
        return {p: to_list(xyxy.cpu(), scores[:, k].cpu()) for k, p in enumerate(self.prompts)}


class YOLOE(YOLOWorld):
    """Newer real-time open-vocabulary YOLO (2025), text prompts embedded once."""

    name = "yoloe"

    def __init__(self):
        from ultralytics import YOLOE as YE

        self.model = YE("yoloe-11l-seg.pt")
        self.model.set_classes(PROMPTS, self.model.get_text_pe(PROMPTS))


def build(name):
    if name == "owlv2":
        return OWLv2()
    if name.startswith("gdino-"):
        return GDINO(name.split("-", 1)[1])
    if name == "yoloworld":
        return YOLOWorld()
    if name == "yoloe":
        return YOLOE()
    if name == "owlv2-fewshot":
        return OWLv2FewShot()
    raise SystemExit(f"unknown model {name}")


def main():
    name = sys.argv[1]
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else None   # smoke test: first N images
    gt = load_json(EVAL / "gt.json")
    if limit:
        gt["images"] = gt["images"][:limit]
    out_path = RESULTS / ("smoke" if limit else "preds") / f"{name}.json"
    model = build(name)

    if hasattr(model, "crops"):  # few-shot: keep the query crops for the report
        from PIL import ImageOps
        tiles = [ImageOps.pad(c, (260, 300), color="white") for c in model.crops]
        sheet = Image.new("RGB", (len(tiles) * 270, 300), "white")
        for k, t in enumerate(tiles):
            sheet.paste(t, (k * 270, 0))
        (RESULTS / "figures").mkdir(parents=True, exist_ok=True)
        sheet.save(RESULTS / "figures" / "query_crops.jpg", quality=90)

    # warm-up so the first image's timing is not inflated by CUDA init
    first = Image.open(EVAL / gt["images"][0]["file_name"]).convert("RGB")
    model(first)

    preds, times = {}, []
    for k, img in enumerate(gt["images"]):
        im = Image.open(EVAL / img["file_name"]).convert("RGB")
        if DEV == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        preds[str(img["id"])] = model(im)
        if DEV == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
        if k % 25 == 0:
            print(f"{name}: {k}/{len(gt['images'])}", flush=True)

    times.sort()
    save_json(
        {
            "model": name,
            "prompts": getattr(model, "prompts", PROMPTS),
            "ms_per_image_all_prompts": round(times[len(times) // 2], 1),  # median
            # what one prompt costs in deployment: OWLv2 pays the full pass even for a single prompt
            "ms_per_image_one_prompt": round(times[len(times) // 2] / model.passes, 1),
            "device": torch.cuda.get_device_name(0) if DEV == "cuda" else "cpu",
            "images": preds,
        },
        out_path,
    )
    if DEV == "cuda":
        print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    print("saved", out_path, f"| median ms/image: {times[len(times) // 2]:.0f} (all prompts), "
          f"{times[len(times) // 2] / model.passes:.0f} (one prompt)")


if __name__ == "__main__":
    main()
