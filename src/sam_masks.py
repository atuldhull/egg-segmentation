"""Task 1: egg masks from pretrained models (no training).

Grounding DINO turns the text "an egg." into boxes, SAM 2.1 turns each box into a mask.
Boxes that were wrong when checked by eye are replaced in data/box_fixes.json.
Output: data/sam_masks/NNN.png, 0 = background, 1..n = egg number.

All photos:   python src/sam_masks.py
Some photos:  python src/sam_masks.py 031 105
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.ops import nms
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, Sam2Model, Sam2Processor

ROOT = Path(__file__).resolve().parents[1]
DEV = "cuda" if torch.cuda.is_available() else "cpu"
DINO, SAM = "IDEA-Research/grounding-dino-tiny", "facebook/sam2.1-hiera-small"
COLOURS = [(60, 60, 255), (255, 120, 0), (0, 200, 0), (0, 200, 255), (255, 0, 255)]


@torch.no_grad()
def predict(paths, sam_name=SAM, out_dir=ROOT / "data/sam_masks"):
    dino_p, sam_p = AutoProcessor.from_pretrained(DINO), Sam2Processor.from_pretrained(sam_name)
    dino = AutoModelForZeroShotObjectDetection.from_pretrained(DINO).to(DEV).eval()
    sam = Sam2Model.from_pretrained(sam_name).to(DEV).eval()
    fixes = json.loads((ROOT / "data/box_fixes.json").read_text())["boxes"]
    for path in paths:
        im = Image.open(path).convert("RGB")
        x = dino_p(images=im, text="an egg.", return_tensors="pt").to(DEV)
        r = dino_p.post_process_grounded_object_detection(
            dino(**x), x.input_ids, threshold=0.25, text_threshold=0.2, target_sizes=[im.size[::-1]])[0]
        keep = nms(r["boxes"], r["scores"], 0.5)
        boxes = r["boxes"][keep].cpu().round().int().tolist()
        boxes = fixes.get(path.stem, boxes)
        label = np.zeros((im.height, im.width), np.uint8)
        if boxes:
            y = sam_p(images=im, input_boxes=[boxes], return_tensors="pt").to(DEV)
            out = sam(**y, multimask_output=False)
            masks = sam_p.post_process_masks(out.pred_masks.cpu(), y["original_sizes"].cpu())[0][:, 0].numpy() > 0
            for k, m in enumerate(masks, 1):
                label[m & (label == 0)] = k
        cv2.imwrite(str(out_dir / f"{path.stem}.png"), label)


def draw_sheets():
    fixes = json.loads((ROOT / "data/box_fixes.json").read_text())["boxes"]
    tiles = []
    for path in sorted((ROOT / "data/images").glob("*.jpg")):
        view = cv2.imread(str(path))
        label = cv2.imread(str(ROOT / f"data/sam_masks/{path.stem}.png"), 0)
        for k in range(1, label.max() + 1):
            m = label == k
            view[m] = (view[m] * 0.45 + np.array(COLOURS[(k - 1) % 5]) * 0.55).astype(np.uint8)
        view = cv2.resize(view, (240, 240))
        cv2.putText(view, f"{path.stem}:{label.max()}{' fixed' if path.stem in fixes else ''}", (4, 22), 0, 0.7, (0, 255, 255), 2)
        tiles.append(view)
    while len(tiles) % 10:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + 10]) for i in range(0, len(tiles), 10)]
    cv2.imwrite(str(ROOT / "results/task1_sheet_a.jpg"), np.vstack(rows[:6]))
    cv2.imwrite(str(ROOT / "results/task1_sheet_b.jpg"), np.vstack(rows[6:]))


if __name__ == "__main__":
    images = sorted((ROOT / "data/images").glob("*.jpg"))
    predict([p for p in images if p.stem in sys.argv[1:]] or images)
    draw_sheets()
