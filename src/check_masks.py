"""How much do the reference masks depend on the SAM model? Repeats Task 1 with the largest SAM 2.1.

Same boxes, different mask model. Writes results/sam_check.csv (IoU between the two masks per photo).
"""
import csv

import cv2
import numpy as np

import metrics
import sam_masks

OUT = sam_masks.ROOT / "results/cache/sam_large"

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    photos = sorted((sam_masks.ROOT / "data/images").glob("*.jpg"))
    todo = [p for p in photos if not (OUT / f"{p.stem}.png").exists()]
    if todo:
        sam_masks.predict(todo, "facebook/sam2.1-hiera-large", OUT)
    rows = []
    for p in photos:
        small, large = (cv2.imread(str(d / f"{p.stem}.png"), 0) for d in (sam_masks.ROOT / "data/sam_masks", OUT))
        s = metrics.score(large, small)
        rows.append(dict(photo=int(p.stem), iou=round(s["iou"], 4), boundary_f1=round(s["boundary_f1"], 4)))
    with open(sam_masks.ROOT / "results/sam_check.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    iou = np.array([r["iou"] for r in rows])
    print(f"IoU small vs large SAM: mean {iou.mean():.3f}, median {np.median(iou):.3f}, below 0.9:", {r["photo"]: r["iou"] for r in rows if r["iou"] < 0.9})
