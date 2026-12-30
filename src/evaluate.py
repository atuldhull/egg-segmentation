"""Task 3: score the final method against the SAM masks.

    python src/evaluate.py          eval photos (run twice: at T11 and at T17, see the report)
    python src/evaluate.py dev      dev photos (weights were fitted on these, so slightly optimistic)
"""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import eggseg as eg
import metrics
import split

ROOT = Path(__file__).resolve().parents[1]
cv2.setNumThreads(1)


def run(photo):
    bgr = cv2.imread(str(ROOT / f"data/images/{photo:03d}.jpg"))
    true = cv2.imread(str(ROOT / f"data/sam_masks/{photo:03d}.png"), 0)
    label, prob = eg.segment(bgr)
    cv2.imwrite(str(ROOT / f"results/predictions/{photo:03d}.png"), label)
    # was a good ellipse available, i.e. is a failure the search's fault or the choice's?
    lab = eg.to_lab(bgr)
    ell, _ = eg.fit_ellipses(lab, eg.search_outlines(lab))
    t = cv2.resize(true, lab.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    masks = [eg.ellipse_mask(e, t.shape) for e in ell]
    best = min(max((m & (t == k)).sum() / (m | (t == k)).sum() for m in masks) for k in range(1, t.max() + 1))
    return dict(photo=photo, **metrics.score(label, true), best_available_iou=best, top_probability=max(prob))


def main(side):
    scenes = {p: s for p, (s, d) in split.load().items() if d == side}
    (ROOT / "results/predictions").mkdir(exist_ok=True)
    with ProcessPoolExecutor(5) as ex:
        rows = [dict(scene=scenes[r["photo"]], **r) for r in ex.map(run, scenes)]
    with open(ROOT / f"results/{side}_per_photo.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows([{k: round(float(v), 4) if isinstance(v, (float, np.floating)) else v for k, v in r.items()} for r in rows])
    col = lambda k: np.array([r[k] for r in rows], float)
    print(side, len(rows), "photos")
    for k in ("iou", "dice", "precision", "recall", "boundary_f1"):
        print(f"  {k:12s} mean {col(k).mean():.3f}  median {np.median(col(k)):.3f}")
    print(f"  IoU >= 0.8: {(col('iou') >= 0.8).sum()}  count right: {(col('eggs_found') == col('eggs_true')).sum()}")
    draw = np.random.default_rng(0).integers(0, len(rows), (5000, len(rows)))
    print("  95 % interval of the mean IoU (bootstrap over photos):", np.percentile(col("iou")[draw].mean(1), [2.5, 97.5]).round(2))
    m, f, t = col("eggs_matched").sum(), col("eggs_found").sum(), col("eggs_true").sum()
    print(f"  eggs: {t:.0f} true, {f:.0f} found, {m:.0f} matched (IoU >= 0.5)")
    for s in sorted(set(scenes.values())):
        print(f"  {s:14s}", " ".join(f"{r['photo']}:{r['iou']:.2f}" for r in rows if r["scene"] == s))


if __name__ == "__main__":
    main("dev" if "dev" in sys.argv else "eval")
