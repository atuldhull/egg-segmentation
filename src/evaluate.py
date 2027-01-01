"""Task 3: score the final method against the SAM masks.

    python src/evaluate.py          eval photos (run three times: at T11, T17 and T20, see the report)
    python src/evaluate.py blind    44 photos from other places (data/extra), with T17 for comparison
    python src/evaluate.py dev      dev photos (weights were fitted on these, so slightly optimistic)
"""
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import eggseg as eg
import metrics
import split
import trials
import trials_3d
import trials_grow

ROOT = Path(__file__).resolve().parents[1]
cv2.setNumThreads(1)


def t17(bgr):
    """The method before the light cues and the extra training photos."""
    lab = eg.to_lab(bgr)
    ell, _ = eg.fit_ellipses(lab, eg.search_outlines(lab))
    w, g = (json.loads(trials.EARLY_WEIGHTS.with_name(f"{n}_weights.json").read_text()) for n in ("choose", "grow"))
    rows = eg.cues(lab, ell)
    prob = eg.egg_probability(rows, w)
    keep = eg.choose(lab, ell, prob, **trials.EARLY)
    keep = eg.grow(eg.grow_options(lab, ell, rows, prob, keep, light=False), keep, g)
    masks = [eg.ellipse_mask(ell[k], lab.shape) for k in keep]
    return eg.to_label([eg.grabcut(eg.shrink(bgr, lab), m, [o for o in masks if o is not m]) for m in masks], bgr.shape)


def run(photo):
    bgr, true = trials_3d.read(photo)
    cv2.setRNGSeed(0)  # GrabCut uses random numbers
    label, prob = eg.segment(bgr)
    cv2.imwrite(str(ROOT / f"results/predictions/{photo if isinstance(photo, str) else f'{photo:03d}'}.png"), label)
    if isinstance(photo, str):
        cv2.setRNGSeed(0)
        old = metrics.score(t17(bgr), true)
        return dict(photo=photo, **metrics.score(label, true), top_probability=max(prob), t17_iou=old["iou"], t17_eggs_matched=old["eggs_matched"])
    # was a good ellipse available, i.e. is a failure the search's fault or the choice's?
    lab = eg.to_lab(bgr)
    ell, _ = eg.fit_ellipses(lab, eg.search_outlines(lab))
    t = cv2.resize(true, lab.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    masks = [eg.ellipse_mask(e, t.shape) for e in ell]
    best = min(max((m & (t == k)).sum() / (m | (t == k)).sum() for m in masks) for k in range(1, t.max() + 1))
    return dict(photo=photo, **metrics.score(label, true), best_available_iou=best, top_probability=max(prob))


def main(side):
    scenes = {p: s for p, (s, d) in split.load().items() if d == side} or {p: "other places" for p in trials_3d.extra_photos("blind")}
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
    if side == "blind":
        print(f"  T17 on the same photos: mean {col('t17_iou').mean():.3f}  median {np.median(col('t17_iou')):.3f}  matched {col('t17_eggs_matched').sum():.0f}")
        print("  95 % interval of the gain:", np.percentile((col("iou") - col("t17_iou"))[draw].mean(1), [2.5, 97.5]).round(3))
    m, f, t = col("eggs_matched").sum(), col("eggs_found").sum(), col("eggs_true").sum()
    print(f"  eggs: {t:.0f} true, {f:.0f} found, {m:.0f} matched (IoU >= 0.5)")
    for s in sorted(set(scenes.values())):
        print(f"  {s:14s}", " ".join(f"{r['photo']}:{r['iou']:.2f}" for r in rows if r["scene"] == s))


if __name__ == "__main__":
    main(next((s for s in ("dev", "blind") if s in sys.argv), "eval"))
