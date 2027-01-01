"""Trials 15 to 17: making the method robust to shadows (dev photos only).

Every dev photo gets three copies with a made-up shadow line across an egg. The SAM mask stays valid
because the egg does not move. Scores are given on the real photos and on the shadowed copies,
always leave-one-scene-out (a photo and its copies stay together).

T15  the chooser itself is trained with the shadowed copies
T16  grow step (nine measurements, logistic regression) trained on real photos only
T17  grow step trained with the shadowed copies
Writes results/trials_grow.csv and data/early/grow_weights.json.
"""
import csv
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import eggseg as eg
import metrics
import split
import trials

COPIES = 3
SCENES = {p: s for p, (s, side) in split.load().items() if side == "dev"}
SIX = np.arange(12) < 6
cv2.setNumThreads(1)


def add_shadow(bgr, true, rng):
    """Darken one side of a slightly wavy line that crosses an egg (soft or sharp, slightly warm or cool)."""
    h, w = true.shape
    ys, xs = np.nonzero(true == rng.integers(1, true.max() + 1))
    r, a = np.sqrt(len(xs) / np.pi), rng.uniform(0, 2 * np.pi)
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    x, y = xx - xs.mean(), yy - ys.mean()
    d = x * np.cos(a) + y * np.sin(a) - rng.uniform(-0.55, 0.55) * r
    d += rng.uniform(0, 0.12) * r * np.sin((y * np.cos(a) - x * np.sin(a)) / r * rng.uniform(1, 3) + rng.uniform(0, 6))
    dark = 1 / (1 + np.exp(-np.clip(d / rng.uniform(1, 7), -30, 30)))
    strength, tint = rng.uniform(0.45, 0.8), 1 + rng.uniform(-0.05, 0.05, 3)
    return np.clip(bgr * (1 - dark[..., None] * (1 - strength * tint)), 0, 255).astype(np.uint8)


def candidates(job):
    photo, copy = job
    bgr, true = trials.read(photo)
    if copy:
        bgr = add_shadow(bgr, true, np.random.default_rng(1000 * photo + copy))
    lab = eg.to_lab(bgr)
    ell, _ = eg.fit_ellipses(lab, eg.search_outlines(lab))
    r = dict(photo=photo, copy=copy, lab=lab, small=eg.shrink(bgr, lab), ell=ell)
    r["cues"] = np.hstack([eg.cues(lab, ell), np.zeros((len(ell), 6))])
    r["iou"] = trials.ellipse_iou(r, true)
    return r


def pick(r, w):
    prob = eg.egg_probability(r["cues"], w)
    keep = eg.choose(r["lab"], r["ell"], prob, **trials.EARLY)
    return keep, eg.grow_options(r["lab"], r["ell"], r["cues"], prob, keep, light=False)


def fit_grow(recs, picks):
    """Logistic regression: does swapping to the larger ellipse raise the IoU by more than 0.05?"""
    x = np.array([v for _, options in picks for _, _, v in options])
    gain = np.array([r["iou"][j] - r["iou"][k] for r, (_, options) in zip(recs, picks) for k, j, _ in options])
    sc = StandardScaler().fit(x)
    m = LogisticRegression(C=0.1, max_iter=1000).fit(sc.transform(x), gain > 0.05)
    return dict(cues=eg.GROW_CUES, mean=sc.mean_.tolist(), std=sc.scale_.tolist(), coef=m.coef_[0].tolist(), bias=float(m.intercept_[0]))


def one_scene(scene):
    """Train on every other scene, score this one."""
    rest, here = ([r for r in RECS if (SCENES[r["photo"]] == scene) == side] for side in (False, True))
    real = [r for r in rest if not r["copy"]]
    w, w_shadow = trials.fit_weights(real, SIX), trials.fit_weights(rest, SIX)
    picks = [pick(r, w) for r in rest]
    g_real = fit_grow(real, [p for r, p in zip(rest, picks) if not r["copy"]])
    g = fit_grow(rest, picks)
    out = []
    for r in here:
        true = trials.read(r["photo"])[1]
        keep, options = pick(r, w)
        shapes = {"T11": keep, "T15": pick(r, w_shadow)[0], "T16": eg.grow(options, keep, g_real)}
        shapes.update({f"T17 limit {v}": eg.grow(options, keep, g, v) for v in (0.5, 0.6, 0.7, 0.8, 0.9)})
        done = {}
        for name, ks in shapes.items():
            if tuple(ks) not in done:
                ms = [eg.ellipse_mask(r["ell"][k], r["lab"].shape) for k in ks]
                ms = [eg.grabcut(r["small"], m, [o for o in ms if o is not m]) for m in ms]
                done[tuple(ks)] = metrics.score(eg.to_label(ms, true.shape), true)
            out.append(dict(trial=name, photo=r["photo"], copy=r["copy"], **done[tuple(ks)]))
    return out


def load(path):
    global RECS
    RECS = pickle.loads(path.read_bytes())


def main():
    path = trials.CACHE / "shadow.pkl"
    if not path.exists() or "--fresh" in sys.argv:
        with ProcessPoolExecutor(6) as ex:
            path.write_bytes(pickle.dumps(list(ex.map(candidates, [(p, k) for k in range(COPIES + 1) for p in SCENES], chunksize=4))))
    load(path)
    with ProcessPoolExecutor(6, initializer=load, initargs=(path,)) as ex:
        scores = sum(ex.map(one_scene, sorted(set(SCENES.values()))), [])
    rows = []
    for name in dict.fromkeys(s["trial"] for s in scores):
        real = [s for s in scores if s["trial"] == name and not s["copy"]]
        shadow = [s for s in scores if s["trial"] == name and s["copy"]]
        iou, dark = (np.array([s["iou"] for s in v]) for v in (real, shadow))
        rows.append(dict(trial=name, mean_iou=iou.mean(), median_iou=np.median(iou), photos_iou_80=int((iou >= 0.8).sum()),
                         mean_dice=np.mean([s["dice"] for s in real]), boundary_f1=np.mean([s["boundary_f1"] for s in real]),
                         count_right=sum(s["eggs_found"] == s["eggs_true"] for s in real),
                         shadow_mean_iou=dark.mean(), shadow_iou_80=(dark >= 0.8).mean()))
        rows[-1] = {k: round(float(v), 4) if isinstance(v, (float, np.floating)) else v for k, v in rows[-1].items()}
        print(rows[-1])
    base = {(s["photo"], s["copy"]): s["iou"] for s in scores if s["trial"] == "T11"}
    for s in scores:
        if s["trial"] == "T17 limit 0.7" and not s["copy"] and abs(s["iou"] - base[s["photo"], 0]) > 0.05:
            print(f"  photo {s['photo']}: {base[s['photo'], 0]:.2f} -> {s['iou']:.2f}")
    with open(trials.ROOT / "results/trials_grow.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    w = json.loads(trials.EARLY_WEIGHTS.read_text())
    w = {k: v + [0 if k != "std" else 1] * 6 if isinstance(v, list) else v for k, v in w.items()}
    trials.EARLY_WEIGHTS.with_name("grow_weights.json").write_text(json.dumps(fit_grow(RECS, [pick(r, w) for r in RECS]), indent=1))


if __name__ == "__main__":
    main()
