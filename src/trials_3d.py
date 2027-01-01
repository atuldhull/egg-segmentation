"""Trials 18 to 20: a 3D egg under one light as a measurement, and training photos from other places.

T18  T17 + light cues (3D egg) in the choosing and the growing step
T19  T18 + 81 training photos from Open Images (data/extra, marked "train")
T20  T19 + a second egg may differ more from the first in size and colour
Scores: dev photos and one shadowed copy of each, leave-one-scene-out; extra photos, five-fold.
The photos marked "blind" are never read here.
Writes results/trials_3d.csv, data/choose_weights.json and data/grow_weights.json.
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
import trials_grow

EXTRA = trials.ROOT / "data/extra"
CACHE = trials.CACHE / "trials_3d.pkl"
COPIES = 3  # shadowed copies per photo
NINE = np.ones(9, bool)
cv2.setNumThreads(1)


def extra_photos(use):
    return [r["id"] for r in csv.DictReader(open(EXTRA / "photos.csv", encoding="utf8")) if r["use"] == use]


def read(photo):
    if isinstance(photo, int):
        return trials.read(photo)
    return cv2.imread(str(EXTRA / f"images/{photo}.jpg")), cv2.imread(str(EXTRA / f"sam_masks/{photo}.png"), 0)


def candidates(job):
    number, photo, copy, group = job
    bgr, true = read(photo)
    if copy:
        bgr = trials_grow.add_shadow(bgr, true, np.random.default_rng(1000 * number + copy))
    lab = eg.to_lab(bgr)
    ell, _ = eg.fit_ellipses(lab, eg.search_outlines(lab))
    r = dict(photo=photo, copy=copy, group=group, lab=lab, small=eg.shrink(bgr, lab), ell=ell, cues=eg.describe(lab, ell))
    r["iou"] = trials.ellipse_iou(r, true)
    return r


def pick(r, w, light, rule):
    prob = eg.egg_probability(r["cues"], w)
    keep = eg.choose(r["lab"], r["ell"], prob, **rule)
    return keep, eg.grow_options(r["lab"], r["ell"], r["cues"], prob, keep, light)


def train(recs, light):
    """Weights of both steps. Shadowed copies are used for the growing step only."""
    w = trials.fit_weights([r for r in recs if not r["copy"]], NINE if light else np.arange(9) < 6)
    picks = [pick(r, w, light, trials.EARLY) for r in recs]
    x = np.array([v for _, options in picks for _, _, v in options])
    gain = np.array([r["iou"][j] - r["iou"][k] for r, (_, options) in zip(recs, picks) for k, j, _ in options])
    sc = StandardScaler().fit(x)
    m = LogisticRegression(C=0.1, max_iter=1000).fit(sc.transform(x), gain > 0.05)
    return w, dict(mean=sc.mean_.tolist(), std=sc.scale_.tolist(), coef=m.coef_[0].tolist(), bias=float(m.intercept_[0]))


def one_group(group):
    """Train on all other groups, score this one."""
    rest = [r for r in RECS if r["group"] != group]
    own = [r for r in rest if isinstance(r["photo"], int)]
    models = {"T17": (*train(own, False), False, trials.EARLY), "T18": (*train(own, True), True, trials.EARLY)}
    w, g = train(rest, True)
    models.update(T19=(w, g, True, trials.EARLY), T20=(w, g, True, {}))
    out = []
    for r in (r for r in RECS if r["group"] == group and r["copy"] < 2):
        true, done = read(r["photo"])[1], {}
        for name, (w, g, light, rule) in models.items():
            keep, options = pick(r, w, light, rule)
            ks = tuple(eg.grow(options, keep, g))
            if ks not in done:
                ms = [eg.ellipse_mask(r["ell"][k], r["lab"].shape) for k in ks]
                cv2.setRNGSeed(0)
                done[ks] = metrics.score(eg.to_label([eg.grabcut(r["small"], m, [o for o in ms if o is not m]) for m in ms], true.shape), true)
            out.append(dict(trial=name, photo=r["photo"], copy=r["copy"], **done[ks]))
    return out


def load():
    global RECS
    RECS = pickle.loads(CACHE.read_bytes())


def main():
    dev = {p: s for p, (s, side) in split.load().items() if side == "dev"}
    if not CACHE.exists() or "--fresh" in sys.argv:
        photos = [(p, p, s) for p, s in dev.items()] + [(7 * i, p, f"extra {i % 5}") for i, p in enumerate(extra_photos("train"))]
        with ProcessPoolExecutor(8) as ex:
            CACHE.write_bytes(pickle.dumps(list(ex.map(candidates, [(n, p, c, g) for n, p, g in photos for c in range(COPIES + 1)], chunksize=4))))
    load()
    with ProcessPoolExecutor(8, initializer=load) as ex:
        scores = sum(ex.map(one_group, sorted({r["group"] for r in RECS})), [])
    rows = []
    for name in ("T17", "T18", "T19", "T20"):
        of = lambda extra, copy, name=name: [s for s in scores if s["trial"] == name and isinstance(s["photo"], str) == extra and s["copy"] == copy]
        mean = lambda ss, k="iou": round(float(np.mean([s[k] for s in ss])), 4)
        real, extra = of(False, 0), of(True, 0)
        rows.append(dict(trial=name, mean_iou=mean(real), median_iou=round(float(np.median([s["iou"] for s in real])), 4),
                         photos_iou_80=sum(s["iou"] >= 0.8 for s in real), mean_dice=mean(real, "dice"), boundary_f1=mean(real, "boundary_f1"),
                         count_right=sum(s["eggs_found"] == s["eggs_true"] for s in real), shadow_mean_iou=mean(of(False, 1)),
                         extra_mean_iou=mean(extra), extra_shadow_mean_iou=mean(of(True, 1)),
                         extra_one_egg=mean([s for s in extra if s["eggs_true"] == 1]), extra_several_eggs=mean([s for s in extra if s["eggs_true"] > 1])))
        print(rows[-1])
    before = {s["photo"]: s["iou"] for s in scores if s["trial"] == "T17" and not s["copy"] and isinstance(s["photo"], int)}
    for s in scores:
        if s["trial"] == "T20" and s["photo"] in before and not s["copy"] and abs(s["iou"] - before[s["photo"]]) > 0.05:
            print(f"  photo {s['photo']}: {before[s['photo']]:.2f} -> {s['iou']:.2f}")
    with open(trials.ROOT / "results/trials_3d.csv", "w", newline="") as f:
        out = csv.DictWriter(f, rows[0].keys())
        out.writeheader()
        out.writerows(rows)
    w, g = train(RECS, True)
    eg.WEIGHTS.write_text(json.dumps(dict(cues=eg.CUES + eg.LIGHT_CUES, **w), indent=1))
    names = eg.GROW_CUES + eg.LIGHT_CUES + [f"{c}_change" for c in eg.LIGHT_CUES]
    eg.GROW_WEIGHTS.write_text(json.dumps(dict(cues=names, **g), indent=1))


if __name__ == "__main__":
    main()
