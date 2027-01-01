"""Trial 21: is the result an egg at all?

Steps 1 to 5 always return their best guess, so a photo of a laptop gets an "egg" too. Here a logistic
regression learns to refuse such results. It learns from the results on the training photos of trials_3d.py
(needs its cache), and on photos without eggs: everyday photos (COCO, checked by LVIS) and look-alikes such
as balls, fruit and bowls (Open Images). They are listed in data/no_egg_photos.csv and downloaded when needed.

    python src/trials_check.py         ten-fold comparison -> results/trials_check.csv, data/check_weights.json
    python src/trials_check.py test    photos never used in training -> results/check_test.csv
"""
import csv
import json
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

import eggseg as eg
import split
import trials_3d

ROOT = eg.WEIGHTS.parents[1]
FOLDER = ROOT / "results/cache/no_egg"
EVERYDAY = "everyday photo"
cv2.setNumThreads(1)


def fetch(photo):
    path = FOLDER / f"{photo['id']}.jpg"
    for wait in (1, 2, 4, None):
        if path.exists():
            break
        try:
            path.write_bytes(urllib.request.urlopen(photo["url"], timeout=30).read())
        except OSError:
            if wait is None:
                raise
            time.sleep(wait)


def without_eggs(use):
    photos = [r for r in csv.DictReader(open(ROOT / "data/no_egg_photos.csv", encoding="utf8")) if r["use"] == use]
    FOLDER.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(fetch, photos))
    return photos


def result_on(photo):
    """Steps 1 to 5 on a photo without an egg: everything found is wrong."""
    cv2.setRNGSeed(0)
    r = eg.segment_steps(cv2.imread(str(FOLDER / f"{photo['id']}.jpg")))
    return [dict(photo=photo["id"], group=photo["id"], kind=photo["kind"], copy=0, iou=0.0, prob=p, row=c) for p, c in zip(r["prob"], r["check"])]


def results_of_group(group):
    """Steps 1 to 5 on one group of egg photos, with weights learned from the other groups."""
    w, g = trials_3d.train([r for r in trials_3d.RECS if r["group"] != group], True)
    out = []
    for r in (r for r in trials_3d.RECS if r["group"] == group):
        true = cv2.resize(trials_3d.read(r["photo"])[1], r["lab"].shape[1::-1], interpolation=cv2.INTER_NEAREST)
        prob = eg.egg_probability(r["cues"], w)
        keep, options = trials_3d.pick(r, w, True, {})
        keep = eg.grow(options, keep, g)
        ms = [eg.ellipse_mask(r["ell"][k], r["lab"].shape) for k in keep]
        cv2.setRNGSeed(0)
        for k, m in zip(keep, ms):
            m = eg.grabcut(r["small"], m, [o for o in ms if o is not m])
            iou = max((m & (true == t)).sum() / (m | (true == t)).sum() for t in range(1, true.max() + 1))
            out.append(dict(photo=str(r["photo"]), group=group, kind="dev egg" if isinstance(r["photo"], int) else "other egg", copy=r["copy"],
                            iou=iou, prob=prob[k], row=eg.check_row(r["lab"], r["small"], r["ell"][k], r["cues"][k], prob[k], m)))
    return out


def fit(x, y, weight, pairs):
    first = StandardScaler().fit(x)
    z = first.transform(x)
    z = eg.with_pairs(z) if pairs else z
    second = StandardScaler().fit(z)
    m = LogisticRegression(C=0.03 if pairs else 0.3, max_iter=3000).fit(second.transform(z), y, weight)
    return dict(row_mean=first.mean_.tolist(), row_std=first.scale_.tolist(), mean=second.mean_.tolist(), std=second.scale_.tolist(),
                coef=m.coef_[0].tolist(), bias=float(m.intercept_[0]))


def predict(x, w, pairs):
    z = (x - np.array(w["row_mean"])) / np.array(w["row_std"])
    return eg.egg_probability(eg.with_pairs(z) if pairs else z, w)


def main():
    groups = sorted({s for s, side in split.load().values() if side == "dev"}) + [f"extra {i}" for i in range(5)]
    with ProcessPoolExecutor(6, initializer=trials_3d.load) as ex:
        found = sum(ex.map(results_of_group, groups), [])
    with ProcessPoolExecutor(8) as ex:
        found += sum(ex.map(result_on, without_eggs("train"), chunksize=8), [])
    found = [f for f in found if f["row"] is not None]
    x = np.array([f["row"] for f in found], float)
    kind, copy, photo, iou = (np.array([f[k] for f in found]) for k in ("kind", "copy", "photo", "iou"))
    real, egg_photo = iou >= 0.5, np.char.endswith(kind, "egg")
    clear = (iou >= 0.6) | (iou < 0.3)  # half-right results teach nothing
    weight = np.where(copy > 0, 1 / 3, 1.0)
    weight /= np.where(real, weight[real].sum(), weight[~real].sum()) / len(x)
    p = {"T20 (no check)": np.array([f["prob"] for f in found])}
    for name, pairs in (("22 measurements", False), ("T21: 22 measurements and pairs", True)):
        p[name] = np.zeros(len(x))
        for a, b in GroupKFold(10, shuffle=True, random_state=0).split(x, real, [f["group"] for f in found]):
            a = a[clear[a]]
            p[name][b] = predict(x[b], fit(x[a], real[a], weight[a], pairs), pairs)
    rows = []
    for name, q in p.items():
        for limit in ((0.5,) if "no check" in name else (0.2, 0.3, 0.4, 0.5)):
            fooled = lambda these: np.mean([q[these & (photo == i)].max() >= limit for i in set(photo[these])])
            rows.append(dict(trial=name, limit=limit, fooled_everyday=fooled(kind == EVERYDAY), fooled_lookalikes=fooled(~egg_photo & (kind != EVERYDAY)),
                             dev_eggs_kept=np.mean(q[(kind == "dev egg") & (copy == 0) & real] >= limit),
                             other_eggs_kept=np.mean(q[(kind == "other egg") & (copy == 0) & real] >= limit),
                             wrong_shapes_removed=np.mean(q[egg_photo & (iou < 0.3)] < limit)))
            rows[-1].update({k: round(float(v), 3) for k, v in rows[-1].items() if k != "trial"})
            print(rows[-1])
    with open(ROOT / "results/trials_check.csv", "w", newline="") as f:
        out = csv.DictWriter(f, rows[0].keys())
        out.writeheader()
        out.writerows(rows)
    eg.CHECK_WEIGHTS.write_text(json.dumps(dict(cues=eg.CHECK_CUES, **fit(x[clear], real[clear], weight[clear], True)), indent=1))


def check_egg_photo(photo):
    """How many of the correctly found eggs pass the check?"""
    bgr, true = trials_3d.read(photo)
    cv2.setRNGSeed(0)
    r = eg.segment_steps(bgr)
    out = []
    for k, p in enumerate(eg.is_egg(r["check"], json.loads(eg.CHECK_WEIGHTS.read_text())), 1):
        m = r["label"] == k
        iou = max((m & (true == t)).sum() / (m | (true == t)).sum() for t in range(1, true.max() + 1))
        out.append(dict(photo=str(photo), kind="evaluation egg" if isinstance(photo, int) else "other egg", iou=round(iou, 4), first_probability=round(r["prob"][k - 1], 4), is_egg=round(p, 4)))
    return out


def test():
    w = json.loads(eg.CHECK_WEIGHTS.read_text())
    photos = without_eggs("test")
    with ProcessPoolExecutor(8) as ex:
        found = list(ex.map(result_on, photos, chunksize=4))
        eggs = sum(ex.map(check_egg_photo, [p for p, (_, side) in split.load().items() if side == "eval"] + trials_3d.extra_photos("blind")), [])
    rows = [dict(photo=p["id"], kind=p["kind"], iou=0, first_probability=round(max([f["prob"] for f in fs], default=0), 4),
                 is_egg=round(max(eg.is_egg([f["row"] for f in fs], w), default=0), 4)) for p, fs in zip(photos, found)]
    with open(ROOT / "results/check_test.csv", "w", newline="") as f:
        out = csv.DictWriter(f, rows[0].keys())
        out.writeheader()
        out.writerows(rows + eggs)
    for name, these in ((EVERYDAY, [r for r in rows if r["kind"] == EVERYDAY]), ("look-alikes", [r for r in rows if r["kind"] != EVERYDAY])):
        before, after = (np.mean([r[k] >= t for r in these]) for k, t in (("first_probability", 0.5), ("is_egg", eg.IS_EGG)))
        print(f"{name}: {len(these)} photos, an egg reported in {before:.1%} at 50 % sure (T20), {after:.1%} with the check")
    for kind in ("evaluation egg", "other egg"):
        for name, these in (("found", [r for r in eggs if r["kind"] == kind and r["iou"] >= 0.5]), ("wrong shape", [r for r in eggs if r["kind"] == kind and r["iou"] < 0.3])):
            print(f"{kind}, {name}: {sum(r['is_egg'] >= eg.IS_EGG for r in these)} of {len(these)} pass", [r["photo"] for r in these if r["is_egg"] < eg.IS_EGG])


if __name__ == "__main__":
    test() if "test" in sys.argv else main()
