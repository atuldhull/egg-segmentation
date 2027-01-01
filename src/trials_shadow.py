"""Trials 13 and 14: first attempts at a "grow" step for eggs cut short by a shadow (dev photos only).
Both were discarded; src/trials_grow.py holds the version that is used.

If a chosen ellipse lies inside a larger candidate, the larger one may be the whole egg.
T13 accepts it with fixed rules on the added part (same hue, smooth, not brighter).
T14 lets a logistic regression decide from nine measurements, scored leave-one-scene-out.
Run src/trials.py first: this uses its cached candidates.
"""
import csv
import pickle

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import eggseg as eg
import metrics
import split
import trials

K5 = np.ones((5, 5), np.uint8)


def pair(r, prob, k, j, texture, edge):
    """Measurements for replacing ellipse k by the larger ellipse j."""
    lab, big = r["lab"], cv2.dilate(r["masks"][k].astype(np.uint8), K5) > 0
    e = r["ell"][j]
    core = eg.ellipse_mask(np.r_[e[:2], e[2:4] * 0.88, e[4]], lab.shape)
    added = core & ~big

    def at(mask, ell):
        x, y = (np.round(v[0]).astype(int) for v in eg.ellipse_points(ell[None]))
        return mask[np.clip(y, 0, lab.shape[0] - 1), np.clip(x, 0, lab.shape[1] - 1)]
    new, erased = ~at(big, e), at(core, r["ell"][k])
    if added.sum() < 15 or new.sum() < 8 or erased.sum() < 5:
        return None
    d = np.median(lab[added], 0) - np.median(lab[r["masks"][k]], 0)
    rim = np.sort(edge[j][new])
    logit = np.log(prob + 1e-4) - np.log(1 - prob + 1e-4)
    return [rim.mean(), rim[:max(1, len(rim) // 4)].mean(), edge[k][erased].mean(), np.hypot(d[1], d[2]),
            np.log1p(np.median(texture[added])), d[0] / 20, np.log(r["masks"][j].sum() / r["masks"][k].sum()), logit[j], logit[k]]


def prepare(r, w, true):
    lab, m = r["lab"], r["masks"]
    r["prob"] = prob = eg.egg_probability(r["cues"], w)
    r["chosen"] = eg.choose(lab, r["ell"], prob, **trials.EARLY)
    texture = np.hypot(cv2.Sobel(lab[..., 0], cv2.CV_32F, 1, 0), cv2.Sobel(lab[..., 0], cv2.CV_32F, 0, 1)) / 8
    edge = eg.soft_edge(eg.edge_along(lab, r["ell"]))
    edge[eg.outside(lab, *eg.ellipse_points(r["ell"]))] = 0.15
    t = cv2.resize(true, lab.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    r["x"], r["gain"], r["key"] = [], [], []
    for k in set(r["chosen"]) | set(np.nonzero(prob > 0.3)[0]):
        egg = max((t == g for g in range(1, t.max() + 1)), key=lambda g: (g & m[k]).sum())
        for j in range(len(m)):
            if j != k and 1.12 < m[j].sum() / m[k].sum() < 6 and (m[j] & m[k]).sum() > 0.88 * m[k].sum():
                x = pair(r, prob, k, j, texture, edge)
                if x:
                    r["x"].append(x)
                    r["gain"].append((m[j] & egg).sum() / (m[j] | egg).sum() - (m[k] & egg).sum() / (m[k] | egg).sum())
                    r["key"].append((k, j))
    r["x"], r["gain"] = np.array(r["x"]).reshape(-1, 9), np.array(r["gain"])


def grown(r, value, limit):
    """Swap each chosen ellipse for its best larger candidate with value > limit, then GrabCut."""
    out = []
    for i, k in enumerate(r["chosen"]):
        others = [r["masks"][o] for n, o in enumerate(r["chosen"]) if n != i]
        ok = [(v, j) for v, (a, j) in zip(value, r["key"]) if a == k and v > limit and
              not any((r["masks"][j] & o).sum() > 0.25 * min(o.sum(), r["masks"][j].sum()) for o in others)]
        out.append(r["masks"][max(ok)[1] if ok else k])
    return [eg.grabcut(r["small"], m, [o for o in out if o is not m]) for m in out]


def main():
    scenes = {p: s for p, (s, side) in split.load().items() if side == "dev"}
    truth = {p: trials.read(p)[1] for p in scenes}
    recs = {p: dict(lab=lab, small=small, ell=ell, cues=c, masks=[eg.ellipse_mask(e, lab.shape) for e in ell])
            for p, _, lab, small, ell, c in pickle.loads((trials.CACHE / "dev.pkl").read_bytes())}
    for p, r in recs.items():
        r["iou"] = trials.ellipse_iou(r, truth[p])
    use = np.isin(np.array(eg.CUES + trials.EXTRA), eg.CUES)
    for s in set(scenes.values()):
        w = trials.fit_weights([r for p, r in recs.items() if scenes[p] != s], use)
        for p, r in recs.items():
            if scenes[p] == s:
                prepare(r, w, truth[p])
    fixed, learned = {}, {}
    for s in set(scenes.values()):
        rest = [r for p, r in recs.items() if scenes[p] != s and len(r["gain"])]
        x, g = np.concatenate([r["x"] for r in rest]), np.concatenate([r["gain"] for r in rest])
        clear = np.abs(g) > 0.05
        model = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=1000)).fit(x[clear], g[clear] > 0)
        for p, r in recs.items():
            if scenes[p] == s:
                x = r["x"]
                rule = [r["prob"][j] if v[3] < 5 and v[4] < np.log1p(2) and v[5] < 0.15 and r["prob"][j] > 0.5 * r["prob"][k] else -1
                        for v, (k, j) in zip(x, r["key"])]
                fixed[p] = rule
                learned[p] = model.predict_proba(x)[:, 1] if len(x) else []
    rows = []
    for name, value, limit in [("T11", learned, 2), ("T13", fixed, 0)] + [(f"T14 limit {v}", learned, v) for v in (0.5, 0.6, 0.7, 0.8, 0.9)]:
        s = [metrics.score(eg.to_label(grown(r, value[p], limit), truth[p].shape), truth[p]) for p, r in recs.items()]
        iou = np.array([v["iou"] for v in s])
        rows.append(dict(trial=name, mean_iou=round(iou.mean(), 4), median_iou=round(np.median(iou), 4), photos_iou_80=int((iou >= 0.8).sum()),
                         boundary_f1=round(np.mean([v["boundary_f1"] for v in s]), 4), count_right=sum(v["eggs_found"] == v["eggs_true"] for v in s)))
        print(rows[-1])
    with open(trials.ROOT / "results/trials_shadow.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
