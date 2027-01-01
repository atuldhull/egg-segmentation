"""Task 2: every trial on the development photos (eval photos are never opened here).

Writes results/trials.csv, results/trials_per_photo.csv, results/trial_masks/ (contact sheets)
and data/choose_weights.json. Trials that learn weights are scored leave-one-scene-out.
"""
import csv
import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

import eggseg as eg
import metrics
import split

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "results/cache"
cv2.setNumThreads(1)


EARLY = dict(size_range=0.55, light_range=25, colour_range=9)  # when to accept a second egg, used up to T17
EARLY_WEIGHTS = ROOT / "data/early/choose_weights.json"       # weights of T7 to T17


def read(photo):
    return (cv2.imread(str(ROOT / f"data/images/{photo:03d}.jpg")),
            cv2.imread(str(ROOT / f"data/sam_masks/{photo:03d}.png"), 0))


# ---------------------------------------------------------------- simple methods (trials 1-5)
def roundish(mask):
    """How well a blob matches its own best ellipse (0-1)."""
    c = max(cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
    if len(c) < 20:
        return 0
    e = np.zeros(mask.shape, np.uint8)
    cv2.ellipse(e, cv2.fitEllipse(c), 1, -1)
    return (mask & (e > 0)).sum() / (mask | (e > 0)).sum()


def blobs(binary):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(binary)
    ms = [lab == k for k in range(1, n) if stats[k, 4] > 0.008 * binary.size]
    good = [m for m in ms if roundish(m) > 0.85]
    return good or sorted(ms, key=roundish)[-1:]


def whiteness(lab):
    white = np.clip(lab[..., 0] - 1.5 * np.hypot(lab[..., 1], lab[..., 2]), 0, 100) * 2.55
    m = cv2.threshold(white.astype(np.uint8), 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    return cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)


def watershed(binary, small):
    """Split touching blobs: peaks of the distance map become seeds."""
    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    seeds = np.zeros(binary.shape, np.uint8)
    for m in blobs(binary):
        seeds[m & (dist > 0.65 * dist[m].max())] = 1
    n, mark = cv2.connectedComponents(seeds)
    mark[binary == 0] = n + 1
    mark = cv2.watershed(small, mark.astype(np.int32).copy())
    return [mark == k for k in range(1, n) if (mark == k).sum() > 0.008 * binary.size]


def poly(pts, shape):
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
    return m > 0


def simple_trials(photo):
    bgr, _ = read(photo)
    lab = eg.to_lab(bgr)
    small = eg.shrink(bgr, lab)
    out = {}
    white = whiteness(lab)
    out["T1"] = blobs(white)
    out["T2"] = watershed(white, small)
    out["T3"] = [eg.grabcut(small, m, [o for o in out["T2"] if o is not m]) for m in out["T2"]]
    found = eg.search_outlines(lab)
    picked = []
    for s, _, pts in found:  # T4: trust the outline's own edge score
        m = poly(pts, lab.shape)
        if picked and s < 0.9 * picked[0][0]:
            break
        if roundish(m) > 0.85 and all((m & o).sum() < 0.15 * min(m.sum(), o.sum()) for _, o in picked):
            picked.append((s, m))
    out["T4"] = [m for _, m in picked[:4]]
    ell, score = eg.fit_ellipses(lab, found)
    keep = []
    for k in range(len(ell)):  # T5: ellipses ranked by the hand-made score
        m = eg.ellipse_mask(ell[k], lab.shape)
        if keep and score[k] < 0.72 * score[keep[0][0]]:
            break
        if all((m & o).sum() < 0.2 * min(m.sum(), o.sum()) for _, o in keep):
            keep.append((k, m))
    out["T5"] = [m for _, m in keep]
    return photo, out, lab, small, ell, all_cues(lab, ell)


# ---------------------------------------------------------------- learned choosing (trials 6-12)
EXTRA = ["edge_mean", "off_photo", "shading_error_p90", "colour", "brightness_rank", "roundness"]  # tried, not needed


def all_cues(lab, ell):
    parts, _, off = eg.edge_parts(lab, ell)
    light = lab[..., 0]
    rank = np.searchsorted(np.sort(light.ravel()), light.ravel()).reshape(light.shape) / light.size
    extra = []
    for k, e in enumerate(ell):
        inside = eg.ellipse_mask(np.r_[e[:2], e[2:4] * 0.85, e[4]], lab.shape)
        v = lab[inside]
        extra.append([parts[k].mean(), off[k], np.log1p(np.percentile(eg.shading_error(lab, e), 90)),
                      np.log1p(np.median(np.hypot(v[:, 1], v[:, 2]))), rank[inside].mean(), min(e[2:4]) / max(e[2:4])])
    return np.hstack([eg.cues(lab, ell), extra])


def snap(lab, e):
    """Best closed path within 14 % of the ellipse (same dynamic programming as the search)."""
    scale = np.arange(0.86, 1.141, 0.02)
    rings = np.repeat(e[None], len(scale), 0)
    rings[:, 2:4] *= scale[:, None]
    jump = eg.sample(lab, *eg.ellipse_points(rings, -1.8)) - eg.sample(lab, *eg.ellipse_points(rings, 1.8))
    gain = np.concatenate([(eg.soft_edge(jump) - 1.2 * np.abs(scale - 1)[:, None]).T] * 3)
    total, back = gain[0].copy(), []
    for t in range(1, len(gain)):
        padded = np.pad(total, 1, constant_values=-1e9)
        moves = np.stack([padded[k:k + len(scale)] - 0.05 * (k != 1) for k in range(3)])
        back.append(moves.argmax(0) - 1)
        total = moves.max(0) + gain[t]
    path = [total.argmax()]
    for b in back[::-1]:
        path.append(path[-1] + b[path[-1]])
    path = np.array(path[::-1])[eg.N_EDGE:2 * eg.N_EDGE]
    x, y = eg.ellipse_points(rings)
    col = np.arange(eg.N_EDGE)
    return np.stack([x[path, col], y[path, col]], 1)


def ellipse_iou(rec, true):
    t = cv2.resize(true, rec["lab"].shape[1::-1], interpolation=cv2.INTER_NEAREST)
    eggs = [t == k for k in range(1, t.max() + 1)]
    return np.array([max((m & g).sum() / (m | g).sum() for g in eggs)
                     for m in (eg.ellipse_mask(e, t.shape) for e in rec["ell"])])


def fit_weights(recs, use, kind="logistic"):
    """Weights that separate eggs (IoU > 0.8) from non-eggs (IoU < 0.6)."""
    x = np.concatenate([r["cues"] for r in recs])
    iou = np.concatenate([r["iou"] for r in recs])
    clear = (iou > 0.8) | (iou < 0.6) if kind == "logistic" else np.ones(len(iou), bool)
    sc = StandardScaler().fit(x[clear])
    z = sc.transform(x[clear])[:, use]
    coef = np.zeros(x.shape[1])
    if kind == "logistic":
        m = LogisticRegression(C=0.3, class_weight="balanced", max_iter=1000).fit(z, iou[clear] > 0.8)
        coef[use], bias = m.coef_[0], m.intercept_[0]
    else:  # predict the IoU itself; scaled so that IoU 0.7 maps to probability 0.6
        m = Ridge(alpha=10).fit(z, iou[clear])
        coef[use], bias = 8 * m.coef_, 8 * (m.intercept_ - 0.7) + 0.4
    return dict(mean=sc.mean_.tolist(), std=sc.scale_.tolist(), coef=coef.tolist(), bias=float(bias))


def smooth(m):
    """Remove spikes thinner than about a quarter of the egg."""
    d = int(0.25 * np.sqrt(m.sum() / np.pi)) * 2 + 1
    s = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))) > 0
    return s if s.any() else m


def learned(recs, scenes, use, kind="logistic", end="ellipse"):
    out = {}
    for s in sorted(set(scenes.values())):
        w = fit_weights([r for p, r in recs.items() if scenes[p] != s], use, kind)
        for p, r in recs.items():
            if scenes[p] != s:
                continue
            ks = eg.choose(r["lab"], r["ell"], eg.egg_probability(r["cues"], w), **EARLY)
            ms = [eg.ellipse_mask(r["ell"][k], r["lab"].shape) for k in ks]
            if end == "snap":
                ms = [poly(snap(r["lab"], r["ell"][k]), r["lab"].shape) for k in ks]
            elif end != "ellipse":
                ms = [eg.grabcut(r["small"], m, [o for o in ms if o is not m]) for m in ms]
                if end == "smooth":
                    ms = [smooth(m) for m in ms]
            out[p] = ms
    return out


def main():
    scenes = {p: s for p, (s, side) in split.load().items() if side == "dev"}
    pk = CACHE / "dev.pkl"
    if pk.exists() and "--fresh" not in sys.argv:
        raw = pickle.loads(pk.read_bytes())
    else:
        t = time.time()
        with ProcessPoolExecutor(5) as ex:
            raw = list(ex.map(simple_trials, scenes))
        CACHE.mkdir(parents=True, exist_ok=True)
        pk.write_bytes(pickle.dumps(raw))
        print(f"candidates for {len(raw)} photos: {time.time() - t:.0f} s")
    truth = {p: read(p)[1] for p in scenes}
    recs = {p: dict(lab=lab, small=small, ell=ell, cues=c) for p, _, lab, small, ell, c in raw}
    for p, r in recs.items():
        r["iou"] = ellipse_iou(r, truth[p])
    trials = {t: {p: out[t] for p, out, *_ in raw} for t in ("T1", "T2", "T3", "T4", "T5")}
    names = np.array(eg.CUES + EXTRA)
    everything, few = np.ones(len(names), bool), np.isin(names, eg.CUES)
    trials["T6"] = learned(recs, scenes, everything)
    trials["T7"] = learned(recs, scenes, few)
    trials["T8"] = learned(recs, scenes, few & (names != "shading_error"))
    trials["T9"] = learned(recs, scenes, few, "ridge")
    trials["T10"] = learned(recs, scenes, few, end="snap")
    trials["T11"] = learned(recs, scenes, few, end="grabcut")
    trials["T12"] = learned(recs, scenes, few, end="smooth")

    rows, per_photo = [], []
    (ROOT / "results/trial_masks").mkdir(exist_ok=True)
    for t, res in trials.items():
        s = {p: metrics.score(eg.to_label(res[p], truth[p].shape), truth[p]) for p in scenes}
        iou = np.array([v["iou"] for v in s.values()])
        rows.append(dict(trial=t, mean_iou=iou.mean(), median_iou=np.median(iou), photos_iou_80=int((iou >= 0.8).sum()),
                         mean_dice=np.mean([v["dice"] for v in s.values()]),
                         boundary_f1=np.mean([v["boundary_f1"] for v in s.values()]),
                         count_right=sum(v["eggs_found"] == v["eggs_true"] for v in s.values()), photos=len(iou)))
        per_photo += [dict(trial=t, photo=p, scene=scenes[p], **v) for p, v in s.items()]
        tiles = []
        for p in scenes:
            view = recs[p]["small"].copy()
            for m in res[p]:
                cv2.drawContours(view, cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, (0, 220, 0), 2)
            cv2.putText(view, f"{p} {s[p]['iou']:.2f}", (4, 24), 0, 0.8, (0, 255, 255), 2)
            tiles.append(cv2.resize(view, (180, 180)))
        while len(tiles) % 11:
            tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(str(ROOT / f"results/trial_masks/{t}.jpg"), np.vstack([np.hstack(tiles[i:i + 11]) for i in range(0, len(tiles), 11)]))
        print({k: round(float(v), 3) if k != "trial" else v for k, v in rows[-1].items()})
    for name, data in (("trials", rows), ("trials_per_photo", per_photo)):
        with open(ROOT / f"results/{name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, data[0].keys())
            w.writeheader()
            w.writerows([{k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in data])
    w = fit_weights(list(recs.values()), few)
    n = len(eg.CUES)
    EARLY_WEIGHTS.write_text(json.dumps(dict(cues=eg.CUES, mean=w["mean"][:n], std=w["std"][:n], coef=w["coef"][:n], bias=w["bias"]), indent=1))


if __name__ == "__main__":
    main()
