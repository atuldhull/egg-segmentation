"""Draws the report figures from the saved results (no scores are computed here)."""
import csv
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import egg3d
import eggseg as eg

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/figures"
BLUE, ORANGE, INK, SOFT, GRID, GREY = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": INK,
                     "axes.edgecolor": GREY, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})
TRIALS = {
    "T1": "Whiteness + Otsu threshold", "T2": "T1 + watershed split", "T3": "T2 + GrabCut",
    "T4": "Outline search, own score", "T5": "Ellipse fit, hand-made score", "T6": "Learned choice, 12 cues",
    "T7": "Learned choice, 6 cues", "T8": "T7 without shading cue", "T9": "T7 predicting IoU (ridge)",
    "T10": "T7 + snap to edge", "T11": "T7 + GrabCut", "T12": "T11 + smoothing",
    "T13": "T11 + grow, fixed rules", "T14": "T11 + grow, learned (limit 0.8)",
    "T15": "T11, chooser trained with shadows", "T16": "T11 + new grow, real photos only",
    "T17": "T11 + new grow, with shadows",
    "T18": "T17 + 3D egg under one light", "T19": "T18 + 81 photos from other places", "T20": "T19 + looser rule for a second egg (final)"}
KEPT = {"T4", "T5", "T7", "T11", "T17", "T18", "T19", "T20"}


def rows(name):
    return list(csv.DictReader(open(ROOT / f"results/{name}.csv")))


def photo(p):
    return cv2.cvtColor(cv2.imread(str(ROOT / f"data/images/{int(p):03d}.jpg")), cv2.COLOR_BGR2RGB)


def label(folder, p):
    return cv2.imread(str(ROOT / f"{folder}/{int(p):03d}.png"), 0)


def outline(im, mask, colour, width=5):
    c = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    return cv2.drawContours(im, c, -1, colour, width)


def trials():
    r = rows("trials")
    for x in rows("trials_shadow"):
        if x["trial"] in ("T13", "T14 limit 0.8"):
            r.append({**x, "trial": x["trial"][:3]})
    r += [{**x, "trial": x["trial"][:3]} for x in rows("trials_grow") if x["trial"] in ("T15", "T16", "T17 limit 0.7")]
    r += [x for x in rows("trials_3d") if x["trial"] != "T17"]
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    y = np.arange(len(r))[::-1]
    v = [float(x["mean_iou"]) for x in r]
    ax.barh(y, v, height=0.62, color=[BLUE if x["trial"] in KEPT else GREY for x in r])
    for yy, val in zip(y, v):
        ax.text(val + 0.01, yy, f"{val:.3f}", va="center", color=INK)
    ax.set_yticks(y, [f"{x['trial']}  {TRIALS[x['trial']]}" for x in r])
    ax.set_xlim(0, 1)
    ax.set_xlabel("Mean IoU on 88 development photos\n(blue = kept, grey = discarded)")
    ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(OUT / "trials.png")


def by_scene():
    data = [(x["scene"], float(x["iou"]), s) for s in ("dev", "eval") for x in rows(f"{s}_per_photo")]
    names = sorted({d[0] for d in data}, key=lambda n: np.mean([d[1] for d in data if d[0] == n]))
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    for s, c in (("dev", BLUE), ("eval", ORANGE)):
        d = [x for x in data if x[2] == s]
        ax.scatter([x[1] for x in d], [names.index(x[0]) for x in d], s=42, color=c, edgecolor="white", linewidth=1, zorder=3,
                   label={"dev": "Development scene", "eval": "Evaluation scene"}[s])
    ax.set_yticks(range(len(names)), [n.replace("_", " ") for n in names])
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    ax.set_xlim(-0.03, 1.03)
    ax.set_xlabel("IoU with the SAM mask (one dot per photo)")
    ax.tick_params(length=0)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1), ncols=2)
    fig.tight_layout()
    fig.savefig(OUT / "by_scene.png")


def errors():
    r = rows("eval_per_photo")
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.3))
    for ax, xk, yk, xl, yl in ((axes[0], "precision", "recall", "Precision", "Recall"),
                               (axes[1], "best_available_iou", "iou", "IoU of the best ellipse available", "IoU of the final result")):
        x, y = [float(v[xk]) for v in r], [float(v[yk]) for v in r]
        ax.plot([0, 1], [0, 1], color=GREY, linewidth=1, zorder=1)
        ax.scatter(x, y, s=42, color=ORANGE, edgecolor="white", linewidth=1, zorder=3)
        for v, a, b in zip(r, x, y):
            if float(v["iou"]) < 0.8:
                dx, dy = {("recall", "126"): (-7, 4), ("recall", "107"): (-7, -5), ("iou", "126"): (-7, 4), ("iou", "107"): (24, -2),
                          ("iou", "52"): (4, -11)}.get((yk, v["photo"]), (-7, 0))  # keep close labels apart
                ax.annotate(v["photo"], (a, b), xytext=(dx, dy), textcoords="offset points", ha="right", va="center", color=INK)
        ax.set(xlim=(0, 1.04), ylim=(0, 1.04), xlabel=xl, ylabel=yl, aspect="equal")
        ax.grid(color=GRID, linewidth=0.7)
    axes[0].set_title("Most mistakes are missing egg", fontsize=9, loc="left")
    axes[1].set_title("Below the line: wrong ellipse chosen", fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "errors.png")


def failures(name, photos):
    fig, axes = plt.subplots(2, len(photos), figsize=(6.8, 6.8 * 2 / len(photos) + 0.45))
    iou = {x["photo"]: float(x["iou"]) for s in ("dev", "eval") for x in rows(f"{s}_per_photo")}
    for (top, bottom), p in zip(axes.T, photos):
        true, pred = label("data/sam_masks", p) > 0, label("results/predictions", p) > 0
        top.imshow(outline(outline(photo(p), true, (0, 200, 0)), pred, (255, 30, 30)))
        top.set_title(f"{p}: IoU {iou[str(p)]:.2f}", fontsize=8)
        grey = cv2.cvtColor(cv2.cvtColor(photo(p), cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB) // 2 + 110
        grey[true & ~pred] = (37, 125, 224)
        grey[pred & ~true] = (244, 114, 48)
        bottom.imshow(grey)
        top.axis("off")
        bottom.axis("off")
    fig.tight_layout(pad=0.4)
    fig.savefig(OUT / f"{name}.png")


def steps(p=112):
    bgr = cv2.imread(str(ROOT / f"data/images/{p:03d}.jpg"))
    lab = eg.to_lab(bgr)
    small = eg.shrink(bgr, lab)[..., ::-1].copy()
    found = eg.search_outlines(lab)
    ell, _ = eg.fit_ellipses(lab, found)
    import json
    prob = eg.egg_probability(eg.describe(lab, ell), json.loads(eg.WEIGHTS.read_text()))
    a, b, c, d = (small.copy() for _ in range(4))
    for _, _, pts in found[:60]:
        cv2.polylines(a, [np.round(pts).astype(np.int32)], True, (244, 114, 48), 1)
    for e in ell:
        outline(b, eg.ellipse_mask(e, lab.shape), (244, 114, 48), 1)
    for k in eg.choose(lab, ell, prob):
        m = eg.ellipse_mask(ell[k], lab.shape)
        outline(c, m, (37, 125, 224), 2)
        outline(d, eg.grabcut(small[..., ::-1].copy(), m), (0, 200, 0), 2)
    fig, axes = plt.subplots(1, 4, figsize=(6.8, 2.0))
    for ax, im, t in zip(axes, (a, b, c, d), ("1. Search outlines", "2. Fit ellipses", "3. Choose the egg", "4. Clean the edge")):
        ax.imshow(im)
        ax.set_title(t, fontsize=8)
        ax.axis("off")
    fig.tight_layout(pad=0.4)
    fig.savefig(OUT / "steps.png")


def solid(photos=(4, 33, 142, 10, 12)):
    """Photo, recovered shape and light, and a drawn 3D egg put back in its place (dev photos)."""
    fig, axes = plt.subplots(3, len(photos), figsize=(6.8, 4.25))
    for col, p in zip(axes.T, photos):
        im, lab = photo(p), label("results/predictions", p)
        r = egg3d.reconstruct(im, lab == 1)
        shape, light = r["shape"], r["light"]
        marked = cv2.polylines(im.copy(), [egg3d.outline(shape).round().astype(np.int32)], True, (37, 125, 224), 5)
        a = shape[:2] + light[:2] * shape[3] * 0.7
        cv2.arrowedLine(marked, tuple(a.astype(int).tolist()), tuple(shape[:2].astype(int).tolist()), (255, 170, 0), 7, tipLength=0.25)
        inside, n = egg3d.facing(shape, lab.shape)
        shell = (np.median(r["shell"][100:156, 60:200], (0, 1)) / 255) ** 2.2
        drawn = im.copy()
        shade = r["ambient"] + (1 - r["ambient"]) * np.clip(n @ light, 0, None)
        drawn[inside] = (255 * np.clip(shell * shade[..., None], 0, 1) ** (1 / 2.2))[inside]
        for ax, v in zip(col, (im, marked, drawn)):
            ax.imshow(v)
            ax.axis("off")
        col[0].set_title(str(p), fontsize=8)
    fig.tight_layout(pad=0.4)
    fig.savefig(OUT / "solid.png")


def other_places(n=10):
    """Photos from other places, evenly spaced from the best to the worst score (not picked by eye)."""
    r = sorted(rows("blind_per_photo"), key=lambda x: -float(x["iou"]))
    fig, axes = plt.subplots(2, n // 2, figsize=(6.8, 2.75))
    for ax, i in zip(axes.flat, np.linspace(0, len(r) - 1, n).round().astype(int)):
        p = r[i]["photo"]
        im = cv2.cvtColor(cv2.imread(str(ROOT / f"data/extra/images/{p}.jpg")), cv2.COLOR_BGR2RGB)
        true, pred = (cv2.imread(str(ROOT / f"{f}/{p}.png"), 0) for f in ("data/extra/sam_masks", "results/predictions"))
        ax.imshow(outline(outline(im, true, (0, 200, 0)), pred, (255, 30, 30)))
        ax.set_title(f"IoU {float(r[i]['iou']):.2f}", fontsize=8)
        ax.axis("off")
    fig.tight_layout(pad=0.4)
    fig.savefig(OUT / "other_places.png")


def task1():
    colours = [(255, 60, 60), (0, 120, 255), (0, 200, 0)]
    fig, axes = plt.subplots(2, 5, figsize=(6.8, 3.25))
    for ax, p in zip(axes.flat, (2, 12, 32, 117, 148, 105, 116, 40, 36, 24)):
        im, lab = photo(p), label("data/sam_masks", p)
        for k in range(1, lab.max() + 1):
            im[lab == k] = (im[lab == k] * 0.45 + np.array(colours[k - 1]) * 0.55).astype(np.uint8)
        ax.imshow(im)
        ax.set_title(str(p), fontsize=8)
        ax.axis("off")
    fig.tight_layout(pad=0.4, h_pad=1.2)
    fig.savefig(OUT / "task1.png")


def tracking():
    v = cv2.VideoCapture(str(ROOT / "results/egg_tracking.mp4"))
    fig, axes = plt.subplots(3, 3, figsize=(6.8, 4.55))
    for ax, t in zip(axes.flat, (12, 20.4, 21.3, 22.6, 25, 29.2, 31.0, 31.5, 38)):
        v.set(cv2.CAP_PROP_POS_FRAMES, round(t * 24))
        ax.imshow(cv2.resize(v.read()[1], (640, 360), interpolation=cv2.INTER_AREA)[..., ::-1])
        ax.set_title(f"{t:.1f} s", fontsize=8)
        ax.axis("off")
    fig.tight_layout(pad=0.4, h_pad=1.2)
    fig.savefig(OUT / "tracking.png")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    trials()
    by_scene()
    errors()
    failures("failures_eval", [126, 3, 122, 107, 151])
    failures("failures_dev", [117, 125, 118, 12, 144])
    steps()
    task1()
    solid()
    other_places()
    tracking() if (ROOT / "results/egg_tracking.mp4").exists() else None
