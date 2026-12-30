"""Classical egg segmentation (no neural network).

1. search_outlines   from a grid of centres, find the best closed outline around each centre
2. fit_ellipses      turn outlines into ellipses and nudge each one onto the strongest edges
3. cues + choose     describe every ellipse with simple measurements and keep the real eggs
4. grow              if the chosen ellipse is only the lit part of a shaded egg, take the larger one
5. grabcut           clean each egg's edge with a colour model (also cuts away leaves in front)

Everything runs on the photo shrunk to 256 px (long side) in Lab colour, where the distance
between two colours is close to how different they look.
"""
import json
from pathlib import Path

import cv2
import numpy as np

SIZE = 256        # long side of the working image
STEP = 12         # spacing of the search centres (px)
N_ANG = 64        # directions looked at from each centre
RADII = np.arange(9, 112, 1.5)
N_EDGE = 72       # points checked along an ellipse
PHI = np.arange(N_EDGE) * 2 * np.pi / N_EDGE
SOFT = 6.0        # colour jump that counts as "half" an edge; makes weak white-on-white edges count
WEIGHTS = Path(__file__).resolve().parents[1] / "data/choose_weights.json"
GROW_WEIGHTS = WEIGHTS.with_name("grow_weights.json")


def to_lab(bgr):
    """Shrink, convert to Lab and blur a little to remove noise."""
    s = SIZE / max(bgr.shape[:2])
    small = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    return cv2.GaussianBlur(lab, (0, 0), 1.2)


def sample(lab, x, y):
    return cv2.remap(lab, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def soft_edge(diff, soft=SOFT):
    """Colour difference -> edge strength between 0 and 1."""
    d = np.sqrt((diff ** 2).sum(-1))
    return d / (d + soft)


def outside(lab, x, y, margin=2):
    h, w = lab.shape[:2]
    return (x < margin) | (y < margin) | (x > w - 1 - margin) | (y > h - 1 - margin)


# ---------------------------------------------------------------- 1. outline search
def search_outlines(lab):
    """Best closed outline around every centre.

    In polar form (angle, radius) a closed outline is a path from angle 0 to 360, so dynamic
    programming finds the one with the most edge under it. Going round three times and keeping
    the middle turn makes the two ends meet.
    Returns [(edge score, outline points on clear edges, all outline points)].
    """
    h, w = lab.shape[:2]
    cy, cx = [a.ravel() for a in np.meshgrid(np.arange(20, h - 19, STEP), np.arange(20, w - 19, STEP), indexing="ij")]
    n, n_r = len(cx), len(RADII)
    ang = np.arange(N_ANG) * 2 * np.pi / N_ANG

    def polar(r):
        x = cx[:, None, None] + np.cos(ang)[None, :, None] * r
        y = cy[:, None, None] + np.sin(ang)[None, :, None] * r
        v = sample(lab, x.reshape(n, -1), y.reshape(n, -1)).reshape(n, N_ANG, n_r, 3)
        return v, outside(lab, x, y, 0)

    inner, _ = polar(RADII - 2.5)
    outer, off = polar(RADII + 2.5)
    edge = soft_edge((inner - outer) * np.where(inner[..., :1] < outer[..., :1] - 2, 0.5, 1), 8)  # eggs are usually brighter
    edge[off] = 0.15

    gain = np.concatenate([edge] * 3, 1)
    total, back = gain[:, 0].copy(), np.zeros((n, 3 * N_ANG, n_r), np.int8)
    for t in range(1, 3 * N_ANG):
        padded = np.pad(total, ((0, 0), (2, 2)), constant_values=-1e9)
        moves = np.stack([padded[:, k:k + n_r] - 0.06 * abs(k - 2) for k in range(5)])  # small cost for changing radius
        best = moves.argmax(0)
        back[:, t] = best - 2
        total = moves.max(0) + gain[:, t]
    row = np.arange(n)
    path = np.zeros((n, 3 * N_ANG), int)
    path[:, -1] = total.argmax(1)
    for t in range(3 * N_ANG - 1, 0, -1):
        path[:, t - 1] = path[:, t] + back[row, t, path[:, t]]
    path = path[:, N_ANG:2 * N_ANG]
    support = np.take_along_axis(edge, path[..., None], 2)[..., 0]

    found = []
    for s in range(n):
        r = RADII[path[s]]
        pts = np.stack([cx[s] + np.cos(ang) * r, cy[s] + np.sin(ang) * r], 1).astype(np.float32)
        if not 0.008 < cv2.contourArea(pts) / (h * w) < 0.45:
            continue
        clear = pts[support[s] >= 0.8 * np.median(support[s])]
        found.append((support[s].mean(), clear, pts))
    return sorted(found, key=lambda f: -f[0])


# ---------------------------------------------------------------- 2. ellipses
def ellipse_points(ell, shift=0.0, scale=1.0):
    """Points on ellipses (K x [cx, cy, a, b, angle]), moved `shift` px along the outward normal."""
    c, s = np.cos(PHI), np.sin(PHI)
    a, b, t = ell[:, 2:3] * scale, ell[:, 3:4] * scale, ell[:, 4:5]
    nx, ny = b * c, a * s
    norm = np.hypot(nx, ny) + 1e-6
    x, y = a * c + shift * nx / norm, b * s + shift * ny / norm
    return ell[:, 0:1] + x * np.cos(t) - y * np.sin(t), ell[:, 1:2] + x * np.sin(t) + y * np.cos(t)


def edge_along(lab, ell, scale=1.0):
    """Signed colour jump (inside minus outside) at each ellipse point."""
    return sample(lab, *ellipse_points(ell, -2.5, scale)) - sample(lab, *ellipse_points(ell, 2.5, scale))


def edge_parts(lab, ell):
    """Edge strength round the ellipse in 12 parts, texture just inside it, and off-photo share."""
    off = outside(lab, *ellipse_points(ell))
    edge = soft_edge(edge_along(lab, ell))
    edge[off] = 0.15
    texture = (soft_edge(edge_along(lab, ell, 0.8)).mean(1) + soft_edge(edge_along(lab, ell, 0.55)).mean(1)) / 2
    return edge.reshape(len(ell), 12, -1).mean(-1), texture, off.mean(1)


def ellipse_score(lab, ell):
    """Good ellipse = edge all the way round, little texture inside, low colour, sensible size."""
    parts, texture, off = edge_parts(lab, ell)
    middle = sample(lab, *ellipse_points(ell, 0, 0.6))
    colour = np.median(np.hypot(middle[..., 1], middle[..., 2]), 1)
    size = np.sqrt(ell[:, 2] * ell[:, 3])
    aspect = ell[:, 2:4].min(1) / ell[:, 2:4].max(1)
    weak = np.sort(parts, 1)[:, 2:5].mean(1)
    score = (0.5 * parts.mean(1) + 0.5 * weak - 0.6 * texture) * np.exp(-colour / 50)
    score = score * np.minimum(1, size / 40) ** 0.4 * np.clip(parts.min(1) / 0.3, 0.3, 1)
    score[(size < 11) | (size > 95) | (aspect < 0.55) | (off > 0.35)] = -1
    return score


def ellipse_mask(e, shape):
    m = np.zeros(shape[:2], np.uint8)
    cv2.ellipse(m, ((e[0], e[1]), (2 * e[2], 2 * e[3]), np.degrees(e[4])), 1, -1)
    return m > 0


def fit_ellipses(lab, outlines, rounds=14, tries=14, start=60, keep=45):
    """Fit an ellipse to each outline, then hill-climb: try small random changes, keep improvements."""
    ell = []
    for _, clear, _ in outlines:
        if len(clear) >= 12:
            (x, y), (w, h), t = cv2.fitEllipseDirect(clear)
            if min(w, h) > 8 and max(w, h) < 230:
                ell.append((x, y, w / 2, h / 2, np.radians(t)))
    if not ell:
        return np.zeros((0, 5)), np.zeros(0)
    ell, rng = np.array(ell), np.random.default_rng(0)
    score = ellipse_score(lab, ell)
    top = np.argsort(-score)[:start]  # polishing hopeless ones only costs time
    ell, score, row = ell[top], score[top], np.arange(len(top))
    for i in range(rounds):
        z = rng.normal(size=(len(ell), tries, 5)) * 0.10 * 0.83 ** i  # steps get smaller each round
        new = np.repeat(ell[:, None], tries, 1)
        new[..., :2] += z[..., :2] * np.sqrt(ell[:, 2] * ell[:, 3])[:, None, None]
        new[..., 2:4] *= np.exp(z[..., 2:4])
        new[..., 4] += 2 * z[..., 4]
        s = ellipse_score(lab, new.reshape(-1, 5)).reshape(len(ell), tries)
        best = s.argmax(1)
        up = s[row, best] > score
        ell[up], score[up] = new[row, best][up], s[row, best][up]
    kept, masks = [], []
    for k in np.argsort(-score):  # drop near-identical ellipses
        if score[k] <= -1 or len(kept) == keep:
            break
        m = ellipse_mask(ell[k], lab.shape)
        if all((m & o).sum() < 0.8 * (m | o).sum() for o in masks):
            kept.append(k)
            masks.append(m)
    return ell[kept], score[kept]


# ---------------------------------------------------------------- 3. choosing
CUES = ["weak_side", "weakest_part", "texture_inside", "shading_error", "size", "inside_brighter"]


def shading_error(lab, e):
    """An egg is a smooth curved surface, so a simple quadratic explains its shading well."""
    inside = ellipse_mask(np.r_[e[:2], e[2:4] * 0.85, e[4]], lab.shape)
    yy, xx = np.nonzero(inside)
    r = np.sqrt(e[2] * e[3])
    x, y, light = (xx - e[0]) / r, (yy - e[1]) / r, lab[inside][:, 0]
    surface = np.stack([np.ones_like(x), x, y, x * x, y * y, x * y], 1)
    coef = np.linalg.lstsq(surface, light, rcond=None)[0]
    return np.abs(light - surface @ coef)


def cues(lab, ell):
    """One row of CUES per ellipse."""
    parts, texture, _ = edge_parts(lab, ell)
    return np.stack([np.sort(parts, 1)[:, 2:5].mean(1),
                     parts.min(1),
                     texture,
                     [np.log1p(np.median(shading_error(lab, e))) for e in ell],
                     np.log(np.sqrt(ell[:, 2] * ell[:, 3]) / 40),
                     (edge_along(lab, ell)[..., 0] > 0).mean(1)], 1)


def egg_probability(rows, w):
    z = (rows - np.array(w["mean"])) / np.array(w["std"])
    return 1 / (1 + np.exp(-(z @ np.array(w["coef"]) + w["bias"])))


def choose(lab, ell, prob, min_prob=0.6):
    """Best ellipse, plus others that also look like eggs and match the best one in size and colour."""
    picked = []
    for k in np.argsort(-prob):
        if picked and prob[k] < min_prob:
            break
        m = ellipse_mask(ell[k], lab.shape)
        colour, size = np.median(lab[m], 0), np.sqrt(ell[k, 2] * ell[k, 3])
        if picked:
            _, _, colour0, size0 = picked[0]
            if not 0.55 < size / size0 < 1.8 or abs(colour[0] - colour0[0]) > 25 or np.hypot(*(colour - colour0)[1:]) > 9:
                continue
            if any((m & o).sum() > 0.25 * min(m.sum(), o.sum()) for _, o, _, _ in picked):
                continue
        picked.append((k, m, colour, size))
    return [p[0] for p in picked]


# ---------------------------------------------------------------- 4. shadows
GROW_CUES = ["weak_side", "weakest_part", "texture_inside", "two_level_shading", "egg_goes_on_outside",
             "size_ratio", "added_brightness", "added_colour", "more_likely"]


def two_level_shading(lab, e):
    """Shading error when the surface may also have one step in brightness (a shadow line)."""
    inside = ellipse_mask(np.r_[e[:2], e[2:4] * 0.85, e[4]], lab.shape)
    yy, xx = np.nonzero(inside)
    if len(xx) < 20:
        return 0.0
    r = np.sqrt(e[2] * e[3])
    x, y, light = (xx - e[0]) / r, (yy - e[1]) / r, lab[inside][:, 0]
    lit = cv2.threshold(np.clip(light * 2.55, 0, 255).astype(np.uint8), 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1].ravel()
    surface = np.stack([np.ones_like(x), x, y, x * x, y * y, x * y, lit], 1)
    coef = np.linalg.lstsq(surface, light, rcond=None)[0]
    return np.log1p(np.median(np.abs(light - surface @ coef)))


def goes_on_outside(lab, ell):
    """Share of the rim (12 parts) where the outside has the same hue, is smooth and not brighter: shaded egg."""
    rings = [np.stack([sample(lab, *ellipse_points(ell, s)) for s in np.linspace(a, b, 4)], 2) for a, b in ((-7, -3), (3, 7))]
    inner, outer = (np.median(v.reshape(len(ell), 12, -1, 3), 2) for v in rings)
    step = np.abs(np.diff(rings[1][..., 0], axis=1))
    texture = np.stack([step[:, k:k + 6].mean((1, 2)) for k in range(0, N_EDGE, 6)], 1)
    d = outer - inner
    return ((np.hypot(d[..., 1], d[..., 2]) < 4) & (texture < 1.2) & (d[..., 0] < 2)).mean(1)


def grow_options(lab, ell, rows, prob, picked):
    """Every larger ellipse j that contains a picked ellipse k, as (k, j, GROW_CUES)."""
    masks = [ellipse_mask(e, lab.shape) for e in ell]
    goes_on, logit = goes_on_outside(lab, ell), np.log(np.clip(prob, 1e-3, 1 - 1e-3) / (1 - np.clip(prob, 1e-3, 1 - 1e-3)))
    options = []
    for k in picked:
        for j, big in enumerate(masks):
            ratio = big.sum() / masks[k].sum()
            if not 1.12 < ratio < 5 or (big & masks[k]).sum() < 0.85 * masks[k].sum():
                continue
            if any((big & masks[o]).sum() > 0.25 * masks[o].sum() for o in picked if o != k):
                continue  # would swallow another egg
            d = np.median(lab[big & ~masks[k]], 0) - np.median(lab[masks[k]], 0)
            options.append((k, j, [*rows[j, :3], two_level_shading(lab, ell[j]), goes_on[j], np.log(ratio),
                                   d[0] / 20, np.hypot(d[1], d[2]) / 10, logit[j] - logit[k]]))
    return options


def grow(options, picked, w, limit=0.7):
    """Swap a picked ellipse for its best larger one when the model is at least `limit` sure."""
    p = egg_probability(np.array([x for _, _, x in options]).reshape(-1, len(GROW_CUES)), w)
    best = {k: max([(v, j) for v, (a, j, _) in zip(p, options) if a == k and v > limit], default=(0, k))[1] for k in picked}
    return [best[k] for k in picked]


# ---------------------------------------------------------------- 5. clean the edge
def grabcut(small, m, others=()):
    """Colour-model clean-up of one mask; keeps the old mask if the new one runs away."""
    u, k = m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    n = max(2, int(0.12 * np.sqrt(m.sum() / np.pi)))
    g = np.full(m.shape, cv2.GC_BGD, np.uint8)
    g[cv2.dilate(u, k, iterations=n) > 0] = cv2.GC_PR_BGD
    g[m] = cv2.GC_PR_FGD
    g[cv2.erode(u, k, iterations=2 * n) > 0] = cv2.GC_FGD
    for o in others:
        g[o & ~m] = cv2.GC_BGD
    if not (g & 1).any() or not (~g & 1).any():
        return m
    cv2.grabCut(small, g, None, np.zeros((1, 65)), np.zeros((1, 65)), 3, cv2.GC_INIT_WITH_MASK)
    new = (g & 1) > 0
    return new if (new & m).sum() > 0.75 * (new | m).sum() else m


def shrink(bgr, lab):
    return cv2.resize(bgr, lab.shape[1::-1], interpolation=cv2.INTER_AREA)


def to_label(masks, shape):
    """Small masks -> full-size label image (0 background, 1..n eggs, best egg on top)."""
    label = np.zeros(shape[:2], np.uint8)
    for i, m in reversed(list(enumerate(masks, 1))):
        label[cv2.resize(m.astype(np.float32), shape[1::-1], interpolation=cv2.INTER_LINEAR) > 0.5] = i
    return label


def segment(bgr):
    """Photo -> (label image, [probability of each egg])."""
    lab = to_lab(bgr)
    ell, _ = fit_ellipses(lab, search_outlines(lab))
    if not len(ell):
        return np.zeros(bgr.shape[:2], np.uint8), []
    rows = cues(lab, ell)
    prob = egg_probability(rows, json.loads(WEIGHTS.read_text()))
    keep = choose(lab, ell, prob)
    keep = grow(grow_options(lab, ell, rows, prob, keep), keep, json.loads(GROW_WEIGHTS.read_text()))
    masks = [ellipse_mask(ell[k], lab.shape) for k in keep]
    small = shrink(bgr, lab)
    masks = [grabcut(small, m, [o for o in masks if o is not m]) for m in masks]
    return to_label(masks, bgr.shape), prob[keep].tolist()
