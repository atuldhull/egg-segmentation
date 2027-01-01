"""Task 4: follow each egg through the video and keep its number.

    python src/track.py            data/video/egg_spin.mp4 -> results/egg_tracking.mp4

Every frame goes through the same photo method (eggseg). The tracker then works in this order:
1. match detections to eggs that were visible in the last frame (nearest pairs, Hungarian method)
2. match what is left to eggs that were lost; the allowed distance grows with the time lost
3. an egg without a detection is followed by its visible patches: pixels of its own colour, close
   to where it was last, next to skin (the hand holding it) and not part of the empty scene
4. a detection nobody claims for 5 frames becomes a new egg
"""
import csv
import json
import pickle
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from scipy.optimize import linear_sum_assignment

import eggseg as eg

ROOT = Path(__file__).resolve().parents[1]
VIDEO = ROOT / "data/video/egg_spin.mp4"
OUT = ROOT / "results/egg_tracking.mp4"
CACHE = ROOT / "results/cache/detections.pkl"
MIN_PROB = 0.9     # stricter than for photos: a missed frame is cheap here, a false egg is not
STEP_GATE = 0.6    # an egg may move this many egg lengths between two frames
LOST_GATE = 0.15   # and this much more for every frame it was lost
BIRTH = 5          # frames an unclaimed detection must last to become an egg
FORGET = 12        # frames without any egg at all after which the shot is over
COLOURS = [(60, 60, 235), (225, 130, 40), (60, 190, 60), (30, 200, 240)]  # BGR
cv2.setNumThreads(1)


def detect_chunk(span):
    """Eggs in frames [start, stop): list of (centre, length, small mask) per frame."""
    v, w, out = cv2.VideoCapture(str(VIDEO)), json.loads(eg.WEIGHTS.read_text()), []
    v.set(cv2.CAP_PROP_POS_FRAMES, span[0])
    for _ in range(*span):
        bgr = v.read()[1]
        lab = eg.to_lab(bgr)
        ell, _ = eg.fit_ellipses(lab, eg.search_outlines(lab))
        eggs = []
        if len(ell):
            prob = eg.egg_probability(eg.describe(lab, ell), w)
            keep = [k for k in eg.choose(lab, ell, prob, MIN_PROB) if prob[k] >= MIN_PROB]
            masks = [eg.ellipse_mask(ell[k], lab.shape) for k in keep]
            small = eg.shrink(bgr, lab)
            for k, m in zip(keep, masks):
                m = eg.grabcut(small, m, [o for o in masks if o is not m])
                eggs.append((ell[k][:2].copy(), 2 * ell[k][2:4].max(), m))
        out.append(eggs)
    return out


def detections():
    if CACHE.exists() and "--fresh" not in sys.argv:
        return pickle.loads(CACHE.read_bytes())
    n = int(cv2.VideoCapture(str(VIDEO)).get(cv2.CAP_PROP_FRAME_COUNT))
    with ProcessPoolExecutor(6) as ex:
        found = sum(ex.map(detect_chunk, [(i, min(i + 40, n)) for i in range(0, n, 40)]), [])
    CACHE.write_bytes(pickle.dumps(found))
    return found


class Egg:
    def __init__(self, number, det, lab):
        self.number, self.colour = number, None
        self.see(det, lab)

    def see(self, det, lab):
        self.pos, self.length, self.mask = det
        self.lost, self.state = 0, "visible"
        self.area = self.mask.sum()
        c = np.median(lab[self.mask], 0)
        self.colour = c if self.colour is None else 0.9 * self.colour + 0.1 * c

    def follow(self, lab, taken, scene):
        """No detection: look for patches of the egg's own colour, near its last place and next to skin."""
        diff = lab - self.colour
        same = (np.abs(diff[..., 0]) < 23) & (np.abs(diff[..., 1]) < 6) & (np.abs(diff[..., 2]) < 2.5) & ~taken
        same &= ~(np.sqrt(((lab - scene) ** 2).sum(-1)) < 10)  # looks like it always does here: shirt, wall
        same = cv2.morphologyEx(same.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        skin = ((lab[..., 1] > 10) & (lab[..., 2] > 8) & (lab[..., 0] > 22)).astype(np.uint8)
        by_skin = cv2.dilate(cv2.morphologyEx(skin, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)), np.ones((11, 11), np.uint8)) > 0
        n, comp, stats, centre = cv2.connectedComponentsWithStats(same)
        gate = self.length * (STEP_GATE + LOST_GATE * self.lost)
        best, patches = 0, []
        for k in range(1, n):
            part = stats[k, 4] / self.area
            dist = np.hypot(*(centre[k] - self.pos))
            if not 0.04 < part < 1.2 or dist > gate:
                continue
            patch = comp == k
            rim = patch & ~(cv2.erode(patch.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
            touch = by_skin[rim].mean()
            if touch < 0.1 and part < 0.25:  # small scraps must be next to the hand
                continue
            patches.append(k)
            value = part * max(touch, 0.1) * (1 - 0.5 * dist / gate)
            if value > best:
                best, main = value, k
        if best > 0:  # join the pieces seen between the fingers
            near = [k for k in patches if np.hypot(*(centre[k] - centre[main])) < 0.6 * self.length]
            self.mask = np.isin(comp, near)
            self.pos = np.array([c.mean() for c in np.nonzero(self.mask)[::-1]])
            self.lost, self.state = 0, "partly hidden"
        else:
            self.mask, self.lost, self.state = None, self.lost + 1, "hidden"


def assign(eggs, dets):
    """Closest pairs within each egg's allowed distance."""
    if not eggs or not dets:
        return []
    cost = np.array([[np.hypot(*(d[0] - e.pos)) / (e.length * (STEP_GATE + LOST_GATE * e.lost)) for d in dets] for e in eggs])
    i, j = linear_sum_assignment(np.minimum(cost, 1e3))
    return [(eggs[a], b) for a, b in zip(i, j) if cost[a, b] <= 1]


def empty_scene(found):
    """Usual colour of every pixel while eggs are in view, ignoring the eggs (NaN where an egg always lies)."""
    v, stack = cv2.VideoCapture(str(VIDEO)), []
    for i, dets in enumerate(found):
        bgr = v.read()[1]
        if dets and i % 10 == 0:
            lab = eg.to_lab(bgr)
            for _, _, m in dets:
                lab[cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0] = np.nan
            stack.append(lab)
    with np.errstate(all="ignore"):
        return np.nanmedian(stack, 0)


def track(found):
    v, eggs, waiting, frames, idle = cv2.VideoCapture(str(VIDEO)), [], [], [], 0
    scene = empty_scene(found)
    total = 0
    for dets in found:
        lab = eg.to_lab(v.read()[1])
        free, done = sorted(range(len(dets)), key=lambda k: dets[k][0][0]), set()  # left to right
        for group in ([e for e in eggs if e.lost == 0], [e for e in eggs if e.lost > 0]):
            for e, j in assign(group, [dets[k] for k in free]):
                e.see(dets[free[j]], lab)
                done.add(e.number)
            free = [k for k in free if not any(e.number in done and e.mask is dets[k][2] for e in eggs)]
        taken = np.zeros(lab.shape[:2], bool)
        for e in eggs:
            if e.number in done:
                taken |= cv2.dilate(e.mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        for e in eggs:
            if e.number not in done:
                e.follow(lab, taken, scene)
                if e.mask is not None:
                    taken |= e.mask
        still = []
        for k in free:
            d = dets[k]
            if any(e.mask is not None and np.hypot(*(d[0] - e.pos)) < 0.5 * e.length for e in eggs):
                continue
            age = max([a for p, a in waiting if np.hypot(*(p - d[0])) < STEP_GATE * d[1]], default=0) + 1
            if age >= BIRTH:
                total += 1
                eggs.append(Egg(total, d, lab))
            else:
                still.append((d[0], age))
        waiting = still
        idle = 0 if any(e.lost == 0 for e in eggs) else idle + 1
        if idle > FORGET:
            eggs = []
        frames.append([(e.number, e.state, e.pos.copy(), e.mask) for e in eggs])
    return frames


def render(frames):
    v = cv2.VideoCapture(str(VIDEO))
    fps, w, h = v.get(cv2.CAP_PROP_FPS), int(v.get(3)), int(v.get(4))
    s = w / eg.SIZE
    ff = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                           "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p",
                           "-movflags", "+faststart", str(OUT)], stdin=subprocess.PIPE)
    trail = {}
    for i, eggs in enumerate(frames):
        im = v.read()[1]
        for number, state, pos, mask in eggs:
            c = COLOURS[(number - 1) % 4]
            path = trail.setdefault(number, [])
            if mask is not None:
                path.append(np.round((pos + 0.5) * s).astype(int))
                big = (cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR) > 0.5)
                im[big] = (0.55 * im[big] + 0.45 * np.array(c)).astype(np.uint8)
                cv2.drawContours(im, cv2.findContours(big.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, c, 3)
                x, y = path[-1]
                text = f"Egg {number}" + ("" if state == "visible" else " (partly hidden)")
                cv2.putText(im, text, (x - 40, y - 75), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5, cv2.LINE_AA)
                cv2.putText(im, text, (x - 40, y - 75), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            else:
                path.clear()  # do not draw a jump across a hidden stretch
            if len(path) > 1:
                cv2.polylines(im, [np.array(path[-36:])], False, c, 2, cv2.LINE_AA)
        for k, (number, state, _, _) in enumerate(eggs):
            cv2.putText(im, f"Egg {number}: {state}", (20, 40 + 32 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.putText(im, f"Egg {number}: {state}", (20, 40 + 32 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLOURS[(number - 1) % 4], 2, cv2.LINE_AA)
        ff.stdin.write(im.tobytes())
    ff.stdin.close()
    ff.wait()


if __name__ == "__main__":
    frames = track(detections())
    (ROOT / "results/cache/tracks.pkl").write_bytes(pickle.dumps(frames))  # for evaluate_tracking.py
    with open(ROOT / "results/tracks.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "egg", "state", "x", "y"])  # x, y in video pixels
        s = 1280 / eg.SIZE
        w.writerows([i, n, st, *(np.round((p + 0.5) * s, 1) if m is not None else ("", ""))]
                    for i, eggs in enumerate(frames) for n, st, p, m in eggs)
    render(frames)
    seen = {}
    for eggs in frames:
        for n, st, _, _ in eggs:
            seen.setdefault(n, {}).setdefault(st, 0)
            seen[n][st] += 1
    print("frames per egg:", seen)
