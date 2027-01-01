"""A 3D egg from one photo: shape, light, true shell colour and centre of mass.

An egg is a solid of revolution, so its outline gives its whole shape. The outline is described by the
Hugelschaffer egg curve (length L, width B, and w, which moves the widest part towards the blunt end):

    r(x) = B/2 * sqrt((L^2 - 4x^2) / (L^2 + 8wx + 4w^2)),   -L/2 <= x <= L/2

The shape gives the direction the surface faces at every pixel, and with it the light can be solved for:
brightness = shell colour * (ambient + direct * max(0, facing . light)).

Assumption: the long axis lies flat in the photo. An egg pointing at the camera looks rounder than it is.
"""
import cv2
import numpy as np
from scipy.optimize import least_squares

HALF = np.linspace(-0.5, 0.5, 401)
_i = np.arange(400)
_z = 1 - (_i + 0.5) / 400 * 1.15                      # light directions: everything in front, a little behind
_a = 2 * np.pi * _i / ((1 + 5 ** 0.5) / 2)
LIGHTS = np.stack([np.sqrt(1 - _z ** 2) * np.cos(_a), np.sqrt(1 - _z ** 2) * np.sin(_a), _z], 1)


def radius(x, L, B, w):
    """Half-width of the egg at position x along its axis (the blunt end is at negative x for w > 0)."""
    return B / 2 * np.sqrt(np.clip(L * L - 4 * x * x, 0, None) / (L * L + 8 * w * x + 4 * w * w))


def outline(p, n=120):
    """Points on the egg curve p = [cx, cy, angle, L, B, w]."""
    cx, cy, t, L, B, w = p
    a = np.arange(n) * 2 * np.pi / n
    x = L / 2 * np.cos(a)
    y = np.sign(np.sin(a)) * radius(x, L, B, w)
    return np.stack([cx + x * np.cos(t) - y * np.sin(t), cy + x * np.sin(t) + y * np.cos(t)], 1)


def fit_shape(mask):
    """Egg curve for one mask. Points on the photo border are ignored and outliers (leaves, fingers) count less."""
    h, w = mask.shape
    c = np.concatenate(cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0])[:, 0].astype(float)
    hull = cv2.convexHull(c.astype(np.float32))        # dents are things lying in front of the egg
    c = c[[abs(cv2.pointPolygonTest(hull, (float(x), float(y)), True)) < 0.015 * np.sqrt(mask.sum()) + 1 for x, y in c]]
    inner = c[(c[:, 0] > 1) & (c[:, 1] > 1) & (c[:, 0] < w - 2) & (c[:, 1] < h - 2)]
    pts = inner if len(inner) >= 20 else c
    pts = pts[np.linspace(0, len(pts) - 1, min(len(pts), 160)).astype(int)]
    (cx, cy), (d1, d2), t = cv2.fitEllipseDirect(pts.astype(np.float32))
    B, L, t = min(d1, d2), max(d1, d2), np.radians(t + (90 if d2 >= d1 else 0))
    size = np.sqrt(L * B)

    def miss(q):
        o = outline(np.r_[q[:2] * size, q[2], q[3:5] * size, q[5] * q[3] * size])
        return np.sqrt(((pts[:, None] - o[None]) ** 2).sum(-1).min(1)) / size

    fits = [least_squares(miss, [cx / size, cy / size, t + turn, L / size, B / size, 0.04], loss="soft_l1", f_scale=0.01, max_nfev=40,
                          bounds=([-9, -9, -20, 0.5, 0.4, 0], [9, 9, 20, 2, 1.6, 0.14])) for turn in (0, np.pi)]
    q = min(fits, key=lambda f: f.cost).x
    p = np.r_[q[:2] * size, q[2], q[3:5] * size, q[5] * q[3] * size]
    return p if p[3] >= p[4] else np.r_[p[:2], p[2] + np.pi / 2, p[4], p[3], 0]  # nearly round: keep L the longer side


def facing(p, shape):
    """Per pixel: inside the egg?, and the direction its surface faces (x right, y down, z to the camera)."""
    cx, cy, t, L, B, w = p
    yy, xx = np.mgrid[:shape[0], :shape[1]].astype(float)
    x = (xx - cx) * np.cos(t) + (yy - cy) * np.sin(t)
    y = -(xx - cx) * np.sin(t) + (yy - cy) * np.cos(t)
    r = radius(np.clip(x, -L / 2, L / 2), L, B, w)
    inside = (np.abs(x) < L / 2) & (np.abs(y) < r)
    e = L * 1e-3
    slope = (radius(np.clip(x + e, -L / 2, L / 2), L, B, w) ** 2 - radius(np.clip(x - e, -L / 2, L / 2), L, B, w) ** 2) / (4 * e)  # r r'
    n = np.stack([-slope, y, np.sqrt(np.clip(r * r - y * y, 0, None))], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
    return inside, np.stack([n[..., 0] * np.cos(t) - n[..., 1] * np.sin(t), n[..., 0] * np.sin(t) + n[..., 1] * np.cos(t), n[..., 2]], -1)


def fit_light(bright, n):
    """Best single light for brightness values with known facing: (direction, ambient, direct), ambient + direct = 1."""
    s = np.clip(n @ LIGHTS.T, 0, None)
    ds, db = s - s.mean(0), bright - bright.mean()
    k = np.clip((ds * db[:, None]).sum(0) / ((ds ** 2).sum(0) + 1e-6), 0, None)
    a = bright.mean() - k * s.mean(0)
    k, a = np.where(a < 0, bright.mean() / (s.mean(0) + 1e-6), k), np.clip(a, 0, None)
    j = np.abs(bright[:, None] - a - k * s).mean(0).argmin()
    return LIGHTS[j], a[j] / (a[j] + k[j]), k[j] / (a[j] + k[j])


def solid(p):
    """Centre of mass (share of the length, from the blunt end) and width / length, for an evenly filled egg."""
    *_, L, B, w = p
    area = radius(HALF * L, L, B, w) ** 2
    return float((HALF * area).sum() / area.sum() + 0.5), float(B / L)


def reconstruct(bgr, mask, size=256):
    """One egg -> shape, light, centre of mass, and its shell with the lighting removed (size x size, blunt end left)."""
    p = fit_shape(mask)
    s = 200 / p[3]                                     # work at 200 px egg length
    turn = cv2.getRotationMatrix2D((float(p[0]), float(p[1])), np.degrees(p[2]), s)
    turn[:, 2] += size / 2 - p[:2]
    crop = cv2.warpAffine(bgr, turn, (size, size), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    seen = cv2.warpAffine(mask.astype(np.uint8), turn, (size, size), flags=cv2.INTER_NEAREST) > 0
    q = np.array([size / 2, size / 2, 0, 200, p[4] * s, p[5] * s])
    inside, n = facing(q, (size, size))
    seen = cv2.erode((seen & inside).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    linear = (crop / 255.0) ** 2.2
    light, ambient, direct = fit_light(linear[seen].mean(1)[::7], n[seen][::7])
    shade = ambient + direct * np.clip(n @ light, 0, None)
    shell = np.clip(linear / np.maximum(shade, 0.25)[..., None], 0, 1) ** (1 / 2.2)
    shell = cv2.inpaint((shell * 255).astype(np.uint8), (~seen).astype(np.uint8), 5, cv2.INPAINT_TELEA) if (~seen & inside).any() else shell
    c, d = np.cos(p[2]), np.sin(p[2])
    com, slim = solid(p)
    return dict(shape=p, light=np.array([light[0] * c - light[1] * d, light[0] * d + light[1] * c, light[2]]), ambient=float(ambient),
                shell=shell, centre_of_mass=com, width_over_length=slim)
