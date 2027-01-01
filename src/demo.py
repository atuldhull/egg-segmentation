"""Demo page: drop in a photo and watch the method find the egg, step by step.

    python src/demo.py       then open http://127.0.0.1:8000
"""
import base64
import csv
import json
import time
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np

import egg3d
import eggseg as eg

ROOT = Path(__file__).resolve().parents[1]
PAGE = Path(__file__).with_name("demo.html")
PORT = 8000
MAX_BYTES = 30_000_000
KNOWN = {name: [r["photo"] for r in csv.DictReader(open(ROOT / f"results/{name}_per_photo.csv"))] for name in ("eval", "blind")}
CHECK = json.loads(eg.CHECK_WEIGHTS.read_text())


def outlines_of(label):
    """Label image -> list of outlines, each a list of [x, y] between 0 and 1."""
    h, w = label.shape
    found = []
    for k in np.unique(label[label > 0]):
        for c in cv2.findContours((label == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            if len(c) > 2:
                found.append(((c[:, 0] + 0.5) / (w, h)).round(4).tolist())
    return found


def jpeg(bgr, long_side):
    s = min(1, long_side / max(bgr.shape[:2]))
    small = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()


def solids(bgr, label):
    """3D egg for every mask, in shares of the photo width, with its shell as a small picture."""
    s = min(1, 640 / max(label.shape))
    bgr, label = (cv2.resize(v, None, fx=s, fy=s, interpolation=how) for v, how in ((bgr, cv2.INTER_AREA), (label, cv2.INTER_NEAREST)))
    found = []
    for k in np.unique(label[label > 0]):
        if (label == k).sum() < 200:
            continue
        r = egg3d.reconstruct(bgr, label == k)
        cx, cy, turn, length, width, w = r["shape"]
        shell = cv2.imencode(".jpg", r["shell"], [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
        found.append(dict(at=[cx / label.shape[1], cy / label.shape[1]], turn=turn, length=length / label.shape[1], width=width / label.shape[1],
                          w=w / label.shape[1], light=r["light"].tolist(), ambient=r["ambient"], com=r["centre_of_mass"],
                          slim=r["width_over_length"], shell="data:image/jpeg;base64," + base64.b64encode(shell).decode()))
    return found


def analyse(bgr, sam=None):
    """Run the method and describe every step as outlines the page can draw. SAM's mask is only used for the score."""
    cv2.setRNGSeed(0)  # GrabCut uses random numbers; same photo, same answer
    start = time.perf_counter()
    r = eg.segment_steps(bgr)
    sure = eg.is_egg(r["check"], CHECK)
    passed = np.where(np.r_[False, sure >= eg.IS_EGG][r["label"]], r["label"], 0)
    seconds = time.perf_counter() - start
    h, w = eg.to_lab(bgr).shape[:2]
    ellipses = np.stack(eg.ellipse_points(r["ellipses"]), 2) / (w, h) if len(r["ellipses"]) else np.zeros((0, 1, 2))
    known = {}
    if sam is not None:
        overlap = lambda mask: float((mask & (sam > 0)).sum() / max((mask | (sam > 0)).sum(), 1))
        refused = (r["label"] > 0) & (passed == 0)
        known = dict(sam=outlines_of(sam), iou=overlap(passed > 0), refused_an_egg=bool((refused & (sam > 0)).sum() > 0.5 * refused.sum() > 0))
    return dict(known, image="data:image/jpeg;base64," + base64.b64encode(jpeg(bgr, 1400)).decode(),
                width=bgr.shape[1], height=bgr.shape[0], seconds=round(seconds, 1), prob=sure[sure >= eg.IS_EGG].tolist(),
                outlines=[(p / (w, h)).round(4).tolist() for _, _, p in r["outlines"]], ellipses=ellipses.round(4).tolist(),
                chosen=[int(k) for k in r["chosen"]], grown=[int(k) for k in r["grown"]], final=outlines_of(passed),
                refused=outlines_of(np.where(passed, 0, r["label"])), solids=solids(bgr, passed))


def read(photo):
    """(photo, SAM mask) of an evaluation photo (a number) or a photo from another place (an Open Images id)."""
    folder, name = (ROOT / "data", photo.zfill(3)) if photo in KNOWN["eval"] else (ROOT / "data/extra", photo)
    return cv2.imread(str(folder / f"images/{name}.jpg")), cv2.imread(str(folder / f"sam_masks/{name}.png"), 0)


@lru_cache
def analyse_known(photo):
    return analyse(*read(photo))


@lru_cache
def thumb(photo):
    """The photo cropped to its largest egg."""
    bgr, sam = read(photo)
    x, y, w, h = cv2.boundingRect((sam == np.bincount(sam[sam > 0]).argmax()).astype(np.uint8))
    half = int(0.62 * max(w, h))
    padded = cv2.copyMakeBorder(bgr, half, half, half, half, cv2.BORDER_REPLICATE)
    cx, cy = x + w // 2 + half, y + h // 2 + half
    return jpeg(padded[cy - half:cy + half, cx - half:cx + half], 160)


class Handler(BaseHTTPRequestHandler):
    def reply(self, body, kind="application/json", status=200):
        body = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parts = urlparse(self.path).path.strip("/").split("/")
        photo = parts[1] if len(parts) == 2 and parts[1] in KNOWN["eval"] + KNOWN["blind"] else None
        if parts == [""]:
            self.reply(PAGE.read_bytes(), "text/html; charset=utf-8")
        elif parts == ["photos"]:
            self.reply(KNOWN)
        elif parts[0] == "thumb" and photo:
            self.reply(thumb(photo), "image/jpeg")
        elif parts[0] == "analyse" and photo:
            self.reply(analyse_known(photo))
        else:
            self.reply(dict(error="Not found."), status=404)

    def do_POST(self):
        size = int(self.headers.get("Content-Length", 0))
        if size > MAX_BYTES:
            self.close_connection = True
            return self.reply(dict(error="That file is over 30 MB. Use a smaller photo."), status=413)
        data = np.frombuffer(self.rfile.read(size), np.uint8)
        bgr = cv2.imdecode(data, cv2.IMREAD_COLOR) if size else None
        if bgr is None:
            return self.reply(dict(error="That file could not be read as a photo. Use a JPG or PNG."), status=400)
        if max(bgr.shape[:2]) > 4 * min(bgr.shape[:2]):
            return self.reply(dict(error="That photo is too long and thin. Crop it closer to the egg."), status=400)
        self.reply(analyse(bgr))

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    print(f"Open http://127.0.0.1:{PORT} (Ctrl+C to stop)")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
