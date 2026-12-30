"""Scores results/tracks (from src/track.py) against the SAM 2.1 video reference."""
import pickle
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    ref = np.load(ROOT / "results/cache/sam_video.npz")
    frames = pickle.loads((ROOT / "results/cache/tracks.pkl").read_bytes())
    ious, wrong, missed, extra, total = {}, 0, 0, 0, 0
    bad = []
    for f, true in zip(ref["frame"], ref["label"]):
        eggs = {n: m for n, _, _, m in frames[f] if m is not None}
        for n in (1, 2):
            t = true == n
            if t.sum() < 30:                       # fully covered: nothing to find
                extra += n in eggs
                continue
            total += 1
            if n not in eggs:
                missed += 1
                bad.append((int(f), n, "missed"))
                continue
            other = (eggs[n] & (true == 3 - n)).sum()
            same = (eggs[n] & t).sum()
            if other > same:
                wrong += 1
            if same == 0:
                bad.append((int(f), n, "off target"))
            ious.setdefault(n, []).append(same / (eggs[n] | t).sum())
    print(f"egg sightings in the reference: {total}")
    print(f"found: {total - missed} ({(total - missed) / total:.1%}), missed {missed}, on the wrong egg {wrong}, "
          f"off target {sum(b[2] == 'off target' for b in bad)}, drawn while fully covered {extra}")
    for n, v in ious.items():
        print(f"egg {n}: mean IoU {np.mean(v):.3f}, median {np.median(v):.3f}")
    print("problem frames:", bad)


if __name__ == "__main__":
    main()
