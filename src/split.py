"""Scene-level dev/eval split (4:1).

Photos of the same setting are near-copies of each other, so a random split would leak.
Every photo is assigned to a scene by eye and a whole scene goes to one side only.
Scenes used while exploring ideas are fixed to dev; eval is a seeded random draw from the rest.
"""
import csv
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

EXPLORED = {  # looked at closely while choosing the method, so they can only be dev
    "dark_hand": [1, 2, 25],
    "leaves": [10, 11, 12, 13, 49],
    "keyboard": [17, 18, 19, 43],
    "pink_tub": [21, 22, 34, 35, 39, 40],
    "paper": [30, 32],
    "ash": [14, 27, 36, 41, 50, 78],
    "brown_counter": [100, 101, 103, 105, 115, 121, 132, 133, 134, 136, 140, 142, 144, 148],
    "white_bag": [104, 106, 109, 111, 112, 123, 125, 143],
    "steel_pot": [113, 114, 124, 128, 129, 135, 145, 147, 153, 159],
    "foil": [118, 119, 131, 138],
}
OTHER = {
    "striped_cloth": [3, 4, 5, 6],
    "purple_cloth": [15, 37, 55, 95],
    "earphones": [16, 52, 62],
    "backlit": [20, 24, 44],
    "grey_floor": [28, 33, 45, 146],
    "beige_stone": [29],
    "fridge_tray": [42, 116, 117],
    "rice": [107, 122, 126],
    "orange_lid": [108, 110, 120, 127, 130, 139, 141],
    "tiled_wall": [31, 102, 149, 150, 151, 152, 156, 163],
    "green_door": [157, 160, 161],
    "white_wall": [155, 158],
    "green_cloth": [154, 162, 164],
}
N_EVAL = 22  # 110 / 5


def draw_eval(seed=0):
    rng = random.Random(seed)
    while True:
        names = sorted(OTHER)
        rng.shuffle(names)
        picked, n = [], 0
        for name in names:
            if n + len(OTHER[name]) <= N_EVAL:
                picked.append(name)
                n += len(OTHER[name])
        if n == N_EVAL:
            return set(picked)


def load():
    """{photo number: (scene, 'dev' | 'eval')}"""
    with open(ROOT / "data/split.csv") as f:
        return {int(r["photo"]): (r["scene"], r["split"]) for r in csv.DictReader(f)}


if __name__ == "__main__":
    ev = draw_eval()
    rows = [(p, s, "eval" if s in ev else "dev") for s, ps in {**EXPLORED, **OTHER}.items() for p in ps]
    photos = [r[0] for r in rows]
    on_disk = sorted(int(p.stem) for p in (ROOT / "data/images").glob("*.jpg"))
    assert sorted(photos) == on_disk, "every photo must be in exactly one scene"
    with open(ROOT / "data/split.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["photo", "scene", "split"])
        w.writerows(sorted(rows))
    print("dev", sum(r[2] == "dev" for r in rows), "eval", sum(r[2] == "eval" for r in rows))
    print("eval scenes:", sorted(ev))
