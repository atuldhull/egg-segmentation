"""Checks with made-up eggs, where the right answer is known.   python -m pytest tests"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import egg3d
import eggseg as eg
import metrics
import split
import trials_3d


def fake_photo(shape, light, ambient=0.35, size=(360, 480), noise=2):
    """A white egg under one light on a dark, slightly noisy table."""
    inside, n = egg3d.facing(np.array(shape, float), size)
    light = np.array(light, float) / np.linalg.norm(light)
    shade = ambient + (1 - ambient) * np.clip(n @ light, 0, None)
    photo = np.full((*size, 3), 70.0)
    photo[inside] = 255 * (0.8 * shade[inside][:, None]) ** (1 / 2.2)
    photo += np.random.default_rng(0).normal(0, noise, photo.shape)
    return np.clip(photo, 0, 255).astype(np.uint8), inside, light


SHAPE = [230, 170, 0.5, 190, 140, 8]  # cx, cy, angle, length, width, w


def test_finds_the_egg():
    photo, inside, _ = fake_photo(SHAPE, [0.5, -0.5, 0.7])
    label, prob = eg.segment(photo)
    assert label.max() == 1 and metrics.score(label, inside.astype(np.uint8))["iou"] > 0.95


def test_same_answer_twice():
    photo, *_ = fake_photo(SHAPE, [0.5, -0.5, 0.7])
    out = []
    for _ in range(2):
        cv2.setRNGSeed(0)
        out.append(eg.segment(photo)[0])
    assert (out[0] == out[1]).all()


def test_empty_photo():
    photo = np.full((300, 400, 3), 120, np.uint8)
    label, prob = eg.segment(photo)
    assert label.max() == 0 and prob == []
    assert eg.find_eggs(photo).max() == 0


def test_egg_check():
    egg = trials_3d.read(148)[0]
    assert len(np.unique(eg.find_eggs(egg))) == 4  # three eggs and the background
    window = np.full((360, 480, 3), 60, np.uint8)
    cv2.rectangle(window, (150, 90), (330, 270), (250, 250, 250), -1)
    assert eg.segment(window)[0].max() == 1        # the best guess is always given
    assert eg.find_eggs(window).max() == 0         # and refused here


@pytest.mark.parametrize("light", [[0.7, 0, 0.7], [-0.6, -0.5, 0.6], [0.2, 0.8, 0.5]])
def test_light_direction(light):
    photo, inside, light = fake_photo(SHAPE, light)
    found = egg3d.reconstruct(photo, inside)["light"]
    assert np.degrees(np.arccos(np.clip(found @ light, -1, 1))) < 12


def test_shape_and_hidden_part():
    _, inside, _ = fake_photo(SHAPE, [0, 0, 1])
    covered = inside.copy()
    covered[:, 255:285] = False  # something lies across the egg
    for mask in (inside, covered):
        shape = egg3d.fit_shape(mask)
        whole = egg3d.facing(shape, mask.shape)[0]
        assert (whole & inside).sum() / (whole | inside).sum() > 0.96
        assert abs(shape[3] / 190 - 1) < 0.04 and abs(shape[4] / 140 - 1) < 0.04


def test_centre_of_mass():
    assert egg3d.solid([0, 0, 0, 100, 70, 0])[0] == pytest.approx(0.5, abs=1e-6)  # symmetric egg: in the middle
    assert egg3d.solid([0, 0, 0, 100, 70, 8])[0] < 0.5                            # else nearer the blunt end


def test_no_leaks_between_photo_sets():
    sides = {}
    for scene, side in split.load().values():
        assert sides.setdefault(scene, side) == side
    assert not set(trials_3d.extra_photos("train")) & set(trials_3d.extra_photos("blind"))
