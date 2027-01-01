# Egg segmentation and tracking

Finds and outlines eggs in photos with classical image processing, scored against masks from SAM 2.1.

## Results

| | Photos | Mean IoU | Median IoU | Mean Dice | Right egg count |
|---|---|---|---|---|---|
| Development (leave-one-scene-out) | 88 | 0.929 | 0.974 | 0.955 | 87 |
| **Evaluation (scenes not used in development)** | 22 | **0.889** | 0.963 | 0.932 | 22 |
| Photos from other places (Open Images: nests, cartons, bowls) | 44 | 0.658 | 0.747 | 0.743 | 25 |

The evaluation photos were scored three times as the method grew: 0.851, 0.855 and 0.889. The last row shows the limit: on much more varied photos it often misses eggs, and the latest improvements did not help there. The report explains both.

![Photo, recovered shape and light, and a drawn 3D egg put back in its place](results/figures/solid.png)

In the [tracking video](https://drive.google.com/file/d/1nPdcrzjWS5-PUI9e_IsSu3EXSI_cSLU-/view?usp=sharing), both eggs keep their number from start to end, including while a hand carries one past the other.

The report is [report/report.pdf](report/report.pdf) and the full list of trials is in [report/experiment_log.md](report/experiment_log.md).

## Setup

Python 3.10 or newer.

```
pip install -r requirements.txt
```

The photos and SAM masks are already in `data/`, so a GPU is only useful for re-running Task 1.

For Task 4, download the video first:

```
pip install yt-dlp
python -m yt_dlp -f "bv*[height<=720][ext=mp4]" -o "data/video/egg_spin.mp4" "https://www.youtube.com/watch?v=Y4JyV94y2_A"
```

To check the tracking against SAM 2.1 (needs a GPU), run `src/sam_video.py`, then `src/evaluate_tracking.py`.

## Run

```
python src/split.py          # scene-level 4:1 split      -> data/split.csv
python src/sam_masks.py      # Task 1: SAM masks          -> data/sam_masks/
python src/trials.py         # Task 2: all dev trials     -> results/trials.csv
python src/trials_grow.py    # Task 2: shadow step        -> results/trials_grow.csv
python src/trials_3d.py      # Task 2: 3D egg, extra photos -> results/trials_3d.csv, data/*_weights.json
python src/evaluate.py       # Task 3: score eval photos  -> results/eval_per_photo.csv
python src/evaluate.py dev   #         and dev photos     -> results/dev_per_photo.csv
python src/evaluate.py blind # Task 3: photos from other places -> results/blind_per_photo.csv
python src/trials_check.py   # is it an egg at all?       -> results/trials_check.csv, data/check_weights.json
python src/trials_check.py test #  on unseen photos      -> results/check_test.csv
python src/trials_shadow.py  # Task 2: earlier shadow fix (discarded) -> results/trials_shadow.csv
python src/check_masks.py    # Task 1: same masks from a larger SAM -> results/sam_check.csv
python src/track.py          # Task 4: video tracking     -> results/egg_tracking.mp4
python src/figures.py        # report figures             -> results/figures/
```

## Demo page

```
python src/demo.py
```

Then open http://127.0.0.1:8000. Pick one of the 22 evaluation photos or the 44 from other places, or add your own, and step through what the method does. At the end the egg is lifted out of the photo in 3D: drag it to turn it, drag the sun to move the light. It needs no extra packages and runs only on your computer. If the best shape does not look like an egg, the page says so; a golf ball can still fool it.

![The demo page](results/figures/demo.jpg)

## How the method works

1. **Search:** from a grid of centres, dynamic programming finds the closed outline with the most edge under it.
2. **Fit:** each outline becomes an ellipse, which is nudged onto the strongest edges.
3. **Choose:** nine measurements go into a small logistic regression that keeps the real eggs. Three of them place a 3D egg on the shape and ask whether one light can explain its brightness; a shape cut off at a shadow fails at its rim.
4. **Grow:** if the chosen ellipse looks like only the lit part of a shaded egg, a second small logistic regression (fifteen measurements) swaps it for a larger one.
5. **Clean:** GrabCut corrects the edge of each egg inside a thin band.
6. **Check** (only for photos that may not contain an egg, `find_eggs`): steps 1 to 5 always give a best guess, so a last logistic regression on 22 measurements refuses results that are not eggs. On unseen photos without eggs, false eggs fell from 39 % to 10 % of everyday photos and from 69 % to 24 % of look-alikes such as balls and fruit. All 21 eggs found on the evaluation photos pass.

The code is in `src/eggseg.py`. `src/egg3d.py` then rebuilds each egg as a solid: blunt and pointed end, light direction, shell colour without the light, centre of mass.

`python -m pytest tests` checks both on made-up eggs with a known shape and light.

## Dataset

[egg v1 on Roboflow](https://universe.roboflow.com/fire-bf7qe/egg-vzhtr), CC BY 4.0, 110 photos. Files were renamed to the photo number.

`data/extra/` holds 125 photos from [Open Images](https://storage.googleapis.com/openimages/web/index.html), CC BY 2.0, shrunk to 640 px. Author and source of each are in `data/extra/photos.csv`. 81 are used for training and 44 only for testing. `data/no_egg_photos.csv` lists 1200 photos without eggs (COCO photos checked by LVIS, and look-alikes from Open Images); they are downloaded when needed.
