# Egg segmentation and tracking

Finds and outlines eggs in photos with classical image processing, scored against masks from SAM 2.1.

## Results

| | Photos | Mean IoU | Median IoU | Mean Dice | Right egg count |
|---|---|---|---|---|---|
| Development (leave-one-scene-out) | 88 | 0.901 | 0.975 | 0.930 | 87 |
| **Evaluation (scenes not used in development)** | 22 | **0.855** | 0.932 | 0.905 | 22 |

The evaluation photos were scored twice: 0.851 before the shadow step was added and 0.855 after it. The report explains why.

In the video, both eggs keep their number from start to end, including while a hand carries one past the other.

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
python src/trials_grow.py    # Task 2: shadow step        -> results/trials_grow.csv, data/grow_weights.json
python src/evaluate.py       # Task 3: score eval photos  -> results/eval_per_photo.csv
python src/evaluate.py dev   #         and dev photos     -> results/dev_per_photo.csv
python src/trials_shadow.py  # Task 2: earlier shadow fix (discarded) -> results/trials_shadow.csv
python src/check_masks.py    # Task 1: same masks from a larger SAM -> results/sam_check.csv
python src/track.py          # Task 4: video tracking     -> results/egg_tracking.mp4
python src/figures.py        # report figures             -> results/figures/
```

## How the method works

1. **Search:** from a grid of centres, dynamic programming finds the closed outline with the most edge under it.
2. **Fit:** each outline becomes an ellipse, which is nudged onto the strongest edges.
3. **Choose:** six measurements (weak side, weakest part, texture inside, shading error, size, inside brighter) go into a small logistic regression that keeps the real eggs.
4. **Grow:** if the chosen ellipse looks like only the lit part of a shaded egg, a second small logistic regression (nine measurements) swaps it for a larger one.
5. **Clean:** GrabCut corrects the edge of each egg inside a thin band.

The code is in `src/eggseg.py`.

## Dataset

[egg v1 on Roboflow](https://universe.roboflow.com/fire-bf7qe/egg-vzhtr), CC BY 4.0, 110 photos. Files were renamed to the photo number.
