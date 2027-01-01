# Experiment log

All numbers are on the 88 development photos against the checked SAM masks (`python src/trials.py`, then `trials_shadow.py` and `trials_grow.py`).
"Count" is the number of photos where the right number of eggs was found.
Trials that learn weights (T6 onwards) are scored leave-one-scene-out: a scene is never scored with weights fitted on it.
Eval photos were scored three times: after T11 (mean IoU 0.851), T17 (0.855) and T20 (0.889). T13 to T20 were made because the first eval run showed shadow failures, but they were designed and chosen on development photos only.

| Trial | What changed | Mean IoU | Median IoU | IoU >= 0.8 | Boundary F1 | Count | Decision |
|---|---|---|---|---|---|---|---|
| T1 | Whiteness (L - 1.5 x chroma), Otsu, open/close 7 px, keep round blobs | 0.410 | 0.295 | 21 | 0.330 | 67 | Discard |
| T2 | T1 + distance-transform watershed (seeds above 65 % of the peak) | 0.381 | 0.315 | 13 | 0.297 | 50 | Discard |
| T3 | T2 + GrabCut, 3 iterations | 0.405 | 0.324 | 17 | 0.388 | 50 | Discard |
| T4 | Closed-outline search from a 12 px grid of centres, 64 angles | 0.589 | 0.672 | 42 | 0.580 | 40 | Keep the search, not its score |
| T5 | Ellipse fitted to each outline, 14 rounds x 14 random nudges, hand-made score | 0.785 | 0.937 | 63 | 0.724 | 65 | Keep the ellipses |
| T6 | Choose with logistic regression on 12 cues | 0.863 | 0.945 | 73 | 0.765 | 87 | Replaced by T7 |
| T7 | Same with only 6 cues | 0.864 | 0.945 | 73 | 0.763 | 87 | Keep |
| T8 | T7 without the shading cue | 0.828 | 0.947 | 70 | 0.752 | 85 | Discard |
| T9 | T7, but ridge regression predicting the IoU | 0.780 | 0.944 | 60 | 0.724 | 76 | Discard |
| T10 | T7 + snap to the best path within 14 % of the ellipse | 0.869 | 0.951 | 74 | 0.788 | 87 | Discard |
| T11 | T7 + GrabCut inside a thin band round each ellipse | 0.891 | 0.971 | 75 | 0.838 | 87 | Keep (first eval run) |
| T12 | T11 + opening to remove spikes | 0.891 | 0.971 | 75 | 0.844 | 87 | Discard |
| T13 | T11 + grow step with fixed rules (added part has the same hue, is smooth, not brighter) | 0.876 | 0.966 | 73 | 0.823 | 87 | Discard |
| T14 | T11 + grow step decided by a second logistic regression, limit 0.8 | 0.896 | 0.975 | 76 | 0.847 | 87 | Discard |
| T15 | T11, chooser also trained on photos with a made-up shadow | 0.871 | 0.975 | 74 | 0.831 | 86 | Discard |
| T16 | T11 + new grow step (nine measurements), trained on real photos only | 0.894 | 0.971 | 76 | 0.845 | 87 | Discard |
| T17 | T16 trained on real + shadowed photos, limit 0.7 | 0.901 | 0.975 | 78 | 0.854 | 87 | Keep |
| T18 | T17 + 3D egg under one light: three measurements in both steps | 0.916 | 0.975 | 81 | 0.867 | 87 | Keep |
| T19 | T18 + 81 training photos from Open Images | 0.929 | 0.974 | 82 | 0.880 | 87 | Keep |
| T20 | T19 + a second egg may differ more in size and colour | 0.929 | 0.974 | 82 | 0.880 | 87 | **Final** |

## Why each one was tried, and what it taught

- **T1** Eggs are white, so this is the natural start. It works on dark or colourful backgrounds and fails on white paper, bag, ash and steel, where the background is as white as the egg.
- **T2** T1 joins touching eggs into one blob, so watershed should split them. It did, but it also cut single eggs with shadows into pieces. Count fell from 67 to 50.
- **T3** GrabCut should repair rough edges. Edges improved (boundary F1 0.297 to 0.388), but it cannot recover an egg T1 never found. Lesson: finding the egg is the problem, not the edge.
- **T4** Stop using colour. Around each centre, look for the closed path with the most edge under it (polar dynamic programming). It finds eggs on white backgrounds and separates touching eggs, but it also likes round shapes in texture.
- **T5** Eggs are close to ellipses. An ellipse bridges shaded sides where the edge fades. Median IoU jumped to 0.937. The remaining errors were mostly a wrong ellipse being chosen.
- **T6** A correct ellipse was usually already among the candidates, so the choice needed work. Weights for 12 simple measurements are learned instead of guessed.
- **T7** Same result with half the cues, so the simpler version is kept.
- **T8** Ablation: is "an egg is a smooth curved surface" a useful idea? Yes, removing it costs 0.036 IoU.
- **T9** Predicting overlap directly looked more principled than yes/no, but the scores of good and nearly good ellipses came out too close together.
- **T10** Real eggs are not perfect ellipses, so let the outline bend. Small gain (+0.005).
- **T11** GrabCut again, now starting from a good shape. Larger gain (+0.027), and it also cuts away leaves in front of the egg.
- **T12** Removes spikes on foil and ash. Boundary F1 rises by 0.006 and IoU does not change, so the extra step is not worth it.

- **T13** Run after the eval result, which showed that a shadow line across the egg is the main failure. The same fault exists on development photos 18, 28, 103, 142 and 153, so the idea was tested there only. If the chosen shape lies inside a larger candidate, the larger one may be the whole egg. Fixed rules swallowed plain background too often.
- **T14** The same idea with nine measurements and learned weights. At limit 0.8 it repaired 18, 133, 142 and 153 and broke 32. The gain of 0.005 is the best of five limits tried on the same photos, so it may be luck, and it needs a second model. Not adopted, and the eval photos were not scored again.

- **T15** Few development eggs have a sharp shadow across them, too few to learn from. So every development photo got three copies with a made-up shadow line across an egg (264 copies). The SAM mask stays valid because the egg does not move. Training the chooser on them helps on shadowed copies (0.712 to 0.763) but hurts on real photos (0.891 to 0.871): one set of weights cannot serve both.
- **T16** So the chooser stays as it is and a second step asks one question: is a larger ellipse around this one the whole egg? Trained on real photos only, it rarely dares to act.
- **T17** The same step trained with the shadowed copies. Better than T11 at every limit tried (see below). On real photos it repairs 153, 28, 142, 18, 103, 121 and 133, and makes 132 slightly worse.

| T17 limit | Real photos | Shadowed copies |
|---|---|---|
| T11 (no grow step) | 0.891 | 0.712 |
| 0.5 | 0.892 | 0.761 |
| 0.6 | 0.898 | 0.757 |
| **0.7** | **0.901** | 0.753 |
| 0.8 | 0.899 | 0.739 |
| 0.9 | 0.895 | 0.727 |

### Explored on the way to T17 (scratch runs, scored on ellipses before GrabCut unless noted)

These were run to pick a direction. With so many options compared on the same 88 photos, the best numbers are slightly lucky.

| What | Real | Shadowed copies | Outcome |
|---|---|---|---|
| Chooser T7 for comparison | 0.867 | 0.693 | |
| 23 measurements instead of 6, real photos only | 0.858 | 0.697 | No gain |
| 23 measurements, with shadows | 0.828 | 0.763 | Loses on real photos |
| Random forest, 23 measurements, with shadows | 0.791 | 0.738 | Loses on real photos |
| Extra trees, 23 measurements, with shadows | 0.823 | 0.755 | Loses on real photos |
| Gradient boosting, 23 measurements, with shadows | 0.808 | 0.749 | Loses on real photos |
| Gradient boosting, 23 measurements, real photos only | 0.806 | 0.681 | Overfits |
| Average of T7 and gradient boosting | 0.865 | 0.737 | Real photos do not improve |
| Grow step with 52 measurements, limit 0.8 (with GrabCut) | 0.892 | 0.758 | Works, too complicated |
| Grow step with 6 to 10 measurements, seven lists and five limits (with GrabCut) | 0.870 to 0.895 | 0.708 to 0.756 | The best list is T17 |

### Tried after T17, none adopted

Scratch runs on development photos only, scored at 256 px with two shadowed copies and one cluttered copy per photo, limit 0.7. That is why T17 reads 0.895 here and 0.901 above. The eval photos were not scored again.

| What | Why | Real | Shadowed | Cluttered |
|---|---|---|---|---|
| T17 for comparison | | **0.895** | 0.748 | 0.809 |
| Grow step also trained with made-up cables and scraps touching the egg | On eval photos 16 and 52 it took in a cable | 0.892 | 0.741 | 0.809 |
| Second search on shadow-free versions of the photo (roughness and relative colour), offered to the grow step | No good ellipse was found for eval photos 3 and 122 | 0.886 | 0.741 | 0.810 |
| Both together | | 0.886 | 0.745 | 0.809 |
| Both + opposite-edge measurement | For half-hidden eggs: an egg is nearly symmetric about its centre, so a visible edge point vouches for the hidden one opposite | 0.879 | 0.743 | 0.803 |
| Second search offered to the chooser as well, with clutter training | | 0.842 | 0.695 | 0.789 |
| The same + opposite-edge measurement in both steps | | 0.842 | 0.700 | 0.771 |
| Seven other GrabCut settings (tighter band, spike removal) | Edges sometimes leak into foil or ash | 0.890 to 0.896 | 0.743 to 0.749 | 0.806 to 0.812 |

**What this taught.** The second search does find better shapes: the best ellipse available rises from 0.921 to 0.933 on real photos and from 0.902 to 0.922 on shadowed ones (first copy). But every extra shape is also another chance to choose wrongly, and that costs more than it gains. In 8 of 88 photos (10, 12, 41, 117, 119, 123, 125, 135) the chosen ellipse is below 0.7 although a better one was available. The choice is the limit now, and it would need more labelled photos rather than more candidates.

T13 and T14 are in `src/trials_shadow.py`, T15 to T17 in `src/trials_grow.py`. GrabCut starts from random clusters, so the boundary F1 of a trial can move by about 0.003 between runs.

## T18 to T20: a 3D egg under one light, and photos from other places

**Idea.** A shadow line looks like an edge only in 2D. At a real edge the egg's surface turns away from the camera, at a shadow line it does not. So place a 3D egg on every candidate, solve for the light that best explains its brightness, and measure how well that works.

First runs, development photos only, scored at 256 px (which is why T17 reads 0.895). "Shadowed" is one shadowed copy per photo. Measurements: A = error with soft light of first order, B = second order, C = error with one light, D = 90th percentile of B, E = rim against middle, F = how one-sided the light is.

| Measurements added | In the chooser: real / shadowed | In the grow step | In both |
|---|---|---|---|
| None (T17) | 0.895 / 0.758 | | |
| A | 0.884 / 0.747 | 0.895 / 0.759 | 0.886 / 0.748 |
| B | 0.887 / 0.732 | 0.895 / 0.756 | 0.887 / 0.733 |
| C | 0.882 / 0.721 | 0.895 / 0.756 | 0.889 / 0.721 |
| B, E | 0.902 / 0.752 | 0.899 / 0.772 | 0.906 / 0.762 |
| C, F | 0.897 / 0.753 | 0.895 / 0.768 | 0.896 / 0.767 |
| All six | 0.908 / 0.779 | 0.898 / 0.775 | 0.908 / 0.795 |

The error alone (A, B, C) makes the choice worse. E and F bring the gain: without E the shadowed copies fall back to 0.759, without F to 0.756; leaving out any other one changes little (0.792 to 0.816). Other settings of the grow step with all six (strength 0.03 or 0.3, limits 0.5 to 0.8) give 0.902 to 0.909 on real and 0.783 to 0.812 on shadowed photos.

Then with training photos from other places (84 at this point, five-fold):

| Method | Trained on | Dev | Dev shadowed | Other places | Other places shadowed |
|---|---|---|---|---|---|
| T17 | dev | 0.895 | 0.758 | 0.724 | 0.585 |
| E, F | dev | 0.920 | 0.830 | 0.760 | 0.629 |
| C, E, F | dev | 0.910 | 0.816 | 0.752 | 0.615 |
| All six | dev | 0.908 | 0.795 | 0.754 | 0.623 |
| T17 | dev + other places | 0.899 | 0.754 | 0.717 | 0.604 |
| E, F | dev + other places | 0.922 | 0.844 | 0.753 | 0.641 |
| **C, E, F** | dev + other places | **0.931** | 0.849 | 0.753 | 0.641 |
| All six | dev + other places | 0.926 | 0.858 | 0.756 | 0.654 |

C, E, F was chosen: best on development photos and simpler than all six. Eight rules for accepting a second egg were compared next. Allowing more difference in size (0.45 to 2.2 times) and colour raised photos with several eggs from 0.615 to 0.661 and changed the rest by 0.002 or less. A lower probability limit found more eggs but hurt photos with one egg, so it stays at 0.6.

**Where the extra photos come from.** LVIS was tried first and dropped, because nearly all of its egg photos show fried eggs or sandwiches. Open Images has more whole eggs. Kept were photos with at most six boxed eggs, all whole, the largest covering at least 3 % of the photo; this was decided by looking at the photos, before any scoring. Three training photos by photographers who also appear in the blind part were removed, and one that shows the same egg as a blind photo.

**Blind test (44 photos, method frozen, scored once).** T20 0.658, T17 0.676: no gain (95 % range of the difference -0.063 to 0.026). One egg: 0.669 against 0.750. Several eggs: 0.652 against 0.638. So the gain on 81 training photos in cross-validation (0.729 to 0.791) did not repeat on new ones. Nothing was changed after this.

**Photos without an egg (200 from LVIS, checked by people).** Best "egg" at least 50 % sure in 34 % of them, at least 70 % in 20 %, at least 90 % in 8 %. Steps 1 to 5 always give a best guess, so something is drawn on every photo.

**T21: is it an egg at all? Keep, as an extra step for photos that may not contain an egg.** The worst of those 200 photos showed ragged outlines, pure white windows and screens, and black hats, which the nine measurements do not describe. So 13 more are taken from the finished egg (roundness, colour, clipping, fine texture and so on), and a separate logistic regression decides. Trained on the results on the 88 development and 81 extra photos (with shadowed copies), 500 new photos without eggs and 172 photos of look-alikes (balls, fruit, bulbs, bowls). Ten-fold, whole scenes together:

| | Limit | Everyday photos with a false egg | Look-alikes with a false egg | Development eggs kept | Other eggs kept | Wrong shapes on egg photos removed |
|---|---|---|---|---|---|---|
| T20, no check | 0.5 | 37 % | 67 % | 97 % | 95 % | 35 % |
| 22 measurements | 0.3 | 7 % | 29 % | 97 % | 90 % | 61 % |
| **22 measurements and their pairs** | **0.3** | **6 %** | **21 %** | **97 %** | **85 %** | **68 %** |

Also tried: three more measurements (strong lines inside, marks on the shell, distance from the brown egg colours) changed nothing; a random forest and boosted trees were no better. All limits are in `results/trials_check.csv`.

Test on photos never used before, run once (`results/check_test.csv`): false eggs in 10 % of 319 everyday photos (39 % before) and 24 % of 209 look-alikes (69 % before). Correctly found eggs that pass: 21 of 21 on the evaluation photos, 58 of 69 on the 44 photos from other places. All 6 wrong shapes there were refused. The scores of T1 to T20 do not use this check, because every photo of the assignment contains an egg.

T18 to T20 are in `src/trials_3d.py`. The final weights are trained on all development and extra training photos; the weights used up to T17 are in `data/early/`.

## Speed test

Number of ellipses polished per photo: 60, 120 or 400. The best candidate for the hardest egg was equally good (mean IoU 0.911, 0.910, 0.910), so 60 is used.

## Exploration before this log

Rough versions of T1, T3, T4 and T5 were first tried on 11 photos, then on 45 more, to choose a direction. All of those scenes were fixed to the development side before the eval scenes were drawn. All 110 photos had been looked at as thumbnails before the split was made.

## Video tracking log

| Step | What changed | Frames marked "hidden" (left egg / right egg) | Decision |
|---|---|---|---|
| V1 | Photo method on every frame (probability >= 0.9), Hungarian matching, follow the nearest patch of egg colour | about 156 / 74 (fade-out counted for 12 frames longer) | Numbers correct, but the egg in the hand is often lost |
| V2 | Search distance grows with time lost, pieces between fingers are joined, patch must touch skin, wide colour range | 108 / 70 | Discard: latched on to the jeans at 29 s and missed clearly visible eggs |
| V3 | Tighter colour range measured from the video (blue-yellow within 2.5) | 159 / 78 | Discard alone: a dark gap between finger and egg broke the skin test |
| V4 | V3 + wider skin margin + ignore pixels that look like the empty scene | 66 / 27 | Keep |
| V5 | V4 + large patches do not need skin next to them | 34 / 24 | **Final** (34 / 25 with the T20 detections) |
