"""Scores comparing a predicted label image with the SAM label image."""
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


def edge_of(mask):
    return mask & ~(cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)


def boundary_f1(pred, true, tol):
    """Share of outline pixels that lie within `tol` px of the other outline."""
    if not pred.any() or not true.any():
        return 0.0
    ep, et = edge_of(pred), edge_of(true)
    to_true = cv2.distanceTransform((~et).astype(np.uint8), cv2.DIST_L2, 5)
    to_pred = cv2.distanceTransform((~ep).astype(np.uint8), cv2.DIST_L2, 5)
    p, r = (to_true[ep] <= tol).mean(), (to_pred[et] <= tol).mean()
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def score(pred, true):
    p, t = pred > 0, true > 0
    both = (p & t).sum()
    ps = [pred == k for k in np.unique(pred[p])]
    ts = [true == k for k in np.unique(true[t])]
    iou = np.array([[(a & b).sum() / (a | b).sum() for b in ts] for a in ps]).reshape(len(ps), len(ts))
    i, j = linear_sum_assignment(-iou)
    return dict(iou=both / (p | t).sum(), dice=2 * both / (p.sum() + t.sum()), precision=both / max(p.sum(), 1),
                recall=both / t.sum(), boundary_f1=boundary_f1(p, t, 5), eggs_true=len(ts), eggs_found=len(ps),
                eggs_matched=int((iou[i, j] >= 0.5).sum()))
