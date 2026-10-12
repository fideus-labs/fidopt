"""What a displacement field is worth on a case: the same scorer for every method.

Where Learn2Reg defines a metric, it is computed the way the organisers' code does (MDL-UzL/L2R, evaluation/), so that
a row here and a row of their boards are the same measurement: labels warped by nearest neighbour with background
outside the moving image, the DeepMind surface distances for HD95, the displacement interpolated at a landmark by a
cubic B-spline, and their SDlogJ.
"""
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import find_objects, map_coordinates
from surface_distance import metrics as surface

from . import fields
from .corpus import Case


def overlap(fixed: np.ndarray, warped: np.ndarray, labels: list[int]) -> float:
    """Mean Dice over ``labels``, the labels the fixed and the unwarped moving map both hold: Learn2Reg's rule. A label
    the warp emptied counts 0; averaging only over the labels still there would reward a field that loses structures."""
    if not labels:
        return float("nan")
    size = max(int(fixed.max()), int(warped.max())) + 1  # one pass over the volume for all the labels
    a, b = np.bincount(fixed.ravel(), minlength=size), np.bincount(warped.ravel(), minlength=size)
    both = np.bincount(fixed[fixed == warped], minlength=size)
    return float(np.mean([2.0 * both[k] / (a[k] + b[k]) for k in labels]))


def present(labels: np.ndarray) -> set[int]:
    """The labels a map holds, background left out."""
    return set(np.flatnonzero(np.bincount(labels.ravel())).tolist()) - {0}


def per_label(fixed: np.ndarray, warped: np.ndarray, spacing_zyx) -> dict[str, list[float]]:
    """{label: [Dice, HD95 in mm]} for every label present in both maps."""
    boxes = [{k + 1: box for k, box in enumerate(find_objects(m)) if box is not None} for m in (fixed, warped)]

    def one(label: int) -> list[float]:
        # inside the box that holds the label in both maps: the same values as on the whole volume, much sooner
        box = tuple(slice(min(p.start, q.start), max(p.stop, q.stop)) for p, q in zip(boxes[0][label], boxes[1][label]))
        a, b = fixed[box] == label, warped[box] == label
        distance = surface.compute_robust_hausdorff(surface.compute_surface_distances(a, b, spacing_zyx), 95)
        return [round(float(2.0 * (a & b).sum() / (a.sum() + b.sum())), 5), round(float(distance), 4)]

    labels = sorted(boxes[0].keys() & boxes[1].keys())
    with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:  # the distance transforms release the interpreter
        return {str(int(label)): values for label, values in zip(labels, pool.map(one, labels))}


def landmarks(path) -> np.ndarray:
    return np.loadtxt(path, delimiter=",", ndmin=2)


def target_registration_error(field: sitk.Image, fixed_points: np.ndarray, moving_points: np.ndarray) -> dict:
    """|x + u(x) - y| over the landmark pairs (x, y), in mm. u is interpolated at x by a cubic B-spline, 0 outside the
    field, as the official Learn2Reg code does; a landmark whose nearest voxel is outside the field is left out."""
    u = sitk.GetArrayFromImage(field).astype(np.float64)  # (z, y, x, 3), or (y, x, 2) in 2D
    index = np.array([field.TransformPhysicalPointToContinuousIndex(p.tolist()) for p in fixed_points])  # (x, y, z)
    inside = np.all((np.floor(index + 0.5) >= 0) & (np.floor(index + 0.5) < field.GetSize()), axis=1)
    moved = np.stack([map_coordinates(u[..., c], index[:, ::-1].T, order=3, mode="constant") for c in range(u.shape[-1])], 1)
    after = np.linalg.norm(fixed_points + moved - moving_points, axis=1)[inside]
    return {"tre_before": float(np.linalg.norm(fixed_points - moving_points, axis=1).mean()),
            "tre": float(after.mean()) if inside.any() else float("nan"),
            "tre_p95": float(np.percentile(after, 95)) if inside.any() else float("nan"),
            "landmarks": int(inside.sum())}


def regularity(field: sitk.Image, fixed: sitk.Image, mask: sitk.Image | None) -> dict:
    """Folds over the whole field and inside the fixed image's body (its Otsu foreground: a fold in the air around the
    body, or past a CBCT's field of view, moves no anatomy). SDlogJ is exactly Learn2Reg's: the standard deviation of
    log(clip(det J + 3, 1e-9, 1e9)) with 2 voxels cropped on every side (the "+3" is theirs); sdlogj_mask is the same
    inside the fixed mask, what their masked tasks report."""
    determinant = fields.jacobian(field)
    body = sitk.GetArrayFromImage(sitk.OtsuThreshold(sitk.Cast(fields.grey(fixed), sitk.sitkFloat32), 0, 1)) > 0
    core = (slice(2, -2) if min(determinant.shape) > 4 else slice(None),) * determinant.ndim
    log, inner = np.log(np.clip(determinant[core] + 3, 1e-9, 1e9)), body[core]
    out = {"folds": float((determinant <= 0).mean()),
           "folds_body": float((determinant[body] <= 0).mean()) if body.any() else float("nan"),
           "sdlogj": float(log.std()), "sdlogj_body": float(log[inner].std()) if inner.any() else float("nan")}
    if mask is not None:
        inside = sitk.GetArrayFromImage(mask)[core] > 0
        if inside.any():
            out["sdlogj_mask"] = float(log[inside].std())
    return out


def label_metrics(fixed_path, moving_path, fixed: sitk.Image, field: sitk.Image, zero: sitk.Image) -> dict:
    fixed_labels, moving_labels = sitk.ReadImage(str(fixed_path)), sitk.ReadImage(str(moving_path))
    truth = sitk.GetArrayFromImage(fixed_labels)
    warped = fields.warp_labels(moving_labels, fixed, field)
    row = {"labels": sorted(present(truth) & present(sitk.GetArrayViewFromImage(moving_labels)))}  # those both maps hold
    row["dice_before"] = overlap(truth, fields.warp_labels(moving_labels, fixed, zero), row["labels"])
    row["dice"] = overlap(truth, warped, row["labels"])
    row["per_label"] = per_label(truth, warped, fixed.GetSpacing()[::-1])
    # HD95 over the labels the warp kept (the official code gives infinity to an emptied one: see labels_lost)
    distances = [v[1] for k, v in row["per_label"].items() if int(k) in row["labels"] and np.isfinite(v[1])]
    row["hd95"] = float(np.mean(distances)) if distances else float("nan")
    row["labels_lost"] = sum(str(k) not in row["per_label"] for k in row["labels"])
    return row


def score(case: Case, field: sitk.Image) -> dict:
    """The row of ``field`` on ``case``: every metric its ground truth allows."""
    fixed = sitk.ReadImage(str(case.fixed))
    row: dict = {"spacing": [round(s, 6) for s in fixed.GetSpacing()]}
    if case.landmarks:
        row.update(target_registration_error(field, *map(landmarks, case.landmarks)))
    zero = fields.zero(fixed) if case.labels or case.other_labels else None  # one for every label set: it is large
    if case.labels:
        row.update(label_metrics(*case.labels, fixed, field, zero))
    for name, pair in case.other_labels.items():  # shown, never ranked: the keys carry the set's name
        row.update({f"{key}_{name}": value for key, value in label_metrics(*pair, fixed, field, zero).items()})
    mask = sitk.ReadImage(str(case.fixed_mask)) if case.fixed_mask else None
    row.update(regularity(field, fixed, mask))
    return row
