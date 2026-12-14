"""What a displacement field is worth on a case: the same scorer for every method.

Where Learn2Reg defines a label or field metric, it is computed the way the organisers' code does (MDL-UzL/L2R,
evaluation/): labels warped by nearest neighbour with background outside the moving image, and their SDlogJ. HD95 is
KonfAI's, computed here apart: between the two maps' contours. A landmark is carried as ITK's DisplacementFieldTransform carries it (linear, from
the voxels around it), where their code reads the field by a cubic B-spline.
"""
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import SimpleITK as sitk
from scipy import ndimage
from scipy.ndimage import find_objects

from fidopt import fields, store
from fidopt.corpus import Case



def warp(moving: sitk.Image, fixed: sitk.Image, field: sitk.Image, nearest: bool = False) -> sitk.Image:
    """``moving`` brought onto the fixed grid through the field."""
    transform = sitk.DisplacementFieldTransform(sitk.Cast(field, sitk.sitkVectorFloat64))
    interpolator = sitk.sitkNearestNeighbor if nearest else sitk.sitkLinear
    return sitk.Resample(moving, fixed, transform, interpolator, 0.0, moving.GetPixelID())


def warp_labels(moving_labels: sitk.Image, fixed: sitk.Image, field: sitk.Image) -> np.ndarray:
    """Nearest-neighbour warp of a label map, the Learn2Reg way: a voxel whose x + u(x) falls outside the moving image's
    voxel centres is background, as with the official ``map_coordinates(order=0, mode='constant')``. ITK alone takes
    the edge voxel up to half a voxel outside, which changes the labels that touch the image border."""
    warped = sitk.GetArrayFromImage(warp(moving_labels, fixed, field, nearest=True))
    u, n = sitk.GetArrayViewFromImage(field), field.GetDimension()
    grid = np.array(field.GetDirection()).reshape(n, n) @ np.diag(field.GetSpacing())
    ramps = np.ogrid[tuple(slice(0, s) for s in warped.shape)][::-1]  # i, j(, k): the index along each image axis
    # x + u(x) - moving origin, in mm
    moved = [field.GetOrigin()[c] - moving_labels.GetOrigin()[c] + sum(grid[c, a] * ramps[a] for a in range(n))
             + u[..., c] for c in range(n)]
    to_index = np.linalg.inv(np.array(moving_labels.GetDirection()).reshape(n, n) @ np.diag(moving_labels.GetSpacing()))
    for axis in range(n):
        index = sum(to_index[axis, c] * moved[c] for c in range(n))
        # 1e-6 voxel: a border voxel that does not move stays in, whatever the rounding of the world coordinates
        warped[(index < -1e-6) | (index > moving_labels.GetSize()[axis] - 1 + 1e-6)] = 0
    return warped

def to_voxels(field: sitk.Image) -> np.ndarray:
    """The inverse of ``fields.from_voxels``: [i, j, k, 3], voxels along the index axes."""
    n = field.GetDimension()
    to_index = np.linalg.inv(np.array(field.GetDirection()).reshape(n, n) @ np.diag(field.GetSpacing()))
    return np.transpose(sitk.GetArrayFromImage(field).astype(np.float64) @ to_index.T, (*reversed(range(n)), n))


def jacobian(field: sitk.Image) -> np.ndarray:
    """det(I + grad u) at every voxel. SimpleITK's filter differentiates the components along the index axes and
    ignores the direction cosines: the vectors are first rotated into the index axes (u' = D^T u) and the direction
    dropped."""
    direction = np.array(field.GetDirection()).reshape(field.GetDimension(), field.GetDimension())
    rotated = sitk.GetImageFromArray(sitk.GetArrayFromImage(field).astype(np.float64) @ direction, isVector=True)
    rotated.SetSpacing(field.GetSpacing())
    return sitk.GetArrayFromImage(sitk.DisplacementFieldJacobianDeterminant(rotated))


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


def hd95(a: np.ndarray, b: np.ndarray, spacing_zyx) -> float:
    """KonfAI's HD95 of two masks: each one's contour (its voxels with a face neighbour outside it, the mask padded by
    one), the distance from every contour voxel of one to the nearest of the other's, both ways; the larger 95th
    percentile."""
    def contour(mask: np.ndarray) -> np.ndarray:
        mask = np.pad(mask, 1)
        return mask & ~ndimage.binary_erosion(mask, ndimage.generate_binary_structure(mask.ndim, 1))

    ca, cb = contour(a), contour(b)
    return float(max(np.percentile(ndimage.distance_transform_edt(~cb, sampling=spacing_zyx)[ca], 95),
                     np.percentile(ndimage.distance_transform_edt(~ca, sampling=spacing_zyx)[cb], 95)))


def per_label(fixed: np.ndarray, warped: np.ndarray, spacing_zyx) -> dict[str, list[float]]:
    """{label: [Dice, HD95 in mm]} for every label present in both maps."""
    boxes = [{k + 1: box for k, box in enumerate(find_objects(m)) if box is not None} for m in (fixed, warped)]

    def one(label: int) -> list[float]:
        # inside the box that holds the label in both maps: the same values as on the whole volume, much sooner
        box = tuple(slice(min(p.start, q.start), max(p.stop, q.stop)) for p, q in zip(boxes[0][label], boxes[1][label]))
        a, b = fixed[box] == label, warped[box] == label
        distance = hd95(a, b, spacing_zyx)
        return [round(float(2.0 * (a & b).sum() / (a.sum() + b.sum())), 5), round(float(distance), 4)]

    labels = sorted(boxes[0].keys() & boxes[1].keys())
    with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:  # the distance transforms release the interpreter
        return {str(int(label)): values for label, values in zip(labels, pool.map(one, labels))}


def landmarks(path) -> np.ndarray:
    return np.loadtxt(path, delimiter=",", ndmin=2)


def target_registration_error(field: sitk.Image, fixed_points: np.ndarray, moving_points: np.ndarray) -> dict:
    """|x + u(x) - y| over the landmark pairs (x, y), in mm, u read at x by ITK's transform of the whole field."""
    transform = sitk.DisplacementFieldTransform(sitk.Cast(field, sitk.sitkVectorFloat64))
    rank = field.GetDimension()
    moved = np.array([transform.TransformPoint(p[:rank].tolist()) for p in fixed_points])
    after = np.linalg.norm(moved - moving_points[:, :rank], axis=1)
    return {"tre_before": float(np.linalg.norm(fixed_points - moving_points, axis=1).mean()), "tre": float(after.mean()),
            "tre_p95": float(np.percentile(after, 95)), "landmarks": len(after)}


def regularity(field: sitk.Image, fixed: sitk.Image, mask: sitk.Image | None) -> dict:
    """Folds over the whole field and inside the fixed image's body (its Otsu foreground: a fold in the air around the
    body, or past a CBCT's field of view, moves no anatomy). SDlogJ is exactly Learn2Reg's: the standard deviation of
    log(clip(det J + 3, 1e-9, 1e9)) with 2 voxels cropped on every side (the "+3" is theirs); sdlogj_mask is the same
    inside the fixed mask, what their masked tasks report."""
    determinant = jacobian(field)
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
    fixed_labels, moving_labels = store.read(fixed_path), store.read(moving_path)
    truth = sitk.GetArrayFromImage(fixed_labels)
    warped = warp_labels(moving_labels, fixed, field)
    row = {"labels": sorted(present(truth) & present(sitk.GetArrayViewFromImage(moving_labels)))}  # those both maps hold
    row["dice_before"] = overlap(truth, warp_labels(moving_labels, fixed, zero), row["labels"])
    row["dice"] = overlap(truth, warped, row["labels"])
    row["per_label"] = per_label(truth, warped, fixed.GetSpacing()[::-1])
    # HD95 over the labels the warp kept (the official code gives infinity to an emptied one: see labels_lost)
    distances = [v[1] for k, v in row["per_label"].items() if int(k) in row["labels"] and np.isfinite(v[1])]
    row["hd95"] = float(np.mean(distances)) if distances else float("nan")
    row["labels_lost"] = sum(str(k) not in row["per_label"] for k in row["labels"])
    return row


def score(case: Case, field: sitk.Image) -> dict:
    """The row of ``field`` on ``case``: every metric its ground truth allows."""
    fixed = store.read(case.fixed)
    row: dict = {"spacing": [round(s, 6) for s in fixed.GetSpacing()]}
    if case.landmarks:
        row.update(target_registration_error(field, *map(landmarks, case.landmarks)))
    zero = fields.zero(fixed) if case.labels or case.other_labels else None  # one for every label set: it is large
    if case.labels:
        row.update(label_metrics(*case.labels, fixed, field, zero))
    for name, pair in case.other_labels.items():  # shown, never ranked: the keys carry the set's name
        row.update({f"{key}_{name}": value for key, value in label_metrics(*pair, fixed, field, zero).items()})
    mask = store.read(case.fixed_mask) if case.fixed_mask else None
    row.update(regularity(field, fixed, mask))
    return row
