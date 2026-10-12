"""Does a method's field follow the benchmark's convention? A synthetic pair with a known answer.

A smooth random volume gets an oblique, axis-permuted direction, anisotropic spacing and an arbitrary origin; the moving
image is that volume shifted by a known world translation t, so the fixed point x sits at x + t in the moving image and
the method must return u = t: (a) with the moving image on the fixed grid, (b) with it on an axis-aligned 1 mm grid.
The same field read with a wrong convention (sign, component order, RAS axes, direction, spacing) must miss t.
A mask of ones is given as the fixed mask, for the methods that need one. A method whose method.json names 2D in
``"dimensions"`` is checked on a 2D pair too: a colour image, three 8-bit components a pixel as photographs come, so
that its adapter's conversion to one value a pixel runs as well.

A network trained on anatomy has no reason to register that volume: its proof is ``check_on``, the real scorer on a case
of the corpus, where only the field as written may beat the zero field.
"""
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation

from . import fields, score
from .corpus import cases
from .run import command, method_info, register

SHIFT = np.array([5.0, -3.0, 1.5])  # mm; distinct components, so that a swapped order shows


def pair(dimension: int = 3) -> tuple[sitk.Image, dict[str, sitk.Image], np.ndarray]:
    volume = gaussian_filter(np.random.default_rng(0).standard_normal((48, 56, 64) if dimension == 3 else (112, 128)), 2)
    # non-negative, 0 outside: a centre-of-mass initialisation means nothing on a zero-mean volume
    volume = volume - volume.min()
    if dimension == 3:
        fixed = sitk.GetImageFromArray((volume * 1000).astype(np.float32))
        fixed.SetSpacing((0.7, 1.1, 2.5))
        direction = Rotation.from_rotvec(np.deg2rad(30) * np.array([1, 2, 3]) / np.sqrt(14)).as_matrix() @ np.eye(3)[[1, 2, 0]]
    else:  # a colour image, on the 3D grid's finest and coarsest spacings, its index axes turned past a half turn
        grey = volume / volume.max() * 255
        fixed = sitk.GetImageFromArray(np.stack([grey, 0.8 * grey, 0.5 * grey], -1).astype(np.uint8), isVector=True)
        fixed.SetSpacing((0.7, 2.5))
        direction = Rotation.from_rotvec([0, 0, np.deg2rad(215)]).as_matrix()[:2, :2]
    fixed.SetDirection(direction.ravel().tolist())
    fixed.SetOrigin((-40.0, 25.0, 10.0)[:dimension])
    moving = sitk.Resample(fixed, fixed, sitk.TranslationTransform(dimension, (-SHIFT[:dimension]).tolist()), sitk.sitkLinear, 0.0)
    corners = np.array([fixed.TransformIndexToPhysicalPoint([int(c) for c in np.array(fixed.GetSize()) * b - b])
                        for b in np.ndindex(*(2,) * dimension)])
    other = sitk.Resample(moving, [int(n) for n in np.ceil(np.ptp(corners, 0)) + 1], sitk.Transform(), sitk.sitkLinear,
                          corners.min(0).tolist(), (1.0,) * dimension, np.eye(dimension).ravel().tolist(), 0.0)
    return fixed, {"same grid": moving, "other grid": other}, direction


def check(method: str, gpu: str = "", dimension: int | None = None) -> bool:
    if dimension is None:  # every dimension the method takes
        return all([check(method, gpu, d) for d in method_info(method).get("dimensions", [3])])
    fixed, movings, direction = pair(dimension)
    shift = SHIFT[:dimension]
    mask = sitk.Image(fixed.GetSize(), sitk.sitkUInt8) + 1
    mask.CopyInformation(fixed)
    arguments, extra = command(method)
    environment = {**os.environ, **extra, "CUDA_VISIBLE_DEVICES": gpu}
    passed = True
    with tempfile.TemporaryDirectory(dir=os.environ.get("IMBENCH_WORK")) as tmp:
        sitk.WriteImage(fixed, f"{tmp}/fixed.nii.gz")
        sitk.WriteImage(mask, f"{tmp}/mask.nii.gz")
        for name, moving in movings.items():
            sitk.WriteImage(moving, f"{tmp}/moving.nii.gz")
            subprocess.run([*arguments, f"{tmp}/fixed.nii.gz", f"{tmp}/moving.nii.gz", tmp, "mr", "mr",
                            f"{tmp}/mask.nii.gz", ""], check=True, stdout=subprocess.DEVNULL, env=environment)
            field = sitk.ReadImage(f"{tmp}/DVF.nii.gz")
            assert field.GetSize() == fixed.GetSize() and field.GetNumberOfComponentsPerPixel() == dimension
            assert field.GetPixelID() == sitk.sitkVectorFloat32, field.GetPixelIDTypeAsString()
            assert np.allclose(field.GetDirection(), fixed.GetDirection(), atol=1e-5), "direction"
            assert np.allclose(field.GetOrigin(), fixed.GetOrigin(), atol=1e-3), "origin"
            u = np.median(sitk.GetArrayFromImage(field)[(slice(12, -12),) * dimension].reshape(-1, dimension), axis=0)
            spacing = np.array(fixed.GetSpacing())
            voxels = np.linalg.inv(direction) @ u / spacing  # the voxel displacement behind u
            readings = {"as written": u, "negated": -u, "components reversed": u[::-1], "RAS axes": u * [-1, -1, 1][:dimension],
                        "direction ignored": spacing * voxels, "spacing reversed": direction @ (spacing[::-1] * voxels),
                        "spacing ignored": direction @ voxels}
            errors = {k: float(np.linalg.norm(r - shift)) for k, r in readings.items()}
            print(f"{method}, {dimension}D, {name}: median u = {u.round(2)} for t = {shift}; error in mm "
                  + ", ".join(f"{k} {e:.2f}" for k, e in errors.items()))
            passed &= errors["as written"] < 1.0 and min(e for k, e in errors.items() if k != "as written") > 2.5
            os.remove(f"{tmp}/DVF.nii.gz")
    print("OK" if passed else "FAILED")
    return passed


def check_on(method: str, dataset: str, name: str, gpu: str = "") -> bool:
    """The method's field on a case of the corpus, scored as written and under wrong readings of it: the field as
    written must score best, and better than no registration (label Dice, or the landmark error without labels)."""
    case = cases(dataset, [name])[0]
    fixed = sitk.ReadImage(str(case.fixed))
    with tempfile.TemporaryDirectory(dir=os.environ.get("IMBENCH_WORK")) as tmp:
        os.mkdir(f"{tmp}/out")
        cost, field = register(method, case, Path(tmp) / "out", gpu or "cpu", 3600)
    if field is None:
        print(f"{method} gave no field: {cost['error']}")
        return False
    u = sitk.GetArrayFromImage(field)
    readings = {"as written": u, "negated": -u, "components reversed": u[..., ::-1], "negated and reversed": -u[..., ::-1],
                "RAS axes": u * np.float32([-1, -1, 1][:u.shape[-1]]), "zero field": 0 * u}
    if case.labels:
        truth, moving = (sitk.ReadImage(str(p)) for p in case.labels)
        labels = sorted(score.present(sitk.GetArrayViewFromImage(truth)) & score.present(sitk.GetArrayViewFromImage(moving)))
    else:
        points = [score.landmarks(p) for p in case.landmarks]
    scores = {}
    for reading, values in readings.items():
        image = sitk.GetImageFromArray(np.ascontiguousarray(values), isVector=True)
        image.CopyInformation(field)
        if case.labels:  # higher is better
            warped = fields.warp_labels(moving, fixed, image)
            scores[reading] = score.overlap(sitk.GetArrayFromImage(truth), warped, labels)
        else:
            scores[reading] = -score.target_registration_error(image, *points)["tre"]
    print(f"{method} on {dataset}/{name}, {'Dice' if case.labels else 'minus the landmark error in mm'}: "
          + ", ".join(f"{k} {v:.3f}" for k, v in scores.items()))
    passed = max(scores, key=scores.get) == "as written" and scores["as written"] > scores["zero field"]
    print("OK" if passed else "FAILED")
    return passed
