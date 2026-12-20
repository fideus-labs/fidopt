"""Does a method carry an admitted licence, and does its field follow the benchmark's convention? A synthetic pair
with a known answer.

A smooth random volume gets an oblique, axis-permuted direction, anisotropic spacing and an arbitrary origin; the moving
image is that volume shifted by a known world translation t, so the fixed point x sits at x + t in the moving image and
the method must return u = t: (a) with the moving image on the fixed grid, (b) with it on an axis-aligned 1 mm grid.
The same field read with a wrong convention (sign, component order, RAS axes, direction, spacing) must miss t.
A mask of ones is given as the fixed mask, for the methods that need one. A method whose app.json names 2D in
``"dimensions"`` is checked on a 2D pair too: a colour image, three 8-bit components a pixel as photographs come, so
that its app's conversion to one value a pixel runs as well.

A network trained on anatomy has no reason to register that volume: its proof is ``check_on``, the real scorer on a case
of the corpus, where only the field as written may beat the zero field.
"""
import dataclasses
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation

from . import evaluation, fields, prompted, store
from .corpus import Case, descriptor, method_licences, present, restricted_licence, slug, task
from .run import command, method_info, register, undeclared

SHIFT = np.array([5.0, -3.0, 1.5])  # mm; distinct components, so that a swapped order shows
#: The field as written must find t within ACCURATE mm, and every wrong reading of it miss t by more than APART mm
ACCURATE, APART = 1.0, 2.5


def licence(method: str) -> bool:
    """Is the licence the method's app.json declares (``license``, an SPDX identifier) one the benchmark admits, and
    the licence of the data its weights learnt from (``training_licence``) one a dataset of the official board may carry?"""
    declared_licence = str(method_info(method).get("licence", "")).strip()
    why = restricted_licence({**method_info(method), "licence": declared_licence})
    print(f"{method}, licence: {declared_licence or 'none declared'}; " + ("open" if why is None else
          f"{why}, not among the open ones ({', '.join(sorted(method_licences(task(method_info(method)))))}): ranked, its licence marked beside its results"
          if why == declared_licence else f"{why}: ranked, that licence marked beside its results"))
    return why is None


def trained_on(method: str) -> bool:
    """Does the method say which datasets its weights saw? It is never run on them, nor on any test case without it."""
    missing = undeclared(method)
    seen = [] if missing else method_info(method).get("trained_on", [])
    print(f"{method}, trained on: " + ('FAILED, not declared: "trained_on" in its app.json, an empty list when none' if missing
                                       else ", ".join(seen) + " (never run there)" if seen else "no test case of the corpus"))
    return not missing


def pair(dimension: int = 3) -> tuple[sitk.Image, dict[str, sitk.Image], np.ndarray]:
    volume = gaussian_filter(np.random.default_rng(0).standard_normal((64, 72, 80) if dimension == 3 else (112, 128)), 2)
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
    if dimension is None:  # the licence, then the convention in every dimension the method takes
        licence(method)  # a method shown apart for its licence is checked all the same: it runs
        if task(method_info(method)) != "registration":  # no synthetic pair: a real case
            print(f"a {method_info(method)['task']} method is checked on a case: fidopt check <method> --on <dataset> <case>")
            return True
        return all([check(method, gpu, d) for d in method_info(method).get("dimensions", [3])])
    fixed, movings, direction = pair(dimension)
    shift = SHIFT[:dimension]
    mask = sitk.Image(fixed.GetSize(), sitk.sitkUInt8) + 1
    mask.CopyInformation(fixed)
    arguments, extra = command(method)
    environment = {**os.environ, **extra, "CUDA_VISIBLE_DEVICES": "" if gpu == "cpu" else gpu}  # as run.py: "cpu" hides every GPU
    passed = True
    with tempfile.TemporaryDirectory(dir=os.environ.get("FIDOPT_WORK")) as tmp:
        sitk.WriteImage(fixed, f"{tmp}/fixed.nii.gz")
        sitk.WriteImage(mask, f"{tmp}/mask.nii.gz")
        for name, moving in movings.items():
            sitk.WriteImage(moving, f"{tmp}/moving.nii.gz")
            done = subprocess.run([*arguments, f"{tmp}/fixed.nii.gz", f"{tmp}/moving.nii.gz", tmp, "mr", "mr",
                                   f"{tmp}/mask.nii.gz", ""], stdout=subprocess.DEVNULL, env=environment)
            if done.returncode:  # what stopped it is on stderr, said by the runner
                print(f"{method}, {dimension}D, {name}: gave no field (exit {done.returncode})\nFAILED")
                return False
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
            wrong = min(e for k, e in errors.items() if k != "as written")
            if wrong <= APART:
                print(f"  a wrong reading lands within {APART} mm of t: the convention is not told apart")
            elif errors["as written"] >= ACCURATE:
                print(f"  the convention is right (every wrong reading misses t by more than {APART} mm), but the field "
                      f"misses t by {errors['as written']:.2f} mm, more than {ACCURATE} mm: the method did not register "
                      f"this pair closely; fidopt check {method} --on <dataset> <case> scores it on a real case")
            passed &= errors["as written"] < ACCURATE and wrong > APART
            os.remove(f"{tmp}/DVF.nii.gz")
    print("OK" if passed else "FAILED")
    return passed


def kept_log(tmp: str, method: str) -> str:
    """The log of a run that failed, kept out of the check's temporary folder: where it is, to read in full."""
    if not (log := Path(tmp) / "out.log").exists():
        return ""
    kept = Path(os.environ.get("FIDOPT_WORK", tempfile.gettempdir())) / "fidopt-logs" / f"check__{slug(method)}.log"
    kept.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(log, kept)
    return f"\nits log: {kept}"


def check_segmentation_on(method: str, case: Case, gpu: str = "") -> bool:
    """The method's map on a case of the corpus, scored structure by structure: it must produce at least one of the
    structures the dataset names, and beat the empty map (Dice 0) on what it produces."""
    from .run import segment
    with tempfile.TemporaryDirectory(dir=os.environ.get("FIDOPT_WORK")) as tmp:
        os.mkdir(f"{tmp}/out")
        cost, prediction = segment(method, case, Path(tmp) / "out", gpu or "cpu", 3600)
        if prediction is None:
            print(f"{method} gave no segmentation: {cost['error']}{kept_log(tmp, method)}")
            return False
        sitk.WriteImage(prediction, f"{tmp}/SEG.nii.gz")
        row = evaluation.evaluate(case.dataset, {case: Path(tmp) / "SEG.nii.gz"}, gpu or "cpu")[0][case.name]
    print(f"{method} on {case.dataset}/{case.name}: {row['structures']} of {row['of']} structures, Dice "
          + ", ".join(f"{n} {v[0]:.3f}" for n, v in row["per_structure"].items()) + (f"; missing {row['missing']}" if row["missing"] else ""))
    produced = [n for n in row["per_structure"] if n not in row["missing"] and n not in row["spurious"]]  # of the truth's
    passed = row["structures"] > 0 and all(row["per_structure"][n][0] > 0 for n in produced)
    print("OK" if passed else "FAILED")
    return passed


def check_synthesis_on(method: str, case: Case, gpu: str = "") -> bool:
    """The method's synthetic image on a case of the corpus, against the real one inside the body: it must beat the
    image that knows nothing, a constant at the real image's median where it is scored (the dataset's mask, else the
    real image's body, as the evaluation takes it), on the mean absolute error. The two are cases of one run."""
    from .run import synthesize
    with tempfile.TemporaryDirectory(dir=os.environ.get("FIDOPT_WORK")) as tmp:
        os.mkdir(f"{tmp}/out")
        cost, synthetic = synthesize(method, case, Path(tmp) / "out", gpu or "cpu", 3600)
        if synthetic is None:
            print(f"{method} gave no synthetic image: {cost['error']}{kept_log(tmp, method)}")
            return False
        target = store.read(case.target)
        inside = store.read(case.mask) if case.mask else sitk.OtsuThreshold(fields.grey(target), 0, 1)
        real = sitk.GetArrayFromImage(target).astype(np.float32)  # a colour image's channels last: a median each
        constant = sitk.GetImageFromArray(np.broadcast_to(np.median(real[sitk.GetArrayViewFromImage(inside) > 0], axis=0), real.shape).copy(),
                                          isVector=target.GetNumberOfComponentsPerPixel() > 1)
        constant.CopyInformation(target)
        sitk.WriteImage(synthetic, f"{tmp}/SYN.nii.gz")
        sitk.WriteImage(constant, f"{tmp}/CONSTANT.nii.gz")
        outputs = {dataclasses.replace(case, name=f"{case.name}+{key}"): Path(tmp) / f"{key}.nii.gz" for key in ("SYN", "CONSTANT")}
        scored = evaluation.evaluate(case.dataset, outputs, gpu or "cpu")[0]
        rows, nothing = scored[f"{case.name}+SYN"], scored[f"{case.name}+CONSTANT"]
    print(f"{method} on {case.dataset}/{case.name}: MAE {rows['mae']:.2f}, PSNR {rows['psnr']:.2f} dB, SSIM {rows['ssim']:.4f}; "
          f"a constant image: MAE {nothing['mae']:.2f}, SSIM {nothing['ssim']:.4f}")
    passed = rows["mae"] < nothing["mae"]
    print("OK" if passed else "FAILED")
    return passed


def check_prompted_on(method: str, case: Case, gpu: str = "") -> bool:
    """A prompted method's session on a case under each of its protocols, its six steps as a run has them: each step
    answers with a mask, and the last mask overlaps its lesions."""
    passed = True
    for protocol in prompted.protocols(method):
        with tempfile.TemporaryDirectory(dir=os.environ.get("FIDOPT_WORK")) as tmp:
            work = Path(tmp) / "work"
            work.mkdir()
            row, _ = prompted.produce(method, case, work, gpu or "cpu", 3600, protocol)
            if (work / "SEG.nii.gz").exists():
                row |= prompted.evaluate(case.dataset, {case: work / "SEG.nii.gz"}, gpu or "cpu")[0][case.name]
        prompted.close()
        print(f"{method} on {case.dataset}/{case.name}, {protocol}: Dice by step {row.get('dice_steps')}, {row.get('targets', 0)} lesions")
        ok = row.get("targets", 0) > 0 and "error" not in row and "step_errors" not in row and row["dice"] > 0
        print("OK" if ok else f"FAILED {row.get('error') or row.get('step_errors') or ''}")
        passed &= ok
    return passed


def check_on(method: str, dataset: str, name: str, gpu: str = "") -> bool:
    """The method's field on a case of the corpus, scored as written and under wrong readings of it, by the benchmark's
    own evaluation, the readings as so many cases of one run: the field as written must score best, and better than
    no registration (label Dice, or the landmark error without labels)."""
    from .run import refusal
    from .tune import development
    if why := refusal(method, dataset):  # as a run would refuse it
        print(f"{method} is not checked on {dataset}: {why}")
        return False
    if name in descriptor(dataset).get("development", []):  # a development case is where fidopt get builds it
        os.environ["FIDOPT_DATA"] = str(development())
    case = present(dataset, [name])[0]
    kind = task(method_info(method))
    licence(method)  # the licence first, as on a synthetic pair; a method shown apart is checked all the same
    if prompted.protocols(method):
        return check_prompted_on(method, case, gpu)
    if kind == "segmentation":
        return check_segmentation_on(method, case, gpu)
    if kind == "synthesis":
        return check_synthesis_on(method, case, gpu)
    with tempfile.TemporaryDirectory(dir=os.environ.get("FIDOPT_WORK")) as tmp:
        os.mkdir(f"{tmp}/out")
        cost, field = register(method, case, Path(tmp) / "out", gpu or "cpu", 3600)
        if field is None:
            print(f"{method} gave no field: {cost['error']}{kept_log(tmp, method)}")
            return False
        u = sitk.GetArrayFromImage(field)
        readings = {"as written": u, "negated": -u, "components reversed": u[..., ::-1], "negated and reversed": -u[..., ::-1],
                    "RAS axes": u * np.float32([-1, -1, 1][:u.shape[-1]]), "zero field": 0 * u}
        outputs = {}
        for i, values in enumerate(readings.values()):
            image = sitk.GetImageFromArray(np.ascontiguousarray(values), isVector=True)
            image.CopyInformation(field)
            sitk.WriteImage(image, f"{tmp}/reading{i}.nii.gz")
            outputs[dataclasses.replace(case, name=f"{case.name}+reading{i}")] = Path(f"{tmp}/reading{i}.nii.gz")
        rows = evaluation.evaluate(dataset, outputs, gpu or "cpu")[0]
    key, sign = ("dice", 1) if case.labels else ("tre", -1)  # higher is better
    scores = {reading: sign * rows[f"{case.name}+reading{i}"][key] for i, reading in enumerate(readings)}
    print(f"{method} on {dataset}/{name}, {'Dice' if case.labels else 'minus the landmark error in mm'}: "
          + ", ".join(f"{k} {v:.3f}" for k, v in scores.items()))
    passed = max(scores, key=scores.get) == "as written" and scores["as written"] > scores["zero field"]
    print("OK" if passed else "FAILED")
    return passed
