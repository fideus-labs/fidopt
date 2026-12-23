"""Does a method carry an admitted licence, and does its field follow the benchmark's convention? A synthetic pair
with a known answer.

A smooth random volume gets an oblique, axis-permuted direction, anisotropic spacing and an arbitrary origin; the moving
image is that volume shifted by a known world translation t, so the fixed point x sits at x + t in the moving image and
the method must return u = t: (a) with the moving image on the fixed grid, (b) with it on an axis-aligned 1 mm grid.
The same field read with a wrong convention (sign, component order, RAS axes, direction, spacing) must miss t.
A mask of ones is given for each image to a method that takes masks. A method whose app.json names 2D in
``"dimensions"`` is checked on a 2D pair too: a colour image, three 8-bit components a pixel as photographs come, so
that its app's conversion to one value a pixel runs as well.

A network trained on anatomy has no reason to register that volume: its proof is ``check_on``, the real scorer on a case
of the corpus, where only the field as written may beat the zero field.
"""
import dataclasses
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation

from . import evaluation, fields, prompted, store
from .corpus import RESULTS, Case, datasets, descriptor, method_licences, present, restricted_licence, slug, task
from .run import _failed, _launch, method_info, of, refusal, takes, undeclared

SHIFT = np.array([5.0, -3.0, 1.5])  # mm; distinct components, so that a swapped order shows
#: OK: the field as written finds t within ACCURATE mm and every wrong reading of it misses t by more than APART mm.
#: FAILED: a wrong reading finds t within ACCURATE mm, closer than the field as written by more than MARGIN mm. Anything
#: else: undecided.
ACCURATE, APART, MARGIN = 1.0, 2.5, 0.5
#: On a real case (check_on), the lead the field as written must hold over every other reading: Dice, or mm of TRE
LEAD = {"dice": 0.01, "tre": 0.5}
#: The mistakes that change nothing on a grid of 1 mm along the axes: there, no field is told from them
OF_THE_GRID = ("in voxels", "direction forgotten", "spacing forgotten", "spacing reversed")


def licence(method: str) -> bool:
    """Is the licence the method's app.json declares (``license``, an SPDX identifier) one the benchmark admits, and
    the licence of the data its weights learnt from (``training_licence``) one a dataset of the official board may carry?"""
    declared_licence = str(method_info(method).get("licence", "")).strip()
    why = restricted_licence({**method_info(method), "licence": declared_licence})
    print(f"{method}, licence: {declared_licence or 'none declared'}; " + ("open" if why is None else
          f"{why}, not among the open ones ({', '.join(sorted(method_licences(task(method_info(method)))))}): ranked, its licence marked beside its results"
          if why == declared_licence else f"{why}: ranked, that licence marked beside its results"))
    return why is None


def declared(method: str) -> bool:
    """Does the app.json hold what docs/add-method.md requires: a licence, the device, and the datasets its weights
    saw, where it is never run? A name the corpus does not hold is told: misspelt, it would stop no run."""
    info = method_info(method)
    seen, asked = info.get("trained_on", []), info.get("protocols", [])
    lacks = [key for key, said in (("license", info.get("licence")), ("device", info.get("device") in ("cpu", "gpu")),
                                   ("trained_on, an empty list when none", not undeclared(method) and isinstance(seen, list)),
                                   (f"protocols among {', '.join(prompted.PROTOCOLS)}", isinstance(asked, list) and all(p in prompted.PROTOCOLS for p in asked)),
                                   ("box, volume or slice", info.get("box") in (None, "volume", "slice"))) if not said]
    if lacks:
        print(f"{method}: FAILED, its app.json does not say its {'; its '.join(lacks)} (docs/add-method.md)")
        return False
    unknown = sorted(set(seen) - set(datasets()))
    print(f"{method}, trained on: " + (", ".join(seen) + " (never run there)" if seen else "no test case of the corpus")
          + (f"; not a dataset of the corpus, check the spelling: {', '.join(unknown)}" if unknown else ""))
    return True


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


def check(method: str, gpu: str = "cpu") -> bool:
    """The licence, then the convention in every dimension the method takes: OK, FAILED, or UNDECIDED when the field
    did not find the translation, which tells nothing of its convention. Only OK passes."""
    licence(method)  # a method shown apart for its licence is checked all the same: it runs
    if task(method_info(method)) != "registration":  # no synthetic pair: a real case
        raise SystemExit(f"its licence is read; a {method_info(method)['task']} method's result is checked on a case: "
                         f"fidopt check {method} --on <dataset> <case>")
    verdicts = [convention(method, gpu, d) for d in method_info(method).get("dimensions", [3])]
    verdict = min(verdicts, key=("FAILED", "UNDECIDED", "OK").index, default="UNDECIDED")
    print(verdict if verdict != "UNDECIDED" else f"UNDECIDED: the field did not tell its convention; fidopt check {method} "
          "--on <dataset> <case> scores it on a real case")
    return verdict == "OK"


def told(errors: dict[str, float]) -> tuple[str, str]:
    """The verdict of one synthetic pair from how far each reading of the field lands from t, in mm, and why."""
    written, best = errors["as written"], min((k for k in errors if k != "as written"), key=errors.get)
    if written < ACCURATE and errors[best] > APART:
        return "OK", ""
    if errors[best] < ACCURATE and errors[best] + MARGIN < written:
        return "FAILED", f"read {best}, the field comes closer to t than as written: a wrong convention"
    return "UNDECIDED", (f"read {best}, the field lands within {APART} mm of t too: the convention is not told apart" if written < ACCURATE
                         else f"the field misses t by {written:.2f} mm, and no usual mistake explains it: the method did not "
                              "register this pair closely enough to tell its convention")


def readings(u: np.ndarray, spacing: np.ndarray, direction: np.ndarray) -> dict[str, np.ndarray]:
    """A field (its vectors last) with each usual mistake undone: the one its method made gives the right field back."""
    spacing, direction, back = (a.astype(u.dtype) for a in (spacing, direction, np.linalg.inv(direction)))  # a real case's field is large
    along = u @ back.T  # along the image's axes
    return {"as written": u, "negated": -u, "components reversed": u[..., ::-1], "RAS axes": u * np.array([-1, -1, 1], u.dtype)[:u.shape[-1]],
            "in voxels": (u * spacing) @ direction.T, "direction forgotten": u @ direction.T,
            "spacing forgotten": (along * spacing) @ direction.T, "spacing reversed": (along * spacing / spacing[::-1]) @ direction.T}


def led(scores: dict[str, float], lead: float) -> str:
    """check_on's verdict from each reading's score (higher is better): OK, FAILED or UNDECIDED, and why. A mistake of
    the grid (OF_THE_GRID) fails a field, and holds back no OK."""
    written = scores["as written"]
    wrong = max((k for k in scores if k not in ("as written", "zero field")), key=scores.get)
    if scores[wrong] > written + lead:
        return f"FAILED: read {wrong}, the field scores better than as written"
    if all(written > v + lead for k, v in scores.items() if k != "as written" and k not in OF_THE_GRID):
        return "OK"
    return (f"UNDECIDED: the field as written does not lead every other reading and the zero field by {lead}: it moved too "
            "little on this case to tell its convention; another case may")


def convention(method: str, gpu: str, dimension: int) -> str:
    """The verdict of the synthetic pairs of one dimension, each pair's readings printed."""
    fixed, movings, direction = pair(dimension)
    shift = SHIFT[:dimension]
    verdicts = []
    with tempfile.TemporaryDirectory(dir=os.environ.get("FIDOPT_WORK")) as tmp:
        sitk.WriteImage(fixed, f"{tmp}/fixed.nii.gz")
        masks = [f"{tmp}/fixed_mask.nii.gz", f"{tmp}/moving_mask.nii.gz"] if takes(method, 4) else ["", ""]
        work = Path(tmp, "out")
        for name, moving in movings.items():
            sitk.WriteImage(moving, f"{tmp}/moving.nii.gz")
            for path, image in zip(filter(None, masks), (fixed, moving)):
                mask = sitk.Image(image.GetSize(), sitk.sitkUInt8) + 1
                mask.CopyInformation(image)
                sitk.WriteImage(mask, path)
            shutil.rmtree(work, ignore_errors=True)
            work.mkdir()
            code, cost, log = _launch(method, [f"{tmp}/fixed.nii.gz", f"{tmp}/moving.nii.gz", str(work), "mr", "mr", *masks],
                                      work, gpu, 3600)
            if code or not (work / "DVF.nii.gz").exists():
                print(f"{method}, {dimension}D, {name}: {_failed(cost, code, log, 3600, 'field', 'DVF.nii.gz')[0]['error']}{kept_log(tmp, method)}")
                return "FAILED"
            try:
                field = fields.read(work / "DVF.nii.gz", fixed)
            except ValueError as error:
                print(f"{method}, {dimension}D, {name}: {error}")
                return "FAILED"
            u = np.median(sitk.GetArrayFromImage(field)[(slice(12, -12),) * dimension].reshape(-1, dimension), axis=0)
            errors = {k: float(np.linalg.norm(r - shift)) for k, r in readings(u, np.array(fixed.GetSpacing()), direction).items()}
            print(f"{method}, {dimension}D, {name}: median u = {u.round(2)} for t = {shift}; error in mm "
                  + ", ".join(f"{k} {e:.2f}" for k, e in errors.items()))
            verdict, why = told(errors)
            if why:
                print(f"  {why}")
            verdicts.append(verdict)
    verdict = min(verdicts, key=("FAILED", "UNDECIDED", "OK").index)
    print(f"{method}, {dimension}D: {verdict}")
    return verdict


def kept_log(tmp: str, method: str) -> str:
    """The log of a run that failed, kept out of the check's temporary folder: where it is, to read in full."""
    if not (log := Path(tmp) / "out.log").exists():
        return ""
    kept = Path(os.environ.get("FIDOPT_WORK", tempfile.gettempdir())) / "fidopt-logs" / f"check__{slug(method)}.log"
    kept.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(log, kept)
    return f"\nits log: {kept}"


def produced(method: str, case: Case, tmp: str, gpu: str) -> sitk.Image | None:
    """The method's result on a case, as a run makes it; when it gives none, why and where its log is, and None."""
    info = descriptor(case.dataset)
    os.mkdir(f"{tmp}/out")
    cost, result = of(info).produce(method, case, Path(tmp) / "out", gpu, 3600)
    if result is None:
        print(f"{method} gave no {RESULTS[task(info)]}: {cost['error']}{kept_log(tmp, method)}\nFAILED")
    return result


def check_segmentation_on(method: str, case: Case, gpu: str = "cpu") -> bool:
    """The method's map on a case of the corpus, scored structure by structure: it must produce at least one of the
    structures the dataset names, and beat the empty map (Dice 0) on what it produces."""
    with tempfile.TemporaryDirectory(dir=os.environ.get("FIDOPT_WORK")) as tmp:
        if produced(method, case, tmp, gpu) is None:
            return False
        row = evaluation.evaluate_segmentation(case.dataset, {case: Path(tmp) / "out" / "SEG.nii.gz"}, gpu)[0][case.name]
    print(f"{method} on {case.dataset}/{case.name}: {row['structures']} of {row['of']} structures, Dice "
          + ", ".join(f"{n} {v[0]:.3f}" for n, v in row["per_structure"].items() if n not in row["missing"])
          + (f"; not written: {', '.join(row['missing'])}" if row["missing"] else ""))
    found = [n for n in row["per_structure"] if n not in row["missing"] and n not in row["spurious"]]  # of the truth's
    passed = row["structures"] > 0 and all(row["per_structure"][n][0] > 0 for n in found)
    print("OK" if passed else "FAILED")
    return passed


def check_synthesis_on(method: str, case: Case, gpu: str = "cpu") -> bool:
    """The method's synthetic image on a case of the corpus, against the real one inside the body: it must clearly beat the
    image that knows nothing, a constant at the real image's median where it is scored (the dataset's mask, else the
    real image's body, as the evaluation takes it), on the mean absolute error. The two are cases of one run."""
    with tempfile.TemporaryDirectory(dir=os.environ.get("FIDOPT_WORK")) as tmp:
        if (synthetic := produced(method, case, tmp, gpu)) is None:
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
        scored = evaluation.evaluate_synthesis(case.dataset, outputs, gpu, geometry=False)[0]
        rows, nothing = scored[f"{case.name}+SYN"], scored[f"{case.name}+CONSTANT"]
    print(f"{method} on {case.dataset}/{case.name}: MAE {rows['mae']:.4g}, PSNR {rows['psnr']:.2f} dB, SSIM {rows['ssim']:.4f}; "
          f"a constant image: MAE {nothing['mae']:.4g}, SSIM {nothing['ssim']:.4f}")
    passed = rows["mae"] < 0.95 * nothing["mae"]  # an image in other units (0 to 1 for a CT) scores as a constant does
    print("OK" if passed else "FAILED")
    return passed


def check_prompted_on(method: str, case: Case, gpu: str = "cpu") -> bool:
    """A prompted method's session on a case under each of its protocols, its six steps as a run has them: each step
    answers with a mask, and the last mask overlaps its lesions."""
    passed = True
    for protocol in prompted.protocols(method):
        with tempfile.TemporaryDirectory(dir=os.environ.get("FIDOPT_WORK")) as tmp:
            work = Path(tmp) / "work"
            work.mkdir()
            row, _ = prompted.produce(method, case, work, gpu, 3600, protocol)
            if (work / "SEG.nii.gz").exists():
                row |= prompted.evaluate(case.dataset, {case: work / "SEG.nii.gz"}, gpu)[0][case.name]
        prompted.close()
        print(f"{method} on {case.dataset}/{case.name}, {protocol}: Dice by step {row.get('dice_steps')}, {row.get('targets', 0)} lesions")
        ok = row.get("targets", 0) > 0 and "error" not in row and "step_errors" not in row and row["dice"] > 0
        why = row.get("error") or row.get("step_errors") or ("no mask overlaps its lesion" if row.get("targets") else "the case has no lesion to segment: check it on another")
        print("OK" if ok else f"FAILED {why}")
        passed &= ok
    return passed


def check_on(method: str, dataset: str, name: str, gpu: str = "cpu") -> bool:
    """The method's field on a case of the corpus, scored as written and under wrong readings of it, by the benchmark's
    own evaluation, the readings as so many cases of one run (label Dice, or the landmark error without labels). OK: the
    field as written leads every other reading and the zero field by LEAD; FAILED: a wrong reading leads it by as much;
    UNDECIDED otherwise, the field having moved too little on this case to tell. Only OK passes."""
    if why := refusal(method, dataset):  # as a run would refuse it
        print(f"{method} is not checked on {dataset}: {why}")
        return False
    case = present(dataset, [name])[0]
    if case.folder.parent.name == "test":  # the check reads a convention; a setting chosen on a test case's score is not
        print(f"{dataset}/{name} is a test case: read the verdict, never choose anything by its score "
              f"(its development cases: {', '.join(descriptor(dataset).get('development', [])[:3]) or 'none'})")
    kind = task(method_info(method))
    licence(method)  # the licence first, as on a synthetic pair; a method shown apart is checked all the same
    if prompted.protocols(method):
        return check_prompted_on(method, case, gpu)
    if kind == "segmentation":
        return check_segmentation_on(method, case, gpu)
    if kind == "synthesis":
        return check_synthesis_on(method, case, gpu)
    with tempfile.TemporaryDirectory(dir=os.environ.get("FIDOPT_WORK")) as tmp:
        if (field := produced(method, case, tmp, gpu)) is None:
            return False
        u = sitk.GetArrayFromImage(field)
        size = u.shape[-1]
        read = {**readings(u, np.array(field.GetSpacing()), np.array(field.GetDirection()).reshape(size, size)),
                "negated and reversed": -u[..., ::-1], "zero field": 0 * u}
        outputs = {}
        for i, values in enumerate(read.values()):
            image = sitk.GetImageFromArray(np.ascontiguousarray(values, np.float32), isVector=True)
            image.CopyInformation(field)
            sitk.WriteImage(image, f"{tmp}/reading{i}.nii.gz")
            outputs[dataclasses.replace(case, name=f"{case.name}+reading{i}")] = Path(f"{tmp}/reading{i}.nii.gz")
        rows = evaluation.evaluate_registration(dataset, outputs, gpu)[0]
    key, sign = ("dice", 1) if case.labels else ("tre", -1)  # higher is better
    scores = {reading: sign * rows[f"{case.name}+reading{i}"][key] for i, reading in enumerate(read)}
    print(f"{method} on {dataset}/{name}, {'Dice' if case.labels else 'minus the landmark error in mm'}: "
          + ", ".join(f"{k} {v:.3f}" for k, v in scores.items()))
    print(verdict := led(scores, LEAD[key]))
    return verdict == "OK"
