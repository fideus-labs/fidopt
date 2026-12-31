"""Does a method carry an admitted license, and does its field follow the benchmark's convention? A synthetic pair
with a known answer.

A smooth random volume gets an oblique, axis-permuted direction, anisotropic spacing and an arbitrary origin; the moving
image is that volume shifted by a known world translation t, so the fixed point x sits at x + t in the moving image and
the method must return u = t: (a) with the moving image on the fixed grid, (b) with it on an axis-aligned 1 mm grid.
The same field read with a wrong convention (the sign or the order of its components, RAS axes, direction, spacing)
must miss t.
A mask of ones is given for each image to a method that takes masks. A method whose app.json names 2D in
``"dimensions"`` is checked on a 2D pair too: a color image, three 8-bit components a pixel as photographs come, so
that its app's conversion to one value a pixel runs as well.

A network trained on anatomy has no reason to register that volume: its proof is ``check_on``, the real scorer on a case
of the corpus, where only the field as written may beat the zero field.
"""
import dataclasses
import itertools
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation

from .. import TIMEOUT, evaluation
from ..boards.tables import covered
from ..corpus import fields, store, RESULTS, Case, datasets, descriptor, license_name, present, restriction, slug, task
from ..corpus.lint import method as flaws
from . import applies, prompted, _failed, _launch, method_info, of, refusal, takes

SHIFT = np.array([5.0, -3.0, 1.5])  # mm; distinct components, so that a swapped order shows
#: On a real case (check_on), the lead the field as written must hold over every other reading: Dice, or mm of TRE
LEAD = {"dice": 0.01, "tre": 0.5}
#: On a real case, the readings an OK leads: the others may well score the same there (the grid's on voxels of 1 mm along
#: the axes, one component's where nothing moves along it), which the verdict then says
LED = ("negated", "components reversed", "RAS axes", "negated and reversed", "zero field")


def license(method: str) -> bool:
    """Is the method open: its license, and that of the data its weights learned from (``license`` and
    ``training_license`` in its app.json)?"""
    info = method_info(method)
    why = restriction(info)
    print(f"{method}, license: {license_name(info.get('license'))}; " + ("open" if why is None else f"marked beside its results: {why}"))
    return why is None


def declared(method: str) -> bool:
    """Does the app.json say what it must (docs/files.md): its license, its device, the datasets its weights saw, where
    it is never run? A name the corpus does not hold is told: misspelled, it would stop no run. Then the datasets it runs
    on by what it says (refusal), a segmentation's with how many of the truth's structures it writes."""
    info = method_info(method)  # a name that is no method's is refused here, before its app.json is read
    if wrong := flaws(method) or ([] if "device" in info else ["it says no device: it is not a method of the benchmark"]):
        print(f"{method}: FAILED, its app.json (docs/files.md): {'; '.join(wrong)}")
        return False
    seen = info["trained_on"]
    unknown = sorted(set(seen) - set(datasets()))
    print(f"{method}, trained on: " + (", ".join(seen) + " (never run there)" if seen else "no test case of the corpus")
          + (f"; not a dataset of the corpus, check the spelling: {', '.join(unknown)}" if unknown else ""))
    runs = {name: covered(method, name) for name in datasets() if applies(method, name)}
    print(f"{method}, runs on {len(runs)} of the corpus's {len(datasets())} datasets: "
          + ", ".join(name + (f" ({len(own)} of {len(descriptor(name)['truth']['labels'])} structures)" if own else "") for name, own in runs.items()))
    return True


def pair(dimension: int = 3) -> tuple[sitk.Image, dict[str, sitk.Image], np.ndarray]:
    volume = gaussian_filter(np.random.default_rng(0).standard_normal((64, 72, 80) if dimension == 3 else (112, 128)), 2)
    # non-negative, 0 outside: a center-of-mass initialization means nothing on a zero-mean volume
    volume = volume - volume.min()
    if dimension == 3:
        fixed = sitk.GetImageFromArray((volume * 1000).astype(np.float32))
        fixed.SetSpacing((0.7, 1.1, 2.5))
        direction = Rotation.from_rotvec(np.deg2rad(30) * np.array([1, 2, 3]) / np.sqrt(14)).as_matrix() @ np.eye(3)[[1, 2, 0]]
    else:  # a color image, on the 3D grid's finest and coarsest spacings, its index axes turned past a half turn
        gray = volume / volume.max() * 255
        fixed = sitk.GetImageFromArray(np.stack([gray, 0.8 * gray, 0.5 * gray], -1).astype(np.uint8), isVector=True)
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
    """The license, then the convention in every dimension the method takes: OK, FAILED, or UNDECIDED when the field
    does not tell its convention. Only FAILED stops a method."""
    license(method)  # a method shown apart for its license is checked all the same: it runs
    if task(method_info(method)) != "registration":  # no synthetic pair: a real case
        print(f"UNDECIDED: a {method_info(method)['task']} method's result is checked on a case: fidopt check {method} --on <dataset> <case>")
        return True
    verdicts = [convention(method, gpu, d) for d in method_info(method).get("dimensions", [3])]
    verdict = min(verdicts, key=("FAILED", "UNDECIDED", "OK").index, default="UNDECIDED")
    print(verdict if verdict != "UNDECIDED" else f"UNDECIDED: the field did not tell its convention; fidopt check {method} "
          "--on <dataset> <case> scores it on a real case")
    return verdict != "FAILED"


def told(errors: dict[str, float], orders: dict[str, float], nothing: float) -> tuple[str, str]:
    """The verdict of one synthetic pair from how far each reading of the field lands from t (``errors``: as written, and
    each usual mistake undone; ``orders``: its components in every other order and sign), and why. The reading that lands
    twice as close as the other is the right one, however closely the method registers, once it lands closer than half of
    ``nothing``, what no field misses t by; an order that fits t better than the field as written holds back an OK."""
    written = errors["as written"]
    wrong = {k: e for k, e in errors.items() if k != "as written"}
    every = wrong | orders
    best = min(every, key=every.get)
    if 2 * written <= min(wrong.values()) and written <= every[best]:
        return "OK", ""
    if 2 * every[best] <= written and 2 * every[best] < nothing:
        return "FAILED", f"read {best}, the field lands twice as close to t as it does as written: a wrong convention"
    if written > nothing:
        return "UNDECIDED", (f"the field lands farther from t than no field at all ({nothing:.2f} mm): the method does not register this "
                             "pair, or makes two mistakes at once")
    return "UNDECIDED", f"the field lands about as close to t read {best} as it does as written: this pair does not tell its convention"


def readings(u: np.ndarray, spacing: np.ndarray, direction: np.ndarray) -> dict[str, np.ndarray]:
    """A field (its vectors last) with each usual mistake undone: the one its method made gives the right field back."""
    spacing, direction, back = (a.astype(u.dtype) for a in (spacing, direction, np.linalg.inv(direction)))  # a real case's field is large
    along = u @ back.T  # along the image's axes
    return {"as written": u, "negated": -u, "components reversed": u[..., ::-1], "RAS axes": u * np.array([-1, -1, 1], u.dtype)[:u.shape[-1]],
            "in voxels": (u * spacing) @ direction.T, "direction forgotten": u @ direction.T,
            "spacing forgotten": (along * spacing) @ direction.T, "spacing reversed": (along * spacing / spacing[::-1]) @ direction.T}


def orders(u: np.ndarray, one: bool = False) -> dict[str, np.ndarray]:
    """A field (its vectors last) with its components in every other order and sign, each named by what it reads; with
    ``one``, those a single slip gives: one component negated, or two swapped."""
    n, out = u.shape[-1], {}
    for order, signs in itertools.product(itertools.permutations(range(n)), itertools.product((1, -1), repeat=n)):
        slips = sum(a != i for i, a in enumerate(order)) / 2 + signs.count(-1)
        if slips == 1 if one else slips:
            out["as " + ", ".join("-"[s > 0:] + "xyz"[a] for a, s in zip(order, signs))] = u[..., list(order)] * np.array(signs, u.dtype)
    return out


def led(scores: dict[str, float], lead: float) -> str:
    """check_on's verdict from each reading's score (higher is better): OK, FAILED or UNDECIDED, and why. Any wrong
    reading fails a field; those of LED alone hold back an OK."""
    written, wrong = scores["as written"], {k: v for k, v in scores.items() if k not in ("as written", "zero field")}
    if (best := max(wrong.values())) > written + lead:
        return f"FAILED: read {' or '.join(k for k, v in wrong.items() if v > best - lead)}, the field scores better than as written"
    if all(written > scores[k] + lead for k in LED if k in scores):
        alike = [k for k, v in wrong.items() if v >= written - lead]
        return "OK" + (f"; this case does not tell it from the field read {', '.join(alike)}: another case may, on another grid" if alike else "")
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
                                      work, gpu, TIMEOUT)
            if code or not (work / "DVF.mha").exists():
                print(f"{method}, {dimension}D, {name}: {_failed(cost, code, log, TIMEOUT, 'field', 'DVF.mha')[0]['error']}{kept_log(tmp, method)}")
                return "FAILED"
            try:
                field = fields.read(work / "DVF.mha", fixed)
            except ValueError as error:
                print(f"{method}, {dimension}D, {name}: {error}")
                return "FAILED"
            u = np.median(sitk.GetArrayFromImage(field)[(slice(12, -12),) * dimension].reshape(-1, dimension), axis=0)
            errors, others = ({k: float(np.linalg.norm(r - shift)) for k, r in read.items()}
                              for read in (readings(u, np.array(fixed.GetSpacing()), direction), orders(u)))
            print(f"{method}, {dimension}D, {name}: median u = {u.round(2)} for t = {shift}; error in mm "
                  + ", ".join(f"{k} {e:.2f}" for k, e in errors.items()))
            verdict, why = told(errors, others, float(np.linalg.norm(shift)))
            if why:
                print(f"  {why}")
            verdicts.append(verdict)
    if verdicts == ["OK", "UNDECIDED"]:
        print("  right on the first pair, whose images share a grid: is the field written on the fixed image's grid, not the moving one's?")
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
    cost, result = of(info).produce(method, case, Path(tmp) / "out", gpu, TIMEOUT)
    if result is None:
        print(f"{method} gave no {RESULTS[task(info)]}: {cost['error']}{kept_log(tmp, method)}\nFAILED")
    return result


def check_segmentation_on(method: str, case: Case, gpu: str = "cpu") -> bool:
    """The method's map on a case of the corpus, scored structure by structure. OK: it overlaps each structure it writes that
    the case holds; FAILED: it writes none of the dataset's; UNDECIDED: it misses one, by its ids, its grid's axes or on
    this case alone."""
    with tempfile.TemporaryDirectory(dir=os.environ.get("FIDOPT_WORK")) as tmp:
        if produced(method, case, tmp, gpu) is None:
            return False
        row = evaluation.evaluate_segmentation(case.dataset, {case: Path(tmp) / "out" / "SEG.nii.gz"}, gpu)[0][case.name]
    print(f"{method} on {case.dataset}/{case.name}: {row['structures']} of {row['of']} structures, Dice "
          + ", ".join(f"{n} {v[0]:.3f}" for n, v in row["per_structure"].items() if n not in row["missing"])
          + (f"; not written: {', '.join(row['missing'])}" if row["missing"] else ""))
    missed = [n for n, v in row["per_structure"].items() if n not in row["missing"] and n not in row["spurious"] and not v[0]]
    print("FAILED: it writes no structure of the dataset" if not row["structures"] else
          f"UNDECIDED: nowhere on the reference's {', '.join(missed)}: its label ids, its axes, or this case; another case may tell" if missed else "OK")
    return row["structures"] > 0


def check_synthesis_on(method: str, case: Case, gpu: str = "cpu") -> bool:
    """The method's synthetic image on a case of the corpus, against the real one inside the body. OK: it clearly beats the
    image that knows nothing, a constant at the real image's median where it is scored (the dataset's mask, else the
    real image's body, as the evaluation takes it), on the mean absolute error; UNDECIDED otherwise. The two are cases of
    one run."""
    with tempfile.TemporaryDirectory(dir=os.environ.get("FIDOPT_WORK")) as tmp:
        if (synthetic := produced(method, case, tmp, gpu)) is None:
            return False
        target = store.read(case.target)
        inside = store.read(case.mask) if case.mask else sitk.OtsuThreshold(fields.gray(target), 0, 1)
        real = sitk.GetArrayFromImage(target).astype(np.float32)  # a color image's channels last: a median each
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
    print("OK" if passed else "UNDECIDED: no better than a constant: its units, or this case; another case may tell")
    return True


def check_prompted_on(method: str, case: Case, gpu: str = "cpu") -> bool:
    """A prompted method's session on a case under each of its protocols, its six steps as a run has them. OK: each step
    answers with a mask, and the last mask overlaps its lesions; FAILED: a step gives none; UNDECIDED otherwise."""
    passed = True
    for protocol in prompted.protocols(method):
        with tempfile.TemporaryDirectory(dir=os.environ.get("FIDOPT_WORK")) as tmp:
            work = Path(tmp) / "work"
            work.mkdir()
            row, _ = prompted.produce(method, case, work, gpu, TIMEOUT, protocol)
            if (work / "SEG.nii.gz").exists():
                row |= prompted.evaluate(case.dataset, {case: work / "SEG.nii.gz"}, gpu)[0][case.name]
        prompted.close()
        print(f"{method} on {case.dataset}/{case.name}, {protocol}: Dice by step {row.get('dice_steps')}, {row.get('targets', 0)} lesions")
        error = row.get("error") or row.get("step_errors")
        print(f"FAILED: {error}" if error else "OK" if row.get("targets") and row["dice"] > 0 else "UNDECIDED: " + (
            "no mask overlaps its lesion: its axes, or this case; another case may tell" if row.get("targets") else "the case has no lesion to segment: check it on another"))
        passed &= not error
    return passed


def check_on(method: str, dataset: str, name: str, gpu: str = "cpu") -> bool:
    """The method's field on a case of the corpus, scored as written and under wrong readings of it, by the benchmark's
    own evaluation, the readings as so many cases of one run (label Dice, or the landmark error without labels). OK: the
    field as written leads every other reading and the zero field by LEAD; FAILED: a wrong reading leads it by as much;
    UNDECIDED otherwise, the field having moved too little on this case to tell. Only FAILED stops a method."""
    if why := refusal(method, dataset):  # as a run would refuse it
        print(f"{method} is not checked on {dataset}: {why}")
        return False
    case = present(dataset, [name])[0]
    if case.folder.parent.name == "test":  # the check reads a convention; a setting chosen on a test case's score is not
        print(f"{dataset}/{name} is a test case: read the verdict, never choose anything by its score "
              f"(its development cases: {', '.join(descriptor(dataset).get('development', [])[:3]) or 'none'})")
    kind = task(method_info(method))
    license(method)  # the license first, as on a synthetic pair; a method shown apart is checked all the same
    if prompted.protocols(method):
        return check_prompted_on(method, case, gpu)
    if kind == "segmentation":
        return check_segmentation_on(method, case, gpu)
    if kind == "synthesis":
        return check_synthesis_on(method, case, gpu)
    with tempfile.TemporaryDirectory(dir=os.environ.get("FIDOPT_WORK")) as tmp:
        if (field := produced(method, case, tmp, gpu)) is None:
            return False
        if (path := Path(tmp) / "out" / "DVF.mha").exists():  # the zero field is written nowhere
            field = store.read(path)
        u = sitk.GetArrayFromImage(field)
        size = u.shape[-1]
        read = {**readings(u, np.array(field.GetSpacing()), np.array(field.GetDirection()).reshape(size, size)),
                "negated and reversed": -u[..., ::-1], **orders(u, one=True), "zero field": 0 * u}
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
    return not verdict.startswith("FAILED")
