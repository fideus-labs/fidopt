"""Run a method on the cases of a dataset and score what it returns.

A method is a folder methods/<name>/ whose method.json names its KonfAI app (``"app"``), run by the runner of its task
(``command``); a method without an app, or whose app is still being held to the authors' code (``"adapter": true``),
runs its own run.sh, the private reference adapter. Both follow one contract:

    run.sh FIXED MOVING OUTDIR FIXED_MODALITY MOVING_MODALITY [FIXED_MASK] [MOVING_MASK]

and write OUTDIR/DVF.nii.gz, the benchmark's field (see fields.py). It is given the pair, its modalities (ct, cbct,
fluorescence, fundus, microct, mr, pet, spect, us, xray, photo, shg, brightfield, chlorophyll, optical, sar, em) and the masks the dataset allows, never the ground truth. A 2D pair
comes as the provider delivers it, a colour photograph one vector a pixel: a method that needs one value a pixel makes
it itself, and one whose method.json does not name 2D in ``"dimensions"`` is not run on it.
``<name>@<variant>`` passes FIDOPT_VARIANT to run.sh (a preset, for a tool that has several); ``identity`` is the
zero field, the "no registration" row.
On a large dataset (large.py) run.sh is given the levels of the pair it can hold, or the OME-Zarr stores, and its field
may be on a coarser grid that covers the fixed image.
With FIDOPT_PREVIEWS set to a folder, each result also leaves a small image there for the site's viewer (previews.py).

Every pair of the corpus is rigidly aligned, by its provider or by the corpus itself (build.py): a method runs its
deformable stage from there, and no linear stage is put in front of it. A dataset scored as a rigid registration
(``"registration": "rigid"``: two images of a rigid object, left where their provider put them) is the exception:
run.sh is given FIDOPT_REGISTRATION=rigid and runs its rigid stage alone, and only a method whose method.json says
``"rigid": true`` is run on it.
"""
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import psutil
import SimpleITK as sitk

from . import __version__, evaluation, fields, large, previews, published, store
from .corpus import REPOSITORY, Case, cases, descriptor, results, task

METHODS = REPOSITORY / "methods"


def method_info(method: str) -> dict:
    """methods/<name>/method.json: what the method is, the device it needs, what it applies to. A variant that the
    file describes (``variants``) adds its own keys: the datasets it was configured for, its tier, its source."""
    if method == "identity":
        return {"title": "No registration", "device": "cpu", "summary": "The zero field.", "dimensions": [2, 3], "rigid": True}
    name, _, variant = method.partition("@")
    info = json.loads((METHODS / name / "method.json").read_text())
    return {**info, **info.get("variants", {}).get(variant, {})}


def _has_masks(dataset: str) -> bool:
    """Do the dataset's cases come with a fixed image mask? Read from the repository's checksums, so without the corpus."""
    sums = REPOSITORY / "datasets" / dataset / "checksums.json"
    return sums.exists() and any(key.endswith(("/fixed_mask.ome.zarr", "/fixed_mask.nii.gz")) for key in json.loads(sums.read_text()))


def _segments_any(names: list[str], data: dict) -> bool:
    from . import structures
    return any(structures.match(data["truth"].get("labels", {}), {str(i): name for i, name in enumerate(names, 1)}).values())


def applies(method: str, dataset: str) -> bool:
    info, data = method_info(method), descriptor(dataset)
    if method == "identity" and task(data) == "synthesis":  # the source as given: the reference within one modality
        return len(set(data["modalities"])) == 1 and not data.get("channels")  # one image, not BraTS' three
    # a synthesis goes from a source to a target, in that order: a model of MR to CT makes no MR of an MR
    fits = (list(data["modalities"]) == list(info["modalities"]) if task(data) == "synthesis"
            else set(data["modalities"]) <= set(info["modalities"])) if "modalities" in info else True
    return (task(info) == task(data)
            and ("@" in method or not info.get("variants_only"))  # an app or a matcher runs only through one of its variants
            and fits
            and data.get("dimension", 3) in info.get("dimensions", [3])
            and data["anatomy"] in info.get("anatomy", [data["anatomy"]])
            and dataset in info.get("datasets", [dataset])
            and dataset not in info.get("trained_on", [])  # its weights saw this dataset's cases
            # a method that needs masks (corrField's keypoints, the lung protocols) runs where the cases have them
            and (info.get("masks") != "required" or _has_masks(dataset))
            # a segmentation method that names what it writes runs where the truth holds one of those structures
            and (task(data) != "segmentation" or "structures" not in info or _segments_any(info["structures"], data))
            # a multi-channel image (BraTS' four MR sequences) goes to a method that names the channels it reads, all among
            # the image's, and is given those, in its order (channels()); a single image to a method that reads one at most
            and (bool(info.get("channels")) and set(info["channels"]) <= set(data["channels"]) if data.get("channels")
                 else len(info.get("channels", [])) <= 1)
            # a rigid registration goes to a method that can run its rigid stage alone
            and (data.get("registration") != "rigid" or info.get("rigid", False))
            # a method that compares intensities takes one intensity space: one contrast, a CBCT being a CT on another
            # scale. Its deformable stage: "rigid": true says its rigid stage takes the dataset's modalities
            and not (info.get("monomodal") and data.get("registration") != "rigid" and (len({m.replace("cbct", "ct") for m in data["modalities"]}) > 1
                                                 or len(set(data.get("contrasts", ()))) > 1)))


#: The runner of each task's KonfAI apps (methods/<runner>/run.sh); its variants (konfai_app@<App>) are the apps of
#: fidopt's repository of that task, fideus-labs/fidopt-<task>.
RUNNERS = {"registration": "konfai_app", "segmentation": "konfai_segmentation", "synthesis": "konfai_synthesis"}


def app(method: str) -> tuple[str, list[str]] | None:
    """The KonfAI app the method runs as, "<repository>:<app>", and the settings it is given (``--set``); None for a
    method without one. method.json's ``"app"`` names it ("{variant}" standing for the variant: a preset), ``"set"``
    its settings, a variant's own keys first; ``"app": null`` says a configuration has none. A setting may take the
    pair's {fixed_modality}, {moving_modality} and {registration} (rigid or deformable), which the runner fills."""
    name, _, variant = method.partition("@")
    info = method_info(method)
    task = info.get("task", "registration")
    found = info.get("app", variant if name == RUNNERS[task] else None)
    if not found or ("{variant}" in found and not variant):
        return None
    found = found.replace("{variant}", variant)
    return (found if ":" in found else f"fideus-labs/fidopt-{task}:{found}"), list(info.get("set", []))


def command(method: str) -> tuple[list[str], dict[str, str]]:
    """What runs the method, and its environment: its app, through the runner of its task (FIDOPT_APP, and
    FIDOPT_APP_SET one setting a line), or, for a method without an app or whose method.json says ``"adapter": true``
    (unless FIDOPT_RUN_APP is set: ``fidopt run --app``), its own run.sh where that is kept: the reference adapters
    are local to the machines that run the campaign, not in this repository. FIDOPT_VARIANT names the variant to either."""
    name, _, variant = method.partition("@")
    environment = {"FIDOPT_VARIANT": variant} if variant else {}
    info, found = method_info(method), app(method)
    if found and (not info.get("adapter") or os.environ.get("FIDOPT_RUN_APP") or not (METHODS / name / "run.sh").exists()):
        name = RUNNERS[info.get("task", "registration")]
        tried = os.environ.get("FIDOPT_SETTINGS", "").split()  # fidopt tune --try: NAME=VALUE pairs, after the method's own
        environment |= {"FIDOPT_APP": found[0], "FIDOPT_APP_SET": "\n".join([*found[1], *tried])}
    return [str(METHODS / name / "run.sh")], environment


def _gpu_apps() -> dict[int, float]:
    """The processes on the GPU and the MB each holds: a method's own, and whether anyone else's runs beside it."""
    try:
        listing = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    rows = [line.split(",") for line in listing.splitlines()]
    return {int(r[0]): float(r[1]) for r in rows if len(r) == 2 and r[0].strip().isdigit()}


def measure(arguments: list[str], environment: dict[str, str], log: Path, timeout: float) -> tuple[int, dict]:
    """Run the command; its wall time and the peaks of RAM and GPU memory of its whole process tree, sampled twice a
    second: a peak does not outlive its process, and the peak is what says whether a case fits a machine. A run that
    had the GPU while another process used it says so (``gpu_shared``): its memory is still its own, its time is not
    compared with others'."""
    peaks, stop, shared = {"ram_mb": 0.0, "vram_mb": 0.0}, threading.Event(), [False]
    start = time.time()
    with open(log, "w") as stream:
        process = subprocess.Popen(arguments, env=environment, stdout=stream, stderr=subprocess.STDOUT)

        def sample() -> None:
            while not stop.wait(0.5):
                try:
                    tree = [psutil.Process(process.pid), *psutil.Process(process.pid).children(recursive=True)]
                    memory = 0
                    for member in tree:
                        try:
                            memory += member.memory_info().rss
                        except psutil.Error:
                            pass  # gone between the listing and the read
                    peaks["ram_mb"] = max(peaks["ram_mb"], memory / 1e6)
                    apps, own = _gpu_apps(), {p.pid for p in tree}
                    peaks["vram_mb"] = max(peaks["vram_mb"], sum(mb for pid, mb in apps.items() if pid in own))
                    shared[0] |= bool(set(apps) & own) and bool(set(apps) - own)  # its processes on the GPU, and another's
                except psutil.Error:
                    return

        sampler = threading.Thread(target=sample, daemon=True)
        sampler.start()
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            for member in [*psutil.Process(process.pid).children(recursive=True), psutil.Process(process.pid)]:
                member.kill()
            code = -9
        stop.set()
        sampler.join(timeout=2)
    return code, {"seconds": round(time.time() - start, 2), **{k: round(v) for k, v in peaks.items()}, **({"gpu_shared": True} if shared[0] else {})}


def _launch(method: str, inputs: list[str], work: Path, gpu: str, timeout: float, more: dict | None = None) -> tuple[int, dict, Path]:
    """run.sh with these arguments and ``more`` in its environment, on the GPU given (or none): its exit code, its cost
    and its log."""
    arguments, extra = command(method)
    environment = {**os.environ, **extra, **(more or {}), "CUDA_VISIBLE_DEVICES": "" if gpu == "cpu" else gpu}
    log = work.parent / f"{work.name}.log"
    return *measure(arguments + inputs, environment, log, timeout), log


def _failed(cost: dict, code: int, log: Path, timeout: float, what: str, output: str) -> tuple[dict, None]:
    """The cost of a run that returned nothing usable, and why: the timeout, or the end of its log."""
    tail = " | ".join(log.read_text(errors="replace").strip().splitlines()[-3:])[-300:]
    reason = f"no {what} after {timeout:.0f} s" if code == -9 else tail or f"exit {code}, no {output}"
    return {**cost, "error": reason}, None


def _off_grid(output: sitk.Image, image: sitk.Image, name: str) -> str | None:
    """Why ``output`` is not on the case image's grid, or None."""
    if output.GetSize() != image.GetSize() or not np.allclose(output.GetSpacing(), image.GetSpacing(), rtol=1e-4):
        return f"{name} is not on the image's grid: {output.GetSize()} for {image.GetSize()}"
    return None


def register(method: str, case: Case, work: Path, gpu: str, timeout: float) -> tuple[dict, sitk.Image | None]:
    """The method's field on the case, with what it cost; the cost and an error when it returns none. On a large case
    the method is given the stores or the levels it can hold (large.inputs) and returns a field that covers the fixed
    image; the zero field is on its coarsest level."""
    fixed = large.grid(case.fixed) if case.large else store.read(case.fixed)
    if method == "identity":
        return {}, fields.zero(large.read(case.fixed, -1) if case.large else fixed)
    modalities = descriptor(case.dataset)["modalities"]
    given = work.parent / f"{work.name}_inputs"  # a method reads NIfTI: a store's image is written there for it
    images = large.inputs(case, given, method_info(method)) if case.large else \
        [str(store.nifti(path, given) or "") for path in (case.fixed, case.moving, case.fixed_mask, case.moving_mask)]
    rigid = {"FIDOPT_REGISTRATION": "rigid"} if descriptor(case.dataset).get("registration") == "rigid" else {}
    code, cost, log = _launch(method, [*images[:2], str(work), *modalities, *images[2:]], work, gpu, timeout, rigid)
    if code == 0 and (work / "DVF.nii.gz").exists():
        try:
            return cost, fields.read(work / "DVF.nii.gz", fixed, coarse=case.large)
        except ValueError as error:
            return {**cost, "error": str(error)}, None
    return _failed(cost, code, log, timeout, "field", "DVF.nii.gz")


def channels(path, have: list[str], want: list[str], folder: Path) -> Path:
    """What a method reads of a multi-channel image: the channels it names (``want``, of the image's ``have``), in its
    order, written as NIfTI in ``folder``, one channel as a scalar image; the image as it is when it reads them all."""
    if not have or not want or list(want) == list(have):  # a method that names no channels reads the image as it is
        return store.nifti(path, folder)
    image, out = store.read(path), folder / f"{'_'.join(want)}.nii.gz"
    folder.mkdir(parents=True, exist_ok=True)
    picked = [sitk.VectorIndexSelectionCast(image, have.index(name)) for name in want]
    sitk.WriteImage(picked[0] if len(picked) == 1 else sitk.Compose(picked), str(out))
    return out


def segment(method: str, case: Case, work: Path, gpu: str, timeout: float, own: bool = False) -> tuple[dict, sitk.Image | None]:
    """The method's label map on the case, written in the dataset's label ids: the contract gives the image, the
    folder, the modality and the mask, and takes back SEG.nii.gz with terminology.json (the method's own ids and
    names); the names are matched with the dataset's (structures.match) and the map rewritten. A structure the
    method does not produce is background, and scores 0. With ``own`` the map as the method wrote it is kept beside,
    SEG_own.nii.gz (fidopt compare holds a port to it)."""
    from . import structures
    given = work.parent / f"{work.name}_inputs"
    image = channels(case.image, descriptor(case.dataset).get("channels", []), method_info(method).get("channels", []), given)
    inputs = [str(image), str(work), descriptor(case.dataset)["modalities"][0], str(store.nifti(case.mask, given) or "")]
    code, cost, log = _launch(method, inputs, work, gpu, timeout)
    if code == 0 and (work / "SEG.nii.gz").exists() and (work / "terminology.json").exists():
        prediction = store.read(work / "SEG.nii.gz")
        if own:
            shutil.copy(work / "SEG.nii.gz", work / "SEG_own.nii.gz")
        if error := _off_grid(prediction, store.read(case.image), "SEG.nii.gz"):
            return {**cost, "error": error}, None
        matches = structures.match(descriptor(case.dataset)["truth"]["labels"], json.loads((work / "terminology.json").read_text()))
        cost["structures"] = sum(bool(ids) for ids in matches.values())
        remapped = sitk.GetImageFromArray(structures.remap(sitk.GetArrayFromImage(prediction).astype(np.int64), matches).astype(np.int32))
        remapped.CopyInformation(prediction)
        sitk.WriteImage(remapped, str(work / "SEG.nii.gz"))  # kept in the dataset's ids
        return cost, remapped
    return _failed(cost, code, log, timeout, "segmentation", "SEG.nii.gz with terminology.json")


def synthesize(method: str, case: Case, work: Path, gpu: str, timeout: float) -> tuple[dict, sitk.Image | None]:
    """The method's synthetic image on the case: the contract gives the image, the folder, the source and the target
    modalities and the mask, and takes back SYN.nii.gz on the image's grid, in the target modality's units. ``identity``
    is the source as given, where both modalities are one."""
    if method == "identity":
        return {}, store.read(case.image, sitk.sitkFloat32)
    given = work.parent / f"{work.name}_inputs"
    image = channels(case.image, descriptor(case.dataset).get("channels", []), method_info(method).get("channels", []), given)
    inputs = [str(image), str(work), *descriptor(case.dataset)["modalities"], str(store.nifti(case.mask, given) or "")]
    code, cost, log = _launch(method, inputs, work, gpu, timeout)
    if code == 0 and (work / "SYN.nii.gz").exists():
        synthetic = store.read(work / "SYN.nii.gz", sitk.sitkFloat32)
        if error := _unfit(synthetic, case, "SYN.nii.gz"):
            return {**cost, "error": error}, None
        return cost, synthetic
    return _failed(cost, code, log, timeout, "synthetic image", "SYN.nii.gz")


def _unfit(result: sitk.Image, case: Case, name: str) -> str | None:
    """Why a label map or a synthetic image cannot be scored: off the case image's grid, or a value that is not finite."""
    return _off_grid(result, store.read(case.image), name) or \
        (None if np.isfinite(sitk.GetArrayViewFromImage(result)).all() else f"{name} holds non-finite values")


#: What a method returns on a case of each task, as a refusal names it.
RESULTS = {"registration": "field", "segmentation": "label map", "synthesis": "synthetic image"}


def submitted(case: Case, folder: Path, voxels: bool) -> tuple[dict, sitk.Image | None]:
    """The result someone computed for the case, <folder>/<case>.nii.gz (a case <pair>/<side> as <pair>__<side>): a
    registration's field, or with ``voxels`` a Learn2Reg displacement (voxels along the index axes, as [i, j, k, 3]
    or as a vector image); a segmentation's label map in the dataset's label ids (``truth.labels``) or a synthesis's
    image in the target modality, either on the case image's grid."""
    path, kind = folder / f"{case.slug}.nii.gz", task(descriptor(case.dataset))
    if not path.exists():
        return {"error": f"no {RESULTS[kind]} submitted"}, None
    try:
        if kind != "registration":
            result = store.read(path, sitk.sitkFloat32)
            if error := _unfit(result, case, path.name):
                raise ValueError(error)
            values = sitk.GetArrayViewFromImage(result)
            if kind == "segmentation" and not np.array_equal(values, np.round(values)):
                raise ValueError(f"{path.name} is not a label map: it holds values that are not whole")
            return {}, sitk.Cast(result, sitk.sitkInt32) if kind == "segmentation" else result
        fixed = large.grid(case.fixed) if case.large else store.read(case.fixed)
        if not voxels:
            return {}, fields.read(path, fixed, coarse=case.large)
        if case.large:  # on a grid of its own: in voxels of which grid?
            raise ValueError(f"{path}: a large case takes a field in mm, not in voxels.")
        image = store.read(path)
        array = sitk.GetArrayFromImage(image)  # (3, k, j, i) for a 4D file, (k, j, i, 3) for a vector image
        array = array.transpose(3, 2, 1, 0) if image.GetDimension() == 4 else array.transpose(2, 1, 0, 3)
        if array.shape != (*fixed.GetSize(), 3) or not np.isfinite(array).all():
            raise ValueError(f"{path}: a finite displacement of shape {(*fixed.GetSize(), 3)} is expected, got {array.shape}.")
        return {}, fields.from_voxels(array, fixed)
    except (ValueError, RuntimeError) as error:
        return {"error": str(error)[-300:]}, None


def built(case: Case) -> str | None:
    """What the case was built as: a digest of the checksums the repository records for its files (those of the
    dataset it takes its cases from), or None when none are recorded. A row keeps it; a row of another build is
    stale and its case is run again."""
    folder = REPOSITORY / "datasets" / case.folder.parent.name
    for file in ("checksums.json", "checksums_development.json"):
        sums = json.loads((folder / file).read_text()) if (folder / file).exists() else {}
        mine = sorted((k, v) for k, v in sums.items() if k.startswith(f"{case.folder.name}/"))
        if mine:
            return hashlib.sha256(json.dumps(mine).encode()).hexdigest()[:16]
    return None


def run(method: str, dataset: str, names: list[str] | None, gpu: str, machine: str, timeout: float,
        source: Path | None = None, voxels: bool = False, images: bool = False, scout: dict | None = None,
        again: bool = False) -> Path:
    """Append the missing cases to results/<machine>/<method>/<dataset>.json, and run again a case whose row comes
    from another build of it (``built``). The fields are computed (or, with
    ``source``, read from that folder) case by case and kept under $FIDOPT_WORK, then the dataset is evaluated in
    one run and the rows written; a run interrupted before that resumes from the fields it kept, and a failed case is
    a row too. With ``images``, a case whose preview image is missing is run again and its row replaced: the image
    and the scores of a result then come from one run. With ``scout`` (scout.options), each scored output is also
    inspected by KonfAI Scout before it is discarded, its report beside the rows (scout.py). With ``again``, every case
    asked for runs again, its row and what an interrupted run kept of it dropped: the method may have changed since."""
    if scout:
        import konfai_scout  # noqa: F401  # a missing Scout fails here, before the cases run, not after
    if not source and not applies(method, dataset):
        raise SystemExit(f"{method} does not apply to {dataset} (its method.json names the modalities and anatomy it takes)")
    path = results() / machine / method / f"{dataset}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    # a method and machine's rows carry on from what they published: a published case is not run again
    rows = json.loads(path.read_text()) if path.exists() else list(published.rows(dataset).get((method, machine), {}).values())
    from .tasks import TASKS, of  # here, not at the top: tasks binds this module's routes
    task, wanted = of(descriptor(dataset)), cases(dataset, names)
    now = {case.name: built(case) for case in wanted}
    # a row of another build of its case is stale, and so is a row that does not say its build: nothing proves it
    # is of this one (rows from before builds were recorded were checked against git and dropped on 2026-10-21)
    done = set() if again else {row["case"] for row in rows if row.get("built") == now.get(row["case"])}
    if images:  # a preview is kept for a case that is not large and did not fail
        ordinary = {case.name for case in wanted if not case.large}
        done = {r["case"] for r in rows if r["case"] in done and ("error" in r or r["case"] not in ordinary
                or previews.kept(Case(dataset, r["case"], Path()), method))}
    # the site shows every segmentation and synthesis it scores: a row made before its result image was is run again
    if os.environ.get("FIDOPT_RESULT_IMAGES") and task is not TASKS["registration"] and \
            (imaged := previews.imaged(machine, method, dataset)) is not None:
        whole = {case.name for case in wanted if not case.large}  # a large case keeps no result image
        done = {r["case"] for r in rows if r["case"] in done and ("error" in r or r["case"] not in whole or r["case"] in imaged)}
    scratch = Path(os.environ.get("FIDOPT_WORK", tempfile.gettempdir()))
    kept = scratch / "fidopt-runs" / f"{machine}__{method}__{dataset}"
    pending = [case for case in wanted if case.name not in done]
    for case in pending if again else []:
        shutil.rmtree(kept / case.slug, ignore_errors=True)
    costs: dict[str, dict] = {}
    # an app's first run on a machine fetches its code, its weights and its environment: once, on a case, not timed
    app = None if source or not (METHODS / method.partition("@")[0] / "method.json").exists() else command(method)[1].get("FIDOPT_APP")
    warm = scratch / "fidopt-warm" / hashlib.sha1(app.encode()).hexdigest()[:16] if app else None
    for case in pending:
        work = kept / case.slug
        if (work / "cost.json").exists():  # computed by a run interrupted before its evaluation
            costs[case.name] = json.loads((work / "cost.json").read_text())
            continue
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        if warm and not warm.exists():
            task.produce(method, case, work, gpu, timeout)
            warm.parent.mkdir(exist_ok=True)
            warm.write_text(app)
            shutil.rmtree(work)
            work.mkdir(parents=True)
        cost, field = submitted(case, source, voxels) if source else task.produce(method, case, work, gpu, timeout)
        if case.large and (case.labels or case.other_labels):  # the level its labels are scored at, the same for every method
            cost["labels_level"] = large.labels_level(case)
        if field is not None:
            if not (work / task.output).exists():  # the zero field, or a field read from elsewhere
                sitk.WriteImage(field, str(work / task.output))
            cost["spacing"] = [round(s, 6) for s in field.GetSpacing()]
            if not case.large:  # previews of a large case: not yet
                task.preview(case, method, field)  # only where FIDOPT_PREVIEWS names a folder
        else:
            (work / task.output).unlink(missing_ok=True)
        log = kept / f"{case.slug}.log"
        if "error" in cost and log.exists():  # a failure is what has to be read
            (scratch / "fidopt-logs").mkdir(exist_ok=True)
            log.replace(scratch / "fidopt-logs" / f"{method}__{dataset}__{case.slug}.log")
        (work / "cost.json").write_text(json.dumps(cost))
        costs[case.name] = cost
    outputs = {case: kept / case.slug / task.output for case in pending if (kept / case.slug / task.output).exists()}
    scored, record = task.evaluate(dataset, outputs, gpu) if outputs else ({}, "")
    described = (METHODS / method.partition("@")[0] / "method.json").exists()
    version = method_info(method).get("version") if described else None
    through = command(method)[1].get("FIDOPT_APP") if described else None  # the app that produced the rows, if one did
    for case in pending:
        row = {"case": case.name, **costs[case.name], **scored.get(case.name, {}), **({"built": now[case.name]} if now[case.name] else {})}
        row.update(**({"version": version} if version else {}), **({"app": through} if through else {}),
                   fidopt=__version__, date=datetime.date.today().isoformat())
        rows = [r for r in rows if r["case"] != case.name] + [row]
        shown = {k: v for k, v in row.items() if k not in ("per_label", "labels", "spacing")}
        print(json.dumps({"method": method, "dataset": dataset, **shown}), flush=True)
        try:  # the site's result image, where FIDOPT_RESULT_IMAGES names a folder
            previews.result(row, case, method, dataset, machine, kept / case.slug / task.output)
        except Exception as error:  # an image for the site never costs the row
            print(f"no result image for {case.name}: {error}", flush=True)
    if pending:
        path.write_text(json.dumps(rows, indent=1) + "\n")
    if record:  # how the rows were scored: KonfAI's resolved Evaluation.yml of the latest run, beside them
        path.with_name(f"{dataset}.evaluation.yml").write_text(record)
    if scout:  # the visual inspection, while the outputs exist: beside the rows, never in them
        from . import scout as scouting
        # an inspection that raised leaves the outputs kept: the next --scout run inspects those its rows skip
        seen, ran = scouting.reported(dataset, method, machine), {case.name for case in pending}
        todo = {case: out for case in wanted if (out := kept / case.slug / task.output).exists()
                and (case.name in ran or case.name not in seen)}
        if todo:
            scouting.inspect_outputs(dataset, todo, {r["case"]: r for r in rows}, method, machine, scout)
    shutil.rmtree(kept, ignore_errors=True)
    return path
