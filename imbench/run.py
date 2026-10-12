"""Run a method on the cases of a dataset and score what it returns.

A method is a folder methods/<name>/ whose run.sh follows one contract:

    run.sh FIXED MOVING OUTDIR FIXED_MODALITY MOVING_MODALITY [FIXED_MASK] [MOVING_MASK]

and writes OUTDIR/DVF.nii.gz, the benchmark's field (see fields.py). It is given the pair, its modalities (ct, cbct,
fluorescence, fundus, microct, mr, pet, spect, us, xray, photo, chlorophyll) and the masks the dataset allows, never the ground truth. A 2D pair
comes as the provider delivers it, a colour photograph one vector a pixel: a method that needs one value a pixel makes
it itself, and one whose method.json does not name 2D in ``"dimensions"`` is not run on it.
``<name>@<variant>`` passes IMBENCH_VARIANT to run.sh (a preset, for a tool that has several); ``identity`` is the
zero field, the "no registration" row.
On a large dataset (large.py) run.sh is given the levels of the pair it can hold, or the OME-Zarr stores, and its field
may be on a coarser grid that covers the fixed image.
With IMBENCH_PREVIEWS set to a folder, each result also leaves a small image there for the site's viewer (previews.py).

Every pair of the corpus is rigidly aligned, by its provider or by the corpus itself (build.py): a method runs its
deformable stage from there, and no linear stage is put in front of it.
"""
import datetime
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

from . import __version__, evaluation, fields, large, previews
from .corpus import REPOSITORY, Case, cases, descriptor, results

METHODS = REPOSITORY / "methods"


def method_info(method: str) -> dict:
    """methods/<name>/method.json: what the method is, the device it needs, what it applies to. A variant that the
    file describes (``variants``) adds its own keys: the datasets it was configured for, its tier, its source."""
    if method == "identity":
        return {"title": "No registration", "device": "cpu", "summary": "The zero field.", "dimensions": [2, 3]}
    name, _, variant = method.partition("@")
    info = json.loads((METHODS / name / "method.json").read_text())
    return {**info, **info.get("variants", {}).get(variant, {})}


def applies(method: str, dataset: str) -> bool:
    info, data = method_info(method), descriptor(dataset)
    return (set(data["modalities"]) <= set(info.get("modalities", data["modalities"]))
            and data.get("dimension", 3) in info.get("dimensions", [3])
            and data["anatomy"] in info.get("anatomy", [data["anatomy"]])
            and dataset in info.get("datasets", [dataset])
            # a method that compares intensities takes one intensity space: one contrast, a CBCT being a CT on another scale
            and not (info.get("monomodal") and (len({m.replace("cbct", "ct") for m in data["modalities"]}) > 1
                                                 or len(set(data.get("contrasts", ()))) > 1)))


def command(method: str) -> tuple[list[str], dict[str, str]]:
    name, _, variant = method.partition("@")
    return [str(METHODS / name / "run.sh")], {"IMBENCH_VARIANT": variant} if variant else {}


def _gpu_memory(pids: set[int]) -> float:
    """MB of GPU memory held by these processes: the card's total would count someone else's job."""
    try:
        listing = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return 0.0
    rows = [line.split(",") for line in listing.splitlines()]
    return sum(float(r[1]) for r in rows if len(r) == 2 and r[0].strip().isdigit() and int(r[0]) in pids)


def measure(arguments: list[str], environment: dict[str, str], log: Path, timeout: float) -> tuple[int, dict]:
    """Run the command; its wall time and the peaks of RAM and GPU memory of its whole process tree, sampled twice a
    second: a peak does not outlive its process, and the peak is what says whether a case fits a machine."""
    peaks, stop = {"ram_mb": 0.0, "vram_mb": 0.0}, threading.Event()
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
                    peaks["vram_mb"] = max(peaks["vram_mb"], _gpu_memory({p.pid for p in tree}))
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
    return code, {"seconds": round(time.time() - start, 2), **{k: round(v) for k, v in peaks.items()}}


def register(method: str, case: Case, work: Path, gpu: str, timeout: float) -> tuple[dict, sitk.Image | None]:
    """The method's field on the case, with what it cost; the cost and an error when it returns none. On a large case
    the method is given the stores or the levels it can hold (large.inputs) and returns a field that covers the fixed
    image; the zero field is on its coarsest level."""
    fixed = large.grid(case.fixed) if case.large else sitk.ReadImage(str(case.fixed))
    if method == "identity":
        return {}, fields.zero(large.read(case.fixed, -1) if case.large else fixed)
    arguments, extra = command(method)
    modalities = descriptor(case.dataset)["modalities"]
    images = large.inputs(case, work.parent / f"{work.name}_inputs", method_info(method)) if case.large else \
        [str(case.fixed), str(case.moving), str(case.fixed_mask or ""), str(case.moving_mask or "")]
    arguments += [*images[:2], str(work), *modalities, *images[2:]]
    environment = {**os.environ, **extra, "CUDA_VISIBLE_DEVICES": "" if gpu == "cpu" else gpu}
    log = work.parent / f"{work.name}.log"
    code, cost = measure(arguments, environment, log, timeout)
    if code == 0 and (work / "DVF.nii.gz").exists():
        try:
            return cost, fields.read(work / "DVF.nii.gz", fixed, coarse=case.large)
        except ValueError as error:
            return {**cost, "error": str(error)}, None
    tail = " | ".join(log.read_text(errors="replace").strip().splitlines()[-3:])[-300:]
    reason = f"no field after {timeout:.0f} s" if code == -9 else tail or f"exit {code}, no DVF.nii.gz"
    return {**cost, "error": reason}, None


def submitted(case: Case, folder: Path, voxels: bool) -> tuple[dict, sitk.Image | None]:
    """The field someone computed for the case, <folder>/<case>.nii.gz: the benchmark's field, or with ``voxels`` a
    Learn2Reg displacement (voxels along the index axes, as [i, j, k, 3] or as a vector image)."""
    path = folder / f"{case.name}.nii.gz"
    if not path.exists():
        return {"error": "no field submitted"}, None
    fixed = large.grid(case.fixed) if case.large else sitk.ReadImage(str(case.fixed))
    try:
        if not voxels:
            return {}, fields.read(path, fixed, coarse=case.large)
        if case.large:  # on a grid of its own: in voxels of which grid?
            raise ValueError(f"{path}: a large case takes a field in mm, not in voxels.")
        image = sitk.ReadImage(str(path))
        array = sitk.GetArrayFromImage(image)  # (3, k, j, i) for a 4D file, (k, j, i, 3) for a vector image
        array = array.transpose(3, 2, 1, 0) if image.GetDimension() == 4 else array.transpose(2, 1, 0, 3)
        if array.shape != (*fixed.GetSize(), 3) or not np.isfinite(array).all():
            raise ValueError(f"{path}: a finite displacement of shape {(*fixed.GetSize(), 3)} is expected, got {array.shape}.")
        return {}, fields.from_voxels(array, fixed)
    except (ValueError, RuntimeError) as error:
        return {"error": str(error)[-300:]}, None


def run(method: str, dataset: str, names: list[str] | None, gpu: str, machine: str, timeout: float,
        source: Path | None = None, voxels: bool = False, images: bool = False) -> Path:
    """Append the missing cases to results/<machine>/<method>/<dataset>.json. The fields are computed (or, with
    ``source``, read from that folder) case by case and kept under $IMBENCH_WORK, then the dataset is evaluated in
    one run and the rows written; a run interrupted before that resumes from the fields it kept, and a failed case is
    a row too. With ``images``, a case whose preview image is missing is run again and its row replaced: the image
    and the scores of a result then come from one run."""
    if not source and not applies(method, dataset):
        raise SystemExit(f"{method} does not apply to {dataset} (its method.json names the modalities and anatomy it takes)")
    path = results() / machine / method / f"{dataset}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = json.loads(path.read_text()) if path.exists() else []
    done = {row["case"] for row in rows}
    if images:
        done = {name for name in done if previews.kept(Case(dataset, name, Path()), method)}
    scratch = Path(os.environ.get("IMBENCH_WORK", tempfile.gettempdir()))
    kept = scratch / "imbench-runs" / f"{machine}__{method}__{dataset}"
    pending = [case for case in cases(dataset, names) if case.name not in done]
    costs: dict[str, dict] = {}
    for case in pending:
        work = kept / case.name
        if (work / "cost.json").exists():  # computed by a run interrupted before its evaluation
            costs[case.name] = json.loads((work / "cost.json").read_text())
            continue
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        cost, field = submitted(case, source, voxels) if source else register(method, case, work, gpu, timeout)
        if case.large and (case.labels or case.other_labels):  # the level its labels are scored at, the same for every method
            cost["labels_level"] = large.labels_level(case)
        if field is not None:
            if not (work / "DVF.nii.gz").exists():  # the zero field, or a field read from elsewhere
                sitk.WriteImage(field, str(work / "DVF.nii.gz"))
            cost["spacing"] = [round(s, 6) for s in field.GetSpacing()]
            if not case.large:  # previews of a large case: not yet
                previews.write(case, method, field)  # only where IMBENCH_PREVIEWS names a folder
        else:
            (work / "DVF.nii.gz").unlink(missing_ok=True)
        log = kept / f"{case.name}.log"
        if "error" in cost and log.exists():  # a failure is what has to be read
            (scratch / "imbench-logs").mkdir(exist_ok=True)
            log.replace(scratch / "imbench-logs" / f"{method}__{dataset}__{case.name}.log")
        (work / "cost.json").write_text(json.dumps(cost))
        costs[case.name] = cost
    fields_kept = {case: kept / case.name / "DVF.nii.gz" for case in pending if (kept / case.name / "DVF.nii.gz").exists()}
    scored = evaluation.evaluate(dataset, fields_kept, gpu)[0] if fields_kept else {}
    version = method_info(method).get("version") if (METHODS / method.partition("@")[0] / "method.json").exists() else None
    for case in pending:
        row = {"case": case.name, **costs[case.name], **scored.get(case.name, {})}
        row.update(**({"version": version} if version else {}), imbench=__version__, date=datetime.date.today().isoformat())
        rows = [r for r in rows if r["case"] != case.name] + [row]
        shown = {k: v for k, v in row.items() if k not in ("per_label", "labels", "spacing")}
        print(json.dumps({"method": method, "dataset": dataset, **shown}), flush=True)
    if pending:
        path.write_text(json.dumps(rows, indent=1) + "\n")
    shutil.rmtree(kept, ignore_errors=True)
    return path
