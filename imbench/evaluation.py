"""What a method's output is worth on a case, measured by KonfAI's evaluator.

One evaluation per task, made of blocks, one per kind of truth; a case takes the blocks its truth has. The outputs
and the truth are staged as KonfAI reads them, one folder per case and one file per group, next to what the
evaluation derives from them (the fixed image's body, the fixed landmarks carried by the field), and KonfAI writes
the resolved ``Evaluation.yml`` beside its metric report: that file is the record of how the rows were scored.

Registration: the moving labels warped by the field against the fixed labels (Dice, HD95), the fixed landmarks
carried by the field against the moving landmarks (TRE, and rTRE, the TRE over the diagonal of the fixed image as
ANHIR divides it, to compare datasets of other units and sizes), and the field's own regularity (SDlogJ, folds), over
the whole field, inside the body and inside the fixed mask. Where Learn2Reg defines a metric, the criterion computes
it as the organisers' code does (``konfai.metric.measure``). A 2D case takes the same blocks: the criteria read 2D
maps and fields as they are, and a 2D landmark is staged at z = 0.
"""
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from . import fields, large
from .corpus import Case, descriptor

#: The labels scored on a dataset, per label set: the descriptor's, or every label its fixed maps hold.
_LABELS: dict[tuple[str, str], list[int]] = {}


def labels(dataset: str, cases: list[Case], suffix: str = "") -> list[int]:
    """The dataset's label list for a set (``""`` the labels, ``"_<set>"`` another set): ``"labels"`` in the
    descriptor for the main set, otherwise the labels the fixed maps of the set hold, read once."""
    if (dataset, suffix) not in _LABELS:
        info = descriptor(dataset)
        held: set[int] = set()
        if not suffix and "labels" in info:
            held = {int(k) for k in info["labels"]}
        else:
            for case in cases:
                pair = case.labels if not suffix else case.other_labels.get(suffix[1:])
                if pair:
                    held |= {int(v) for v in np.unique(sitk.GetArrayFromImage(sitk.ReadImage(str(pair[0]))))}
        _LABELS[(dataset, suffix)] = sorted(held - {0})
    return _LABELS[(dataset, suffix)]


def _stage(source: Path, destination: Path) -> None:
    """The image written uncompressed: KonfAI reads a compressed file whole for every region it serves."""
    sitk.WriteImage(sitk.ReadImage(str(source)), str(destination), False)


def _landmarks(path: Path, points: np.ndarray) -> None:
    """Points as the fiducial file KonfAI reads: one ``id,x,y,z`` row each, LPS; a 2D point has z = 0."""
    points = np.pad(points, ((0, 0), (0, 3 - points.shape[1])))
    rows = "\n".join(f"F-{i + 1},{x:.6f},{y:.6f},{z:.6f}" for i, (x, y, z) in enumerate(points))
    path.write_text(f"# Markups fiducial file version = 4.6\n# CoordinateSystem = LPS\n# columns = id,x,y,z\n{rows}\n")


def stage(case: Case, field: Path, folder: Path, coarse: bool = False) -> None:
    """One case's folder for KonfAI: the field, the truth and what the evaluation derives from them. A ``coarse``
    field, a large image's on a grid of its own (large.py, whose case has its fixed image on that grid), is read at
    the landmarks as ITK reads it, out to the edges of its voxels."""
    folder.mkdir(parents=True)
    _stage(field, folder / "DVF.mha")
    fixed = sitk.ReadImage(str(case.fixed))
    body = sitk.Cast(sitk.OtsuThreshold(sitk.Cast(fields.grey(fixed), sitk.sitkFloat32), 0, 1), sitk.sitkUInt8)
    sitk.WriteImage(body, str(folder / "BODY.mha"), False)
    sitk.WriteImage(body * 0 + 1, str(folder / "ONES.mha"), False)  # the mask of the whole field
    if case.fixed_mask:
        _stage(case.fixed_mask, folder / "FIXED_MASK.mha")
    sets = {"": case.labels, **{f"_{name}": pair for name, pair in case.other_labels.items()}}
    for suffix, pair in sets.items():
        if pair:
            fixed_labels, moving_labels = (sitk.ReadImage(str(p)) for p in pair)
            # Learn2Reg's rule: a label one of the two maps lacks is not scored. The evaluator scores the labels the
            # reference holds, so those the moving map lacks are taken out of the fixed map here.
            held = np.unique(sitk.GetArrayViewFromImage(moving_labels))
            array = sitk.GetArrayFromImage(fixed_labels)
            array[~np.isin(array, held)] = 0
            # 8-bit labels where they fit, 32-bit otherwise: torch has no masked fill for the 16-bit unsigned maps
            dtype = sitk.sitkUInt8 if max(int(array.max()), int(held.max())) < 256 else sitk.sitkInt32
            shared = sitk.GetImageFromArray(array)
            shared.CopyInformation(fixed_labels)
            sitk.WriteImage(sitk.Cast(shared, dtype), str(folder / f"FIXED_LABELS{suffix}.mha"), False)
            sitk.WriteImage(sitk.Cast(moving_labels, dtype), str(folder / f"MOVING_LABELS{suffix}.mha"), False)
            shutil.copy(folder / f"MOVING_LABELS{suffix}.mha", folder / f"UNWARPED_LABELS{suffix}.mha")  # left where it is: the "before"
    if case.landmarks:
        fixed_points, moving_points = (np.loadtxt(p, delimiter=",", ndmin=2) for p in case.landmarks)
        moved, inside = fields.at_points(sitk.ReadImage(str(field)), fixed_points, "nearest" if coarse else "constant")
        # a landmark whose nearest voxel is outside the field is left out, as the official code leaves it
        _landmarks(folder / "FIXED_LANDMARKS.fcsv", fixed_points[inside])
        _landmarks(folder / "MOVING_LANDMARKS.fcsv", moving_points[inside])
        _landmarks(folder / "MOVED_LANDMARKS.fcsv", (fixed_points + moved)[inside])


def blocks(dataset: str, cases: list[Case], warped: Path, coarse: bool = False) -> tuple[tuple[dict, dict], tuple[dict, dict]]:
    """KonfAI's ``(metrics, transforms)`` for the dataset, in two runs: the volumes, streamed in patches under the
    memory budget (the field's regularity, the moving labels warped through the field and saved under ``warped``,
    their Dice), then the small things (HD95 on the saved warped labels, which needs whole surfaces; the landmarks).
    A dataset takes the blocks its cases' truth has: a group no case holds is refused by the evaluator. With
    ``coarse`` fields (a large dataset) the labels are warped onto the fixed labels' grid, their level, the field read
    on its own."""
    from konfai.data.transform import Resample, Save
    from konfai.metric.measure import TRE, Dice, HausdorffDistance, Jacobian

    masks = {"ONES": "", "BODY": "_body"}
    if any(case.fixed_mask for case in cases):
        masks["FIXED_MASK"] = "_mask"
    volumes: dict = {"DVF": {";".join(masks): [Jacobian(names=list(masks.values()))]}}
    transforms: dict = {}
    small: dict = {}
    sets = ([""] if any(case.labels for case in cases) else []) + [f"_{name}" for case in cases for name in case.other_labels]
    for suffix in dict.fromkeys(sets):
        scored = labels(dataset, cases, suffix)
        volumes[f"MOVING_LABELS{suffix}"] = {f"FIXED_LABELS{suffix}": [Dice(scored)]}
        volumes[f"UNWARPED_LABELS{suffix}"] = {f"FIXED_LABELS{suffix}": [Dice(scored)]}
        # onto the field's grid, the fixed image's: a moving map on its own grid is scored there, as the protocol says
        grid = f"FIXED_LABELS{suffix}" if coarse else "DVF"
        transforms[f"MOVING_LABELS{suffix}"] = [Resample(reference="{case}", reference_group=grid, field_group="DVF", interpolation="nearest"),
                                                Save(f"{warped}:mha", f"WARPED_LABELS{suffix}")]
        # the "before" on the same grid, through no field: what the zero field gives
        transforms[f"UNWARPED_LABELS{suffix}"] = [Resample(reference="{case}", reference_group=grid, interpolation="nearest")]
        small[f"WARPED_LABELS{suffix}"] = {f"FIXED_LABELS{suffix}": [HausdorffDistance(95.0, scored)]}
    if any(case.landmarks for case in cases):
        small["MOVED_LANDMARKS"] = {"MOVING_LANDMARKS": [TRE()]}
        small["FIXED_LANDMARKS"] = {"MOVING_LANDMARKS": [TRE()]}
    return (volumes, transforms), (small, {})


#: KonfAI's metric key -> the row's key, for the keys that are one number.
_KEYS = {"MOVED_LANDMARKS:MOVING_LANDMARKS:TRE": "tre", "FIXED_LANDMARKS:MOVING_LANDMARKS:TRE": "tre_before"}


def rows(report: dict) -> dict[str, dict]:
    """The metric report of KonfAI (``{metric key: {case: value}}``) as one row per case, under the benchmark's
    keys: a label set's keys carry its suffix (``dice_<set>``), HD95 is the mean over the labels the warp kept and
    ``labels_lost`` counts the others, the landmark error's 95th percentile comes from the per-landmark values."""
    out: dict[str, dict] = {}
    per_case = report["case"]
    for key, values in per_case.items():
        parts = key.split(":")
        output, metric = parts[0], parts[2]
        # MOVING_LABELS: warped in the run; WARPED_LABELS: the saved warped map; UNWARPED_LABELS: the "before"
        suffix = output.removeprefix("MOVING_LABELS").removeprefix("UNWARPED_LABELS").removeprefix("WARPED_LABELS")
        for case, value in values.items():
            row = out.setdefault(case, {})
            if key in _KEYS:
                row[_KEYS[key]] = value
            elif len(parts) == 4 and metric == "Jacobian":
                row[parts[3]] = value  # sdlogj, folds, sdlogj_body, folds_body, sdlogj_mask, folds_mask
            elif len(parts) == 3 and metric == "Dice":
                # a null is the evaluator's NaN: a set whose labels the two maps do not share scores nothing
                row["dice_before" + suffix if output.startswith("UNWARPED") else "dice" + suffix] = float("nan") if value is None else value
                row.setdefault("per_label" + suffix, {})
            elif len(parts) == 4 and metric in ("Dice", "HausdorffDistance") and not output.startswith("UNWARPED"):
                label = parts[3]
                if value is not None and not np.isnan(value):
                    entry = row.setdefault("per_label" + suffix, {}).setdefault(label, [None, None])
                    entry[0 if metric == "Dice" else 1] = value
            elif len(parts) == 4 and metric == "TRE" and output == "MOVED_LANDMARKS":
                row.setdefault("_errors", []).append(value)
    for row in out.values():
        for suffix in {k[len("per_label"):] for k in row if k.startswith("per_label")}:
            per_label = row["per_label" + suffix]
            row["labels" + suffix] = sorted(int(k) for k in per_label)
            distances = [v[1] for v in per_label.values() if v[1] is not None and np.isfinite(v[1])]
            row["hd95" + suffix] = float(np.mean(distances)) if distances else float("nan")
            row["labels_lost" + suffix] = sum(v[1] is None or not np.isfinite(v[1]) for v in per_label.values())
            row["per_label" + suffix] = {k: [round(v[0], 5) if v[0] is not None else None, round(v[1], 4) if v[1] is not None and np.isfinite(v[1]) else None]
                                         for k, v in sorted(per_label.items(), key=lambda item: int(item[0]))}
        if "_errors" in row:
            errors = np.array(row.pop("_errors"))
            row["tre_p95"], row["landmarks"] = float(np.percentile(errors, 95)), int(len(errors))
    return out


def evaluate(dataset: str, outputs: dict[Case, Path], gpu: str = "cpu") -> tuple[dict[str, dict], str]:
    """The rows of these cases' fields, scored by KonfAI in a scratch workspace, and the resolved evaluation
    configuration KonfAI wrote: the record of how they were scored."""
    import konfai

    cases = list(outputs)
    coarse = any(case.large for case in cases)
    with tempfile.TemporaryDirectory(prefix="imbench_eval_", dir=os.environ.get("IMBENCH_WORK")) as scratch:
        work = Path(scratch)
        # a large case as an ordinary one, at the levels its field is scored at
        staged = {large.scored(case, field, work / "Levels") if case.large else case: field for case, field in outputs.items()}
        for case, field in staged.items():
            stage(case, field, work / "Dataset" / case.name, coarse)
        volumes, small = blocks(dataset, list(staged), work / "Warped", coarse)
        options = {"memory_budget": os.environ.get("IMBENCH_MEMORY", "auto")}  # the patches' budget, per process
        report: dict = {"case": {}}
        records = []
        for name, (metrics, transforms), datasets in (("volumes", volumes, [work / "Dataset"]), ("small", small, [work / "Dataset", work / "Warped"])):
            if not metrics:
                continue
            result = konfai.evaluate(name, [f"{d}:a:mha" for d in datasets if d.exists()], metrics, transforms=transforms,
                                     dataset_options=options, gpu=None if gpu == "cpu" else [int(gpu)], quiet=True,
                                     evaluations_dir=work / "Evaluations")
            report["case"].update(result.metrics["TRAIN"]["case"])
            records.append((result.workspace / "Evaluator.yml").read_text())
    out = rows(report)
    for case in cases:  # ANHIR's relative error: the TRE over the length of the fixed image's diagonal
        if "tre" in out.get(case.name, {}):
            geometry = large.grid(case.fixed) if case.large else sitk.ImageFileReader()  # a store is never read whole
            if not case.large:
                geometry.SetFileName(str(case.fixed))
                geometry.ReadImageInformation()
            out[case.name]["rtre"] = out[case.name]["tre"] / float(np.linalg.norm(np.multiply(geometry.GetSize(), geometry.GetSpacing())))
    return out, "\n---\n".join(records)
