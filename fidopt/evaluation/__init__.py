"""What a method's output is worth on a case, measured by KonfAI's evaluator.

One evaluation per task, ``evaluation/<task>.yml``, made of blocks, one per kind of truth; a dataset takes the blocks
its cases' truth has, filled with the values its descriptor gives. The outputs and the truth are staged as they are
stored, one folder per case and one file per group, and what is derived from them (the body of an image, the
landmarks carried by the field, Learn2Reg's shared labels) is a stage of the evaluation, in KonfAI. fidopt writes
KonfAI's ``Evaluation.yml`` and runs ``konfai EVALUATION`` on it; the file KonfAI writes back, every default
resolved, is the record of how the rows were scored.

Registration: the moving labels warped by the field against the fixed labels (Dice, HD95), the fixed landmarks
carried by the field against the moving landmarks (TRE, and rTRE, the TRE over the diagonal of the fixed image as
ANHIR divides it, to compare datasets of other units and sizes), and the field's own regularity (SDlogJ, folds), over
the whole field, inside the body and inside the fixed mask. Where Learn2Reg defines a metric, the criterion computes
it as the organizers' code does (``konfai.metric.measure``). A 2D case takes the same blocks: the criteria read 2D
maps and fields as they are, and a 2D landmark is staged at z = 0.
"""
import contextlib
import glob
import hashlib
import json
import os
import re
import shutil
import string
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import yaml

from ..corpus import large, store, structures, Case, descriptor, root

#: The evaluation of each task, as KonfAI's evaluator runs it: ``evaluation/<task>.yml``.
EVALUATIONS = Path(__file__).parent


def _fill(node, values: dict):
    """The template's ``${name}`` filled from ``values``: a string that is one placeholder takes the value as it is (a
    list of labels, a number), one inside a longer string its text. KonfAI's own ``{case}`` is left as it is."""
    if isinstance(node, dict):
        return {_fill(key, values): _fill(value, values) for key, value in node.items()}
    if isinstance(node, list):
        return [_fill(value, values) for value in node]
    if isinstance(node, str):
        whole = re.fullmatch(r"\$\{(\w+)\}", node)
        return values[whole[1]] if whole else string.Template(node).substitute(values)
    return node


def configuration(task: str, blocks: list[tuple[str, dict]]) -> dict[str, tuple[dict, dict]]:
    """The task's evaluation for these blocks of ``evaluation/<task>.yml``, each filled with its values: for each run,
    ``streamed`` then ``whole``, the criteria by output and target, and the groups (stored group -> group it becomes
    -> chain), shared by the runs. A criterion a block adds again to the same output and target takes KonfAI's next
    occurrence key (``SurfaceDice#2``): a block instantiated twice, a tolerance for some structures and another."""
    template = yaml.safe_load((EVALUATIONS / f"{task}.yml").read_text())
    groups: dict[str, dict] = {}
    runs: dict[str, tuple[dict, dict]] = {"streamed": ({}, groups), "whole": ({}, groups)}
    for block, values in blocks:
        filled = _fill(template[block], values)
        for stored, made in filled.get("groups", {}).items():
            groups.setdefault(stored, {}).update(made)
        for run, (metrics, _) in runs.items():
            for output, targets in filled.get(run, {}).items():
                for target, criteria in targets.items():
                    held = metrics.setdefault(output, {}).setdefault(target, {})
                    for criterion, arguments in criteria.items():
                        key, occurrence = criterion, 1
                        while key in held:
                            occurrence += 1
                            key = f"{criterion}#{occurrence}"
                        held[key] = arguments
    return runs


def _stage(source: Path, folder: Path, name: str) -> None:
    """The image as KonfAI reads it by region: a MetaImage or a store as it is, the stores in a root of their own (one
    format each), any other file written uncompressed."""
    stored = store.stored(source)
    target = folder.parents[1] / "Stores" / folder.name / f"{name}.ome.zarr" if stored else folder / f"{name}.mha"
    target.parent.mkdir(parents=True, exist_ok=True)
    if stored or source.suffix == ".mha":
        try:
            target.symlink_to(source.resolve())
        except OSError:  # Windows allows a link to an administrator, or in its developer mode
            (shutil.copytree if source.is_dir() else shutil.copyfile)(source, target)
    else:
        sitk.WriteImage(store.read(source), str(target), False)


def _landmarks(path: Path, points: np.ndarray) -> None:
    """Points as the fiducial file KonfAI reads: one ``id,x,y,z`` row each, LPS; a 2D point has z = 0."""
    points = np.pad(points, ((0, 0), (0, 3 - points.shape[1])))
    rows = "\n".join(f"F-{i + 1},{x:.6f},{y:.6f},{z:.6f}" for i, (x, y, z) in enumerate(points))
    path.write_text(f"# Markups fiducial file version = 4.6\n# CoordinateSystem = LPS\n# columns = id,x,y,z\n{rows}\n")


def stage(case: Case, field: Path, folder: Path) -> None:
    """One case's folder for KonfAI, as stored: the field, the fixed image and its mask, the label maps, the
    landmarks. What the evaluation derives from them is its own stages (evaluation/registration.yml)."""
    folder.mkdir(parents=True)
    _stage(field, folder, "DVF")
    _stage(case.fixed, folder, "FIXED")
    if case.fixed_mask:
        _stage(case.fixed_mask, folder, "FIXED_MASK")
    sets = {"": case.labels, **{f"_{name}": pair for name, pair in case.other_labels.items()}}
    for suffix, pair in sets.items():
        if pair:
            maps = [store.read(p) for p in pair]
            # 8-bit labels where they fit, 32-bit otherwise: torch has no masked fill for the 16-bit unsigned maps
            top = max(int(sitk.GetArrayViewFromImage(m).max()) for m in maps)
            dtype = sitk.sitkUInt8 if top < 256 else sitk.sitkInt32
            for side, labels_map in zip(("FIXED", "MOVING"), maps):
                sitk.WriteImage(sitk.Cast(labels_map, dtype), str(folder / f"{side}_LABELS{suffix}.mha"), False)
    if case.landmarks:
        for side, path in zip(("FIXED", "MOVING"), case.landmarks):
            _landmarks(folder / f"{side}_LANDMARKS.fcsv", np.loadtxt(path, delimiter=",", ndmin=2))


def blocks(dataset: str, cases: list[Case], warped: Path, coarse: bool = False) -> dict[str, tuple[dict, dict]]:
    """The dataset's evaluation (evaluation/registration.yml): the field's regularity always, one ``labels`` block per
    label set its cases hold, the warped maps saved under ``warped``, and the landmarks when a case has them; a group
    no case holds would be refused by the evaluator. With ``coarse`` fields (a large dataset: large.py, whose case
    has its fixed image on the field's grid) the labels are warped onto the fixed labels' grid, their level, the field
    read on its own."""
    chosen = [("field", {"mask": mask}) for mask in ("None", "BODY", *(["FIXED_MASK"] if any(c.fixed_mask for c in cases) else []))]
    sets = ([""] if any(case.labels for case in cases) else []) + [f"_{name}" for case in cases for name in case.other_labels]
    declared = sorted(map(int, descriptor(dataset).get("truth", {}).get("labels", {})))
    for suffix in dict.fromkeys(sets):
        # onto the field's grid, the fixed image's: a moving map on its own grid is scored there, as the protocol says
        chosen.append(("labels", {"set": suffix, "labels": suffix == "" and declared or "None", "warped": str(warped),
                                  "grid": f"FIXED_LABELS{suffix}" if coarse else "DVF"}))
    if any(case.landmarks for case in cases):
        chosen.append(("landmarks", {}))
    return configuration("registration", chosen)


#: KonfAI's metric key -> the row's key, for the keys that are one number.
_KEYS = {"MOVED_LANDMARKS:MOVING_LANDMARKS:TRE": "tre", "MOVED_LANDMARKS:MOVING_LANDMARKS:TRE#2": "tre_p95",
         "FIXED_LANDMARKS:MOVING_LANDMARKS:TRE": "tre_before"}
_FIELD = {"JacobianLogStd": "sdlogj", "JacobianFolding": "folds"}
_MASKS = {"None": "", "BODY": "_body", "FIXED_MASK": "_mask"}


def _kept(distances: dict, lost: int) -> dict:
    """KonfAI's HD95 of each label, less the ``lost`` labels the output lacks (MissingLabels): KonfAI scores such a
    label the grid's diagonal, longer than any distance within the grid, so they are the ``lost`` largest. A label
    lost has no distance and stays out of the mean, as one not produced."""
    gone = set(sorted(distances, key=distances.get, reverse=True)[:lost])
    return {label: value for label, value in distances.items() if label not in gone}


def _mean_hd95(kept: dict, distances: dict) -> float:
    """The mean HD95 over the labels kept; when every label is lost, over KonfAI's diagonals: the case scores the grid's
    diagonal, as BraTS scores an empty prediction, never an undefined mean."""
    return float(np.mean(list((kept or distances).values()))) if distances else float("nan")


def rows(report: dict) -> dict[str, dict]:
    """The metric report of KonfAI (``{metric key: {case: value}}``) as one row per case, under the benchmark's
    keys: a label set's keys carry its suffix (``dice_<set>``). Every value is KonfAI's: HD95 its mean over the
    labels the warp kept, ``labels_lost`` its count of the others, the landmark error's 95th percentile its own."""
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
            elif len(parts) == 3 and metric in _FIELD:
                row[_FIELD[metric] + _MASKS[parts[1]]] = value  # sdlogj, folds, sdlogj_body, folds_body, sdlogj_mask, folds_mask
            elif len(parts) == 3 and metric == "MissingLabels":
                row["labels_lost" + suffix] = int(value)
            elif len(parts) == 3 and metric == "Dice":
                # a null is the evaluator's NaN: a set whose labels the two maps do not share scores nothing
                row["dice_before" + suffix if output.startswith("UNWARPED") else "dice" + suffix] = float("nan") if value is None else value
                row.setdefault("per_label" + suffix, {})
            elif len(parts) == 4 and metric in ("Dice", "HD95") and not output.startswith("UNWARPED"):
                label = parts[3]
                if value is not None and not np.isnan(value):
                    entry = row.setdefault("per_label" + suffix, {}).setdefault(label, [None, None])
                    entry[0 if metric == "Dice" else 1] = value
            elif len(parts) == 4 and metric == "TRE" and output == "MOVED_LANDMARKS":
                row["landmarks"] = row.get("landmarks", 0) + 1
    for row in out.values():
        for suffix in {k[len("per_label"):] for k in row if k.startswith("per_label")}:
            per_label = row["per_label" + suffix]
            row["labels" + suffix] = sorted(int(k) for k in per_label)
            row.setdefault("labels_lost" + suffix, 0)  # a set whose labels the two maps do not share: nothing lost
            distances = {k: v[1] for k, v in per_label.items() if v[1] is not None}
            kept = _kept(distances, row["labels_lost" + suffix])
            for label, entry in per_label.items():  # a lost label has no distance (tables.official_case: infinite)
                entry[1] = kept.get(label)
            row["hd95" + suffix] = _mean_hd95(kept, distances)
            row["per_label" + suffix] = {k: [round(v[0], 5) if v[0] is not None else None, round(v[1], 4) if v[1] is not None and np.isfinite(v[1]) else None]
                                         for k, v in sorted(per_label.items(), key=lambda item: int(item[0]))}
    return out


def stage_segmentation(case: Case, prediction: Path, folder: Path) -> dict:
    """One case's folder for KonfAI: the method's map in the dataset's ids and the truth, both with the case's
    ignore region taken out when it has one. Returns the labels each map holds: what the truth expects, what the
    method wrote."""
    folder.mkdir(parents=True)
    ignore = sitk.GetArrayFromImage(store.read(case.ignore)) > 0 if case.ignore else None
    held = {}
    for source, name in ((prediction, "PRED"), (case.truth_labels, "TRUTH")):
        image = store.read(source)
        array = sitk.GetArrayFromImage(image).astype(np.int32)
        if ignore is not None:
            array[ignore] = 0
        held[name] = {int(v) for v in np.unique(array)} - {0}
        staged = sitk.GetImageFromArray(array.astype(np.uint8 if array.max() < 256 else np.int32))
        staged.CopyInformation(image)
        sitk.WriteImage(staged, str(folder / f"{name}.mha"), False)
    return {"present": held["TRUTH"], "written": held["PRED"]}


def tolerance(truth: dict, structure: str) -> float:
    """The surface Dice's tolerance in mm for a structure: the descriptor's ``truth.tolerance_mm``, one for all or one a
    structure by name; 1 mm where it gives none."""
    given = truth.get("tolerance_mm", 1.0)
    return float(given.get(structure, 1.0) if isinstance(given, dict) else given)


def blocks_segmentation(dataset: str) -> dict[str, tuple[dict, dict]]:
    """The dataset's evaluation (evaluation/segmentation.yml): every structure the dataset names, the surface Dice at
    its tolerance, one surface block per tolerance."""
    truth = descriptor(dataset)["truth"]
    labels = {int(k): name for k, name in truth["labels"].items()}
    within = {k: tolerance(truth, name) for k, name in labels.items()}
    surfaces = [("surface", {"tolerance_mm": mm, "labels": sorted(k for k in labels if within[k] == mm)}) for mm in sorted(set(within.values()))]
    return configuration("segmentation", [("labels", {"labels": sorted(labels)}), *surfaces])


def rows_segmentation(dataset: str, report: dict, staged: dict[str, dict]) -> dict[str, dict]:
    """One row per case: ``per_structure`` (name: [Dice, HD95, surface Dice]) over the structures the case's truth
    holds (``staged[case]["present"]``), plus any the method wrote (``"written"``) where the truth has none, at 0; ``dice`` and ``sdice`` their means,
    a structure the method did not produce at 0; ``hd95`` the mean over the structures it produced; ``structures``
    how many of the truth's it produced ``of`` how many there are, ``missing`` their names, ``spurious`` the
    structures written where the truth has none, ``absent`` those the dataset names and this case lacks. As Metrics
    Reloaded has it: a structure absent from both sides is left out, one written where absent is a false positive."""
    names = {str(k): v for k, v in descriptor(dataset)["truth"]["labels"].items()}
    out: dict[str, dict] = {}
    for key, values in report["case"].items():
        parts = key.split(":")
        metric = parts[2].partition("#")[0] if len(parts) == 4 else ""  # SurfaceDice#2: the surface Dice at another tolerance
        if metric not in ("Dice", "HD95", "SurfaceDice") or parts[3] not in names:
            continue
        for case, value in values.items():
            entry = out.setdefault(case, {"per_structure": {}})["per_structure"].setdefault(names[parts[3]], [None, None, None])
            if value is not None or entry[("Dice", "HD95", "SurfaceDice").index(metric)] is None:
                entry[("Dice", "HD95", "SurfaceDice").index(metric)] = value
    for case, row in out.items():
        per = row["per_structure"]
        held = {names[str(label)] for label in staged[case]["present"] if str(label) in names}
        wrote = {names[str(label)] for label in staged[case]["written"] if str(label) in names}
        scored = {}
        for name in names.values():
            dice, distance, surface = per.get(name, [None, None, None])
            if name in held or name in wrote:  # the evaluator's NaN where the truth has nothing: a false positive at 0
                scored[name] = [round(dice, 5) if dice is not None and not np.isnan(dice) else 0.0,
                                round(distance, 4) if name in wrote and distance is not None and np.isfinite(distance) else None,
                                round(surface, 5) if surface is not None and not np.isnan(surface) else 0.0]
        row["per_structure"] = scored
        produced = [n for n in held if scored[n][1] is not None]
        row["dice"] = float(np.mean([v[0] for v in scored.values()])) if scored else float("nan")
        row["sdice"] = float(np.mean([v[2] for v in scored.values()])) if scored else float("nan")
        row["hd95"] = float(np.mean([scored[n][1] for n in produced])) if produced else float("nan")
        row["structures"], row["of"] = len(produced), len(held)
        row["missing"] = sorted(n for n in held if n not in produced)
        row["spurious"] = sorted(n for n in scored if n not in held)
        row["absent"] = sorted(n for n in names.values() if n not in held)
    return out


def _named(report: dict, outputs: dict[Case, Path]) -> dict:
    """KonfAI's per-case values, keyed by the folder each case was staged under (its slug), under the case's name."""
    names = {case.slug: case.name for case in outputs}
    return {key: {names.get(slug, slug): value for slug, value in values.items()} for key, values in report.items()}


class _Plain(yaml.SafeDumper):
    """YAML as a person writes it: a list met twice (the labels of two criteria) is written twice, not aliased."""

    def ignore_aliases(self, data) -> bool:
        return True


def _konfai(runs: dict, outputs: dict[Case, Path], gpu: str, work: Path) -> tuple[dict, str]:
    """Each run of ``configuration`` written as KonfAI's ``Evaluation.yml`` and run by ``konfai EVALUATION`` on the case
    folders under ``Dataset``, and the maps an earlier run saved (``Warped``), the patches under the memory budget of each process:
    the per-case report under the cases' names, the cases a run left out with why (``lost``: a file it could not read, a
    group only other cases have), as rows that failed, and the files KonfAI wrote back, every default resolved, the
    record of how the rows were scored (the scratch folder written ``$WORK``)."""
    report: dict = {"case": {}, "lost": {}}
    records = []
    for name, (metrics, groups) in runs.items():
        if not metrics:
            continue
        # each group the criteria read, from the stored group the evaluation makes it from, through its chain; a
        # group without a chain says None: left out, KonfAI would give it its default normalization
        sources: dict[str, dict] = {}
        for group in sorted({*metrics, *(part for targets in metrics.values() for target in targets for part in target.split(";"))} - {"None"}):
            stored, chain = next(((s, made[group]) for s, made in groups.items() if group in made), (group, "None"))
            sources.setdefault(stored, {"groups_dest": {}})["groups_dest"][group] = {"transforms": chain}
        config = work / f"{name}.yml"
        config.write_text(yaml.dump({"Evaluator": {
            "train_name": name,
            "metrics": {output: {"targets_criterions": {target: {"criterions_loader": criteria} for target, criteria in targets.items()}}
                        for output, targets in metrics.items()},
            "Dataset": {
                "dataset_filenames": [f"{work / name}:a:{form}" for name, form in (("Dataset", "mha"), ("Stores", "omezarr"), ("Warped", "mha")) if (work / name).exists()],
                "groups_src": sources,
                "memory_budget": "auto"}}}, Dumper=_Plain, sort_keys=False))
        import torch  # a CPU build scores on the CPU whatever GPU the method ran on
        device = ["--cpu", "1"] if gpu == "cpu" or not torch.cuda.is_available() else ["--gpu", gpu]
        asked = config.read_text()
        for device in dict.fromkeys((tuple(device), ("--cpu", "1"))):  # a GPU another process filled does not cost the run
            config.write_text(asked)
            # an app a stage runs (a synthesis's geometry) takes its packages from this environment: nothing is installed
            if not (code := subprocess.run([sys.executable, "-m", "konfai.main", "EVALUATION", "-c", str(config), "-y",
                                            *([] if sys.stderr.isatty() else ["-q"]),  # a person at a terminal sees how far it is
                                            "--evaluations-dir", str(work / "Evaluations"), *device],
                                           env={**os.environ, "KONFAI_APPS_INSTALL_REQUIREMENTS": "0",
                                                **({} if gpu == "cpu" else {"CUDA_VISIBLE_DEVICES": gpu})}).returncode):  # the method's GPU (run.started)
                break
            print(f"scoring failed on the {'CPU' if '--cpu' in device else f'GPU {gpu}: again on the CPU'}", file=sys.stderr, flush=True)
        if code:
            raise SystemExit(f"the results could not be scored (konfai EVALUATION, exit {code}): what failed is said above; no row was written")
        told = json.loads((work / "Evaluations" / name / "Metric_TRAIN.json").read_text())
        report["case"].update(_named(told["case"], outputs))
        lost = {folder.name for folder in (work / "Dataset").glob("*")} - {case for values in told["case"].values() for case in values}
        report["lost"].update(_named({"error": {case: "KonfAI did not score it: " + told.get("set_aside", {}).get(case, "it lacks a group other cases have")
                                                for case in lost}}, outputs)["error"])
        records.append(config.read_text().replace(str(work.resolve()), "$WORK").replace(str(work), "$WORK"))
    return report, "---\n".join(records)


def failed(report: dict) -> dict[str, dict]:
    """The rows of the cases KonfAI left out: failures, whatever another run of the evaluation measured on them."""
    return {case: {"error": why} for case, why in report["lost"].items()}


def _evaluate(dataset: str, outputs: dict[Case, Path], gpu: str, stage, runs: dict, rows) -> tuple[dict[str, dict], str]:
    """The rows of a dataset's results, scored by KonfAI in a scratch workspace: each case staged by ``stage`` into one
    folder, the ``streamed`` and ``whole`` runs of the evaluation ``runs`` made, the report turned into rows by
    ``rows``; and the record of how they were scored."""
    with tempfile.TemporaryDirectory(prefix="fidopt_eval_", dir=os.environ.get("FIDOPT_WORK")) as scratch:
        work = Path(scratch)
        staged = {case.name: stage(case, output, work / "Dataset" / case.slug) for case, output in outputs.items()}
        report, record = _konfai(runs, outputs, gpu, work)
    return rows(dataset, report, staged) | failed(report), record


def evaluate_segmentation(dataset: str, outputs: dict[Case, Path], gpu: str = "cpu") -> tuple[dict[str, dict], str]:
    return _evaluate(dataset, outputs, gpu, stage_segmentation, blocks_segmentation(dataset), rows_segmentation)


def stage_synthesis(case: Case, synthetic: Path, folder: Path) -> dict:
    """One case's folder for KonfAI: the synthetic image, the real one, and the dataset's mask when it gives one."""
    folder.mkdir(parents=True)
    for source, name in ((synthetic, "SYN"), (case.target, "TARGET")):
        sitk.WriteImage(store.read(source, sitk.sitkFloat32), str(folder / f"{name}.mha"), False)
    if case.mask:
        sitk.WriteImage(sitk.Cast(store.read(case.mask), sitk.sitkUInt8), str(folder / "MASK.mha"), False)
    return {}


def blocks_synthesis(dataset: str, cases: list[Case], organs: Path | None = None) -> dict[str, tuple[dict, dict]]:
    """The dataset's evaluation (evaluation/synthesis.yml): inside the dataset's mask, else the real image's body; the
    dynamic range of the PSNR and the SSIM is the descriptor's ``truth.dynamic_range``, else KonfAI's for CT
    (``None`` in its configuration). The anatomy kept is left out without a folder for the real images' ``organs``."""
    truth = descriptor(dataset)["truth"]
    values = {"mask": "MASK" if any(case.mask for case in cases) else "BODY",
              "dynamic_range": "None" if truth.get("dynamic_range") is None else float(truth["dynamic_range"])}
    # the anatomy kept, segmented on both images, when the dataset asks for it
    return configuration("synthesis", [("target", values), *([("geometry", {"organs": str(organs), "reader": _reader()})] if organs else [])])


def rows_synthesis(dataset: str, report: dict, staged: dict[str, dict]) -> dict[str, dict]:
    """One row per case: ``mae`` in the target's units, ``psnr`` in dB, ``ssim``; with the geometry, ``seg_dice`` and
    ``seg_hd95``, the anatomy segmented on the synthetic image against the real one's, means over its structures."""
    keys = {("SYN", "MAE"): "mae", ("SYN", "PSNR"): "psnr", ("SYN", "SSIM"): "ssim",
            ("SYN_STRUCTURES", "Dice"): "seg_dice", ("SYN_STRUCTURES", "MissingLabels"): "lost"}
    out: dict[str, dict] = {}
    distances: dict[str, dict] = {}
    for key, values in report["case"].items():
        parts = key.split(":")
        if len(parts) == 3 and (parts[0], parts[2]) in keys:
            for case, value in values.items():
                out.setdefault(case, {})[keys[parts[0], parts[2]]] = value
        elif len(parts) == 4 and parts[0] == "SYN_STRUCTURES" and parts[2] == "HD95":
            for case, value in values.items():
                if value is not None:
                    distances.setdefault(case, {})[parts[3]] = value
    for case, row in out.items():
        if "lost" in row:
            found = distances.get(case, {})
            row["seg_hd95"] = _mean_hd95(_kept(found, int(row.pop("lost"))), found)
    return out


def _reader() -> dict:
    """The app that reads the anatomy (structures.json), at the commit apps.json gives it: KonfAI's evaluation runs it, in
    fidopt's own environment and outside the apps' sandbox."""
    from ..run import _apps_of, _fetched
    app = structures.vocabulary()["reader"]
    name = f"{app['repo_id']}:{app['model_name']}"
    found = _apps_of(None).get(name) or _fetched(name)  # never the folder of FIDOPT_APPS: its apps run in the sandbox alone
    return {**app, "repo_id": f"{app['repo_id']}@{found.parent.parent.name}"} if found else app


def _organs(cases: list[Case]) -> dict[Case, Path]:
    """Where each case's real image segmented is kept, $FIDOPT_DATA/organs/<dataset>/<case>.<digest>.mha: it is the same
    at every run. The digest is of what it depends on: the real image's own files, the app at its commit and how it is
    run, and KonfAI."""
    from importlib.metadata import version

    from ..run import stamp
    ran = [structures.vocabulary()["reader"], _reader()["repo_id"].partition("@")[2] or None, version("konfai"), version("konfai-apps")]
    return {case: root() / "organs" / case.dataset / f"{case.slug}.{hashlib.sha256(json.dumps([stamp(case.target), *ran]).encode()).hexdigest()[:16]}.mha"
            for case in cases}


def evaluate_synthesis(dataset: str, outputs: dict[Case, Path], gpu: str = "cpu", geometry: bool = True) -> tuple[dict[str, dict], str]:
    """The rows of these cases' synthetic images; without ``geometry``, the anatomy kept is not measured. The real
    images' organs of an earlier run are staged where KonfAI would save them, which it then reads; new ones are kept."""
    if not (geometry and descriptor(dataset)["truth"].get("geometry")):
        return _evaluate(dataset, outputs, gpu, stage_synthesis, blocks_synthesis(dataset, list(outputs)), rows_synthesis)
    with tempfile.TemporaryDirectory(prefix="fidopt_organs_", dir=os.environ.get("FIDOPT_WORK")) as scratch:
        kept = _organs(list(outputs))
        staged = {case: Path(scratch) / case.slug / "TARGET_STRUCTURES.mha" for case in outputs}
        for case, path in staged.items():
            with contextlib.suppress(FileNotFoundError):  # none kept, or another run replaced it a moment ago
                held = kept[case].read_bytes()
                path.parent.mkdir(parents=True)
                path.write_bytes(held)
        rows, record = _evaluate(dataset, outputs, gpu, stage_synthesis, blocks_synthesis(dataset, list(outputs), Path(scratch)), rows_synthesis)
        try:
            for case, path in staged.items():
                if not kept[case].exists() and path.exists():
                    kept[case].parent.mkdir(parents=True, exist_ok=True)
                    for old in kept[case].parent.glob(f"{glob.escape(case.slug)}.*.mha"):  # of an earlier image or app
                        old.unlink(missing_ok=True)
                    shutil.copy(path, part := kept[case].with_suffix(f".{os.getpid()}.part"))
                    part.replace(kept[case])  # whole or not there
        except OSError as error:  # a corpus this account only reads, a full disk: the rows are made all the same
            print(f"the real images' organs are not kept, and are segmented again at the next run: {error}", file=sys.stderr)
    return rows, record.replace(scratch, "$ORGANS")


def evaluate_registration(dataset: str, outputs: dict[Case, Path], gpu: str = "cpu") -> tuple[dict[str, dict], str]:
    """The rows of these cases' fields, scored by KonfAI in a scratch workspace, and the resolved evaluation
    configuration KonfAI wrote: the record of how they were scored."""
    cases = list(outputs)
    coarse = any(case.large for case in cases)
    with tempfile.TemporaryDirectory(prefix="fidopt_eval_", dir=os.environ.get("FIDOPT_WORK")) as scratch:
        work = Path(scratch)
        # a large case as an ordinary one, at the levels its field is scored at
        staged = {large.scored(case, field, work / "Levels") if case.large else case: field for case, field in outputs.items()}
        for case, field in staged.items():
            stage(case, field, work / "Dataset" / case.slug)
        report, record = _konfai(blocks(dataset, list(staged), work / "Warped", coarse), outputs, gpu, work)
    out = rows(report) | failed(report)
    for case in cases:  # ANHIR's relative error: the TRE over the length of the fixed image's diagonal
        if "tre" in out.get(case.name, {}):
            geometry = store.geometry(case.fixed)  # its size and spacing alone: an image is not read for them
            out[case.name]["rtre"] = out[case.name]["tre"] / float(np.linalg.norm(np.multiply(geometry.GetSize(), geometry.GetSpacing())))
    return out, record
