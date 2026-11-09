"""KonfAI Scout on a method's results: a visual inspection beside the rows, never in them.

``fidopt run`` and ``fidopt tune`` with ``--scout`` hand each scored output to Scout while it is still on disk; the
reports land under ``results/<machine>/<method>/<dataset>.scout/<case>/`` with a ``summary.json`` of every case.
The rows and the published scores are untouched. Images leave the machine only under ``--scout-allow-cloud``.
"""
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from .corpus import Case, descriptor, results, task
from .evaluation import _landmarks


def options(provider: str | None, mode: str = "active", allow_cloud: bool = False, max_calls: int = 40,
            base_url: str | None = None) -> dict | None:
    """What the CLI flags ask for, or None when no inspection was asked: ``provider`` is ``NAME`` or ``NAME:MODEL``."""
    if not provider:
        return None
    name, _, model = provider.partition(":")
    return {"provider": name, "model": model or None, "mode": mode, "allow_cloud_images": allow_cloud,
            "max_tool_calls": max_calls, "base_url": base_url}


def _points(path, folder: Path, name: str) -> Path:
    """The corpus's ``x,y,z`` CSV as the fiducial file KonfAI reads (one ``id,x,y,z`` row each, LPS)."""
    out = folder / f"{name}.fcsv"
    _landmarks(out, np.loadtxt(path, delimiter=",", ndmin=2))
    return out


def inputs(kind: str, case: Case, output: Path, folder: Path) -> dict[str, Path]:
    """The case and the method's output, by Scout's roles. Scout reads through KonfAI's dataset backends, so the
    corpus's OME-Zarr stores and a NIfTI copy are handed over as they are; only the landmarks, a bare CSV, are written
    as the fiducial file KonfAI reads, under ``folder``."""
    folder.mkdir(parents=True, exist_ok=True)
    if kind == "registration":
        staged = {"fixed": case.fixed, "moving": case.moving, "field": output}
        if case.fixed_mask:
            staged["fixed_mask"] = case.fixed_mask
        if case.labels:
            staged["fixed_labels"], staged["moving_labels"] = case.labels
        if case.landmarks:
            staged["fixed_landmarks"] = _points(case.landmarks[0], folder, "fixed_landmarks")
            staged["moving_landmarks"] = _points(case.landmarks[1], folder, "moving_landmarks")
        return staged
    if kind == "segmentation":
        staged = {"image": case.image, "prediction": output}
        if case.truth_labels:
            staged["truth"] = case.truth_labels
        if case.mask:
            staged["mask"] = case.mask
        return staged
    staged = {"source": case.image, "synthetic": output}
    if case.target:
        staged["target"] = case.target
    if case.mask:
        staged["mask"] = case.mask
    return staged


def label_names(dataset: str) -> dict[int, str]:
    truth = descriptor(dataset).get("truth", {})
    return {int(k): str(v) for k, v in truth.get("labels", {}).items()}


def _root(dataset: str, method: str, machine: str) -> Path:
    return results() / machine / method / f"{dataset}.scout"


def reported(dataset: str, method: str, machine: str) -> set[str]:
    """The cases whose report is in ``summary.json``."""
    summary = _root(dataset, method, machine) / "summary.json"
    return set(json.loads(summary.read_text())) if summary.exists() else set()


def inspect_outputs(dataset: str, outputs: dict[Case, Path], rows: dict[str, dict], method: str, machine: str,
                    chosen: dict, kind: str | None = None, labels: dict[int, str] | None = None) -> Path:
    """Every case of ``outputs`` inspected by Scout, its row's scores given as the prior evaluation; the reports
    under ``results/<machine>/<method>/<dataset>.scout/``, and their summaries in one ``summary.json``."""
    from konfai_scout import InspectionCase, ScoutConfig, inspect
    from konfai_scout.config import Budget

    kind = kind or task(descriptor(dataset))
    labels = label_names(dataset) if labels is None else labels
    config = ScoutConfig(provider=chosen["provider"], model=chosen["model"], base_url=chosen["base_url"],
                         mode=chosen["mode"], allow_cloud_images=chosen["allow_cloud_images"],
                         budget=Budget(max_tool_calls=chosen["max_tool_calls"]))
    root = _root(dataset, method, machine)
    root.mkdir(parents=True, exist_ok=True)
    summaries = json.loads((root / "summary.json").read_text()) if (root / "summary.json").exists() else {}
    for case in outputs:  # an old report does not describe the output about to be inspected
        summaries.pop(case.name, None)

    def save():
        (root / "summary.json.tmp").write_text(json.dumps(summaries, indent=1) + "\n")
        (root / "summary.json.tmp").replace(root / "summary.json")

    save()
    with tempfile.TemporaryDirectory(prefix="fidopt_scout_", dir=os.environ.get("FIDOPT_WORK")) as scratch:
        for case, output in outputs.items():
            row = rows.get(case.name, {})
            prior = {k: v for k, v in row.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
            notes = (f"FidOpt {kind} benchmark: dataset {dataset}, method {method}, case {case.name}. The prior evaluation "
                     "holds the row's scores as the benchmark computed them on the whole case.")
            staged = inputs(kind, case, output, Path(scratch) / case.slug)  # only the landmarks are written there
            report = inspect(InspectionCase(kind, case.name, staged, labels=labels, evaluation=prior or None, notes=notes),
                             config, root / case.slug)
            summaries[case.name] = report.summary()
            save()  # case by case: a later case that raises leaves the summary of those done
            print(json.dumps({"scout": case.name, "verdict": summaries[case.name]["verdict"],
                              "observations": len(report.observations)}), flush=True)
    return root
