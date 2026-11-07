"""KonfAI Scout on a method's results: a visual inspection beside the rows, never in them.

    fidopt run METHOD DATASET --scout anthropic:claude-opus-5-5 --scout-allow-cloud
    fidopt tune METHOD --family NAME --try ... --scout openai --scout-base-url http://localhost:11434/v1

After the rows are scored, while the method's outputs are still on disk, each case is staged as Scout reads it (the
images as MetaImage, the field, the truth the dataset gives: labels, landmarks, the real image of a synthesis) and
inspected; the row's scores are handed to Scout as the prior evaluation. The reports land beside the rows under
``results/<machine>/<method>/<dataset>.scout/<case>/`` (report.json, report.md, the evidence images) with a
``summary.json`` of every case. The rows and the published scores are untouched: a report is a complementary
evaluation, and ``fidopt publish`` never sends one. Images of a case leave the machine only under
``--scout-allow-cloud``; a test case's evidence stays on this machine.
"""
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from . import store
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


def _image(path, folder: Path, name: str, pixel: int | None = None) -> Path:
    out = folder / f"{name}.mha"
    sitk.WriteImage(store.read(path, pixel), str(out), False)
    return out


def _points(path, folder: Path, name: str) -> Path:
    out = folder / f"{name}.fcsv"
    _landmarks(out, np.loadtxt(path, delimiter=",", ndmin=2))
    return out


def inputs(kind: str, case: Case, output: Path, folder: Path) -> dict[str, Path]:
    """The case and the method's output, by Scout's roles, staged under ``folder``."""
    folder.mkdir(parents=True, exist_ok=True)
    if kind == "registration":
        staged = {"fixed": _image(case.fixed, folder, "fixed"), "moving": _image(case.moving, folder, "moving"),
                  "field": _image(output, folder, "field")}
        if case.fixed_mask:
            staged["fixed_mask"] = _image(case.fixed_mask, folder, "fixed_mask", sitk.sitkUInt8)
        if case.labels:
            staged["fixed_labels"] = _image(case.labels[0], folder, "fixed_labels", sitk.sitkInt32)
            staged["moving_labels"] = _image(case.labels[1], folder, "moving_labels", sitk.sitkInt32)
        if case.landmarks:
            staged["fixed_landmarks"] = _points(case.landmarks[0], folder, "fixed_landmarks")
            staged["moving_landmarks"] = _points(case.landmarks[1], folder, "moving_landmarks")
        return staged
    if kind == "segmentation":
        staged = {"image": _image(case.image, folder, "image"), "prediction": _image(output, folder, "prediction", sitk.sitkInt32)}
        if case.truth_labels:
            staged["truth"] = _image(case.truth_labels, folder, "truth", sitk.sitkInt32)
        if case.mask:
            staged["mask"] = _image(case.mask, folder, "mask", sitk.sitkUInt8)
        return staged
    staged = {"source": _image(case.image, folder, "source"), "synthetic": _image(output, folder, "synthetic", sitk.sitkFloat32)}
    if case.target:
        staged["target"] = _image(case.target, folder, "target", sitk.sitkFloat32)
    if case.mask:
        staged["mask"] = _image(case.mask, folder, "mask", sitk.sitkUInt8)
    return staged


def label_names(dataset: str) -> dict[int, str]:
    truth = descriptor(dataset).get("truth", {})
    return {int(k): str(v) for k, v in truth.get("labels", {}).items()}


def inspect_outputs(dataset: str, outputs: dict[Case, Path], rows: dict[str, dict], method: str, machine: str,
                    chosen: dict, kind: str | None = None, labels: dict[int, str] | None = None) -> Path:
    """Every case of ``outputs`` inspected by Scout, its row's scores given as the prior evaluation; the reports
    under ``results/<machine>/<method>/<dataset>.scout/``, and their summaries in one ``summary.json``."""
    from konfai_scout import InspectionCase, ScoutConfig, inspect
    from konfai_scout.config import Budget

    kind = kind or task(descriptor(dataset))
    labels = label_names(dataset) if labels is None else labels
    config = ScoutConfig(provider=chosen["provider"], model=chosen.get("model"), base_url=chosen.get("base_url"),
                         mode=chosen.get("mode", "active"), allow_cloud_images=bool(chosen.get("allow_cloud_images")),
                         budget=Budget(max_tool_calls=int(chosen.get("max_tool_calls", 40))))
    root = results() / machine / method / f"{dataset}.scout"
    root.mkdir(parents=True, exist_ok=True)
    summaries = json.loads((root / "summary.json").read_text()) if (root / "summary.json").exists() else {}
    with tempfile.TemporaryDirectory(prefix="fidopt_scout_", dir=os.environ.get("FIDOPT_WORK")) as scratch:
        for case, output in outputs.items():
            row = rows.get(case.name, {})
            prior = {k: v for k, v in row.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
            notes = (f"FidOpt {kind} benchmark: dataset {dataset}, method {method}, case {case.name}. The prior evaluation "
                     "holds the row's scores as the benchmark computed them on the whole case.")
            staged = inputs(kind, case, output, Path(scratch) / case.slug)
            report = inspect(InspectionCase(kind, case.name, staged, labels=labels, evaluation=prior or None, notes=notes),
                             config, root / case.slug)
            summaries[case.name] = report.summary()
            print(json.dumps({"scout": case.name, "verdict": summaries[case.name]["verdict"],
                              "observations": len(report.observations)}), flush=True)
    (root / "summary.json").write_text(json.dumps(summaries, indent=1) + "\n")
    return root
