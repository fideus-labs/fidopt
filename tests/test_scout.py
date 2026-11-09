"""KonfAI Scout beside the rows: a case's output inspected, its report under results/, the rows untouched.

Synthetic cases (konfai_scout.synthetic) laid out as the corpus keeps a case; the free heuristic model, no API.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
konfai_scout = pytest.importorskip("konfai_scout")  # needs the KonfAI release that ships Scout: skipped on an older pin
from konfai_scout.synthetic import registration_case, segmentation_case  # noqa: E402

from fidopt import scout  # noqa: E402
from fidopt.corpus import Case  # noqa: E402


def _nifti(source: Path, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(sitk.ReadImage(str(source)), str(destination))
    return destination


def _csv(points: np.ndarray, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(destination, points, delimiter=",", fmt="%.6f")


def test_a_registration_output_is_inspected_beside_the_rows(tmp_path, monkeypatch):
    monkeypatch.setenv("FIDOPT_RESULTS", str(tmp_path / "results"))
    monkeypatch.setenv("FIDOPT_WORK", str(tmp_path / "work"))
    (tmp_path / "work").mkdir()
    synthetic, _ = registration_case(tmp_path / "synthetic")
    folder = tmp_path / "corpus" / "SYNTH" / "c01"
    _nifti(synthetic.inputs["fixed"], folder / "fixed.nii.gz")
    _nifti(synthetic.inputs["moving"], folder / "moving.nii.gz")
    _nifti(synthetic.inputs["fixed_labels"], folder / "truth" / "fixed_labels.nii.gz")
    _nifti(synthetic.inputs["moving_labels"], folder / "truth" / "moving_labels.nii.gz")
    from konfai_scout.case import read_landmarks
    _csv(read_landmarks(synthetic.inputs["fixed_landmarks"]), folder / "truth" / "fixed_landmarks.csv")
    _csv(read_landmarks(synthetic.inputs["moving_landmarks"]), folder / "truth" / "moving_landmarks.csv")
    field = _nifti(synthetic.inputs["field"], tmp_path / "out" / "c01" / "DVF.nii.gz")
    case = Case("SYNTH", "c01", folder)
    rows = {"c01": {"case": "c01", "tre": 0.4, "dice": 0.91, "folds": 0.001, "per_label": {"1": [0.9, 1.2]}}}
    root = scout.inspect_outputs("SYNTH", {case: field}, rows, "a_method", "a_machine",
                                 scout.options("mock", max_calls=20), kind="registration", labels={1: "sphere", 2: "cube"})
    assert root == tmp_path / "results" / "a_machine" / "a_method" / "SYNTH.scout"
    report = json.loads((root / "c01" / "report.json").read_text())
    assert report["case"]["task"] == "registration" and report["case"]["truth_available"]
    assert report["prior_evaluation"] == {"tre": 0.4, "dice": 0.91, "folds": 0.001}  # the row's numbers, as given
    assert {"fixed", "moving", "field", "fixed_labels", "moving_labels", "fixed_landmarks", "moving_landmarks"} <= set(report["case"]["inputs"])
    assert report["conclusion"]["verdict"] in ("acceptable", "defective", "insufficient_evidence")
    summary = json.loads((root / "summary.json").read_text())
    assert summary["c01"]["verdict"] == report["conclusion"]["verdict"] and summary["c01"]["observations"]
    assert (root / "c01" / "report.md").exists() and list((root / "c01" / "evidence").glob("v*.png"))
    assert not (tmp_path / "results" / "a_machine" / "a_method" / "SYNTH.json").exists()  # rows are run.py's, untouched
    assert not any(p.name == "scratch" for p in tmp_path.rglob("fidopt_scout_*"))  # the staging is gone


def test_a_segmentation_output_and_the_cli_flags(tmp_path, monkeypatch):
    monkeypatch.setenv("FIDOPT_RESULTS", str(tmp_path / "results"))
    synthetic, _ = segmentation_case(tmp_path / "synthetic")
    folder = tmp_path / "corpus" / "SEG" / "s01"
    _nifti(synthetic.inputs["image"], folder / "image.nii.gz")
    _nifti(synthetic.inputs["truth"], folder / "truth" / "labels.nii.gz")
    prediction = _nifti(synthetic.inputs["prediction"], tmp_path / "out" / "s01" / "SEG.nii.gz")
    files = {"image": "image.nii.gz", "mask": "mask.nii.gz", "labels": "truth/labels.nii.gz", "ignore": "", "target": ""}
    case = Case("SEG", "s01", folder, files)
    chosen = scout.options("mock:heuristic", mode="fixed", max_calls=10)
    assert chosen == {"provider": "mock", "model": "heuristic", "mode": "fixed", "allow_cloud_images": False,
                      "max_tool_calls": 10, "base_url": None}
    assert scout.options(None) is None
    root = scout.inspect_outputs("SEG", {case: prediction}, {}, "seg_method", "m", chosen, kind="segmentation",
                                 labels={1: "sphere", 2: "cube"})
    report = json.loads((root / "s01" / "report.json").read_text())
    assert report["config"]["mode"] == "fixed" and report["case"]["labels"] == {"1": "sphere", "2": "cube"}
    assert report["prior_evaluation"] == {}
    # the staged copies are temporary; the report keeps their fingerprints
    assert all(entry["sha256"] for entry in report["case"]["inputs"].values())
    from fidopt.cli import main
    monkeypatch.setattr(sys, "argv", ["fidopt", "run", "--help"])
    with pytest.raises(SystemExit):
        main()


def test_the_corpus_stores_are_handed_to_scout_as_they_are(tmp_path, monkeypatch):
    """The corpus keeps its images as OME-Zarr stores: Scout reads them through KonfAI's backends, no copy made."""
    pytest.importorskip("ngff_zarr")
    from konfai.utils.dataset import Dataset, image_to_data

    monkeypatch.setenv("FIDOPT_RESULTS", str(tmp_path / "results"))
    synthetic, _ = segmentation_case(tmp_path / "synthetic")
    folder = tmp_path / "corpus" / "SEG" / "s01"
    # the stores as the corpus keeps them (fidopt.store.write makes the same NGFF stores; written here by KonfAI,
    # whose ngff-zarr this environment has)
    for source, root, name in ((synthetic.inputs["image"], folder.parent, "image"), (synthetic.inputs["truth"], folder, "labels")):
        data, attribute = image_to_data(sitk.ReadImage(str(source)))
        Dataset(root, "omezarr").write(name, "s01" if root == folder.parent else "truth", data, attribute)
    prediction = _nifti(synthetic.inputs["prediction"], tmp_path / "out" / "s01" / "SEG.nii.gz")
    case = Case("SEG", "s01", folder, {"image": "image.nii.gz", "mask": "", "labels": "truth/labels.nii.gz", "ignore": "", "target": ""})
    assert case.image.name == "image.ome.zarr" and case.truth_labels.name == "labels.ome.zarr"
    staged = scout.inputs("segmentation", case, prediction, tmp_path / "scratch")
    assert staged["image"] == case.image and staged["truth"] == case.truth_labels  # no conversion, no copy
    root = scout.inspect_outputs("SEG", {case: prediction}, {}, "m", "x", scout.options("mock", max_calls=12),
                                 kind="segmentation", labels={1: "sphere", 2: "cube"})
    report = json.loads((root / "s01" / "report.json").read_text())
    assert report["case"]["inputs"]["image"]["path"].endswith("image.ome.zarr") and report["observations"]


def test_the_cloud_gate_holds_in_fidopt_too(tmp_path, monkeypatch):
    monkeypatch.setenv("FIDOPT_RESULTS", str(tmp_path / "results"))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-a-key")
    synthetic, _ = segmentation_case(tmp_path / "synthetic", with_truth=False)
    folder = tmp_path / "corpus" / "SEG" / "s01"
    _nifti(synthetic.inputs["image"], folder / "image.nii.gz")
    prediction = _nifti(synthetic.inputs["prediction"], tmp_path / "out" / "s01" / "SEG.nii.gz")
    case = Case("SEG", "s01", folder, {"image": "image.nii.gz", "mask": "", "labels": "", "ignore": "", "target": ""})
    from konfai_scout.providers import ProviderError
    with pytest.raises(ProviderError):
        scout.inspect_outputs("SEG", {case: prediction}, {}, "m", "x", scout.options("anthropic"), kind="segmentation", labels={})
    assert not (tmp_path / "results" / "x" / "m" / "SEG.scout" / "s01" / "report.json").exists()
