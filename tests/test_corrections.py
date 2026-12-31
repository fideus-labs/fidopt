"""The corrections readers open as pull requests on the corpus (fidopt/corpus/corrections.py), on a hub of folders: the open
ones that add a correction are listed."""
import json
import shutil
import types
from datetime import datetime, timezone

import huggingface_hub
import numpy as np
import pytest
import SimpleITK as sitk
from conftest import hub as corpus_of

from fidopt.corpus import corrections, store

OPEN = corrections.CORPORA["open"]


def diff(*paths: str) -> str:
    """A pull request's diff that adds these files, as Hugging Face gives it."""
    return "".join(f"diff --git a/{p} b/{p}\nnew file mode 100644\n--- /dev/null\n+++ b/{p}\n@@ -0,0 +1 @@\n+{{}}\n" for p in paths)


ONE = "corrections/Set/c1/20261125T120000-reader"
PULLS = {3: diff(f"{ONE}/correction.json", f"{ONE}/labels.nii.gz"),
         4: diff("Set/test/c1/image.ome.zarr/zarr.json"),  # a pull request that corrects nothing
         5: diff("corrections/Set/c2/a/correction.json", "corrections/Other/c9/b/correction.json", "corrections/Other/c9/b/labels.nii.gz")}


@pytest.fixture
def hub(monkeypatch):
    """Three open pull requests on the open corpus, the latest first."""
    pulls = [types.SimpleNamespace(num=n, title=f"pull request {n}", author=f"reader{n}", url=f"https://huggingface.co/datasets/{OPEN}/discussions/{n}",
                                   created_at=datetime(2026, 11, n, tzinfo=timezone.utc)) for n in (5, 4, 3)]
    monkeypatch.setattr(corrections, "_pulls", lambda repository: iter(pulls if repository == OPEN else []))
    monkeypatch.setattr(corrections, "_diff", lambda repository, pr: PULLS[pr])


def test_the_open_pull_requests_that_add_a_correction_are_listed_the_first_first(hub):
    listed = corrections.listed()
    assert [(c["pr"], c["by"], c["corrections"]) for c in listed] == [
        (3, "reader3", [ONE]), (5, "reader5", ["corrections/Other/c9/b", "corrections/Set/c2/a"])]
    assert listed[0]["at"] == "2026-11-03T00:00:00+00:00" and listed[0]["url"].endswith("/discussions/3")


def test_the_corrections_of_each_corpus_repository_are_listed(hub, monkeypatch):
    """A dataset under non-commercial terms is corrected in its own corpus repository, read beside the open one."""
    restrictive = [types.SimpleNamespace(num=2, title="t", author="kim", url="u", created_at=datetime(2026, 11, 4, tzinfo=timezone.utc))]
    monkeypatch.setattr(corrections, "_pulls", lambda repository: iter(restrictive if repository == corrections.CORPORA["restricted"] else []))
    monkeypatch.setattr(corrections, "_diff", lambda repository, pr: "+++ b/corrections/Closed/c3/a/correction.json\n")
    assert [(c["repository"], c["pr"], c["corrections"]) for c in corrections.listed()] == [
        ("fideus-labs/fidopt-restrictive", 2, ["corrections/Closed/c3/a"])]


def test_a_corpus_repository_that_cannot_be_read_leaves_the_others_listed(hub, monkeypatch, capsys):
    def pulls(repository):
        if repository != OPEN:
            raise OSError("unreachable")
        return iter([types.SimpleNamespace(num=3, title="t", author="ann", url="u", created_at=datetime(2026, 11, 3, tzinfo=timezone.utc))])
    monkeypatch.setattr(corrections, "_pulls", pulls)
    assert [c["pr"] for c in corrections.listed()] == [3]
    assert "fideus-labs/fidopt-restrictive could not be read" in capsys.readouterr().err


def test_what_a_correction_changes_is_said_structure_by_structure(hub, monkeypatch, tmp_path):
    """A maintainer reads what the file sent changes, not only what its reader says of it: a slice emptied elsewhere is named."""
    corpus_of(monkeypatch, tmp_path / "hub", {"Set": {"task": "segmentation", "cases": ["c1"], "truth": {"labels": {"1": "liver", "2": "spleen"}}}})
    monkeypatch.setenv("FIDOPT_DATA", str(tmp_path / "data"))
    old = np.zeros((4, 5, 5), np.uint8)
    old[:3, 1:3, 1:3], old[1, 4, 4] = 1, 2
    new = old.copy()
    new[2], new[1, 3, 1:3] = 0, 1
    sent = tmp_path / ONE
    sent.mkdir(parents=True), (tmp_path / "data" / "Set" / "test" / "c1" / "truth").mkdir(parents=True)
    store.write(sitk.GetImageFromArray(old), tmp_path / "data" / "Set" / "test" / "c1" / "truth" / "labels.ome.zarr")
    sitk.WriteImage(sitk.GetImageFromArray(new), str(sent / "labels.nii.gz"))
    (sent / "correction.json").write_text(json.dumps({"dataset": "Set", "case": "c1", "what": "labels", "note": "slice 1 is short", "files": ["labels.nii.gz"]}))
    asked = []
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda repository, path, repo_type, revision: asked.append((repository, revision)) or str(tmp_path / path))
    assert corrections.compare(f"https://huggingface.co/datasets/{OPEN}/discussions/3#6581a0") == [
        "Set, case c1, labels: slice 1 is short", "  liver: +2 -4 voxels, of 12; gone from slice 2 (the first is 0)"]
    assert set(asked) == {(OPEN, "refs/pr/3")}
    # as another tool writes it: decimal values, its axes the other way
    sitk.WriteImage(sitk.DICOMOrient(sitk.Cast(sitk.GetImageFromArray(new), sitk.sitkFloat32), "RAS"), str(sent / "labels.nii.gz"))
    assert corrections.compare(f"{OPEN}/discussions/3")[1:] == ["  liver: +2 -4 voxels, of 12; gone from slice 2 (the first is 0)"]
    assert corrections.changed(new[1], np.zeros((5, 5), np.uint8), {"1": "liver"})[0] == "liver: +6 -0 voxels, of 0"
    assert corrections.changed(np.zeros((5, 5), np.uint8), old[1], {"1": "liver", "2": "spleen"}) == ["liver: +0 -4 voxels, of 4", "spleen: +0 -1 voxels, of 1"]  # no slice in 2D
    assert corrections.changed(new[1] * 0.5, old[1], {}) == ["it holds 0.5, between two labels: it was interpolated, and is no label map"]
    flat = tmp_path / "data" / "Set" / "test" / "c1" / "truth" / "labels.ome.zarr"  # a 2D map, sent back as a volume of one slice
    shutil.rmtree(flat), store.write(sitk.GetImageFromArray(old[1]), flat), sitk.WriteImage(sitk.GetImageFromArray(new[1:2]), str(sent / "labels.nii.gz"))
    assert corrections.compare(f"{OPEN}/discussions/3")[1:] == ["  liver: +2 -0 voxels, of 4"]
    (sent / "labels.nii.gz").write_text("not an image")
    assert corrections.compare(f"{OPEN}/discussions/3")[1:] == ["  labels.nii.gz cannot be read as an image"]
    with pytest.raises(SystemExit, match="adds no correction"):
        corrections.compare(f"{OPEN}/discussions/4")
    with pytest.raises(SystemExit, match="could not be read"):  # a pull request that is not there
        corrections.compare(f"{OPEN}/discussions/99")
    (sent / "correction.json").write_text(json.dumps({"dataset": "Set", "case": "c1", "what": "labels", "note": "", "files": ["labels.zip"]}))
    assert corrections.compare(f"{OPEN}/discussions/3")[1:] == ["  to look at: labels.zip"]
    for dataset, case in (("Set", "../../Other/test/c"), ("Set", "/elsewhere"), ("Set", "//elsewhere"), ("Set", "..\\..\\Other\\test\\c"), ("Set", "C:c"), ("../Other", "c1")):  # out of the dataset it names
        (sent / "correction.json").write_text(json.dumps({"dataset": dataset, "case": case, "what": "labels", "files": ["labels.nii.gz"]}))
        for read in (corrections.compare, corrections.accept):
            with pytest.raises(SystemExit, match="is not the name of a case"):
                read(f"{OPEN}/discussions/3")
    with pytest.raises(SystemExit, match="not the address of a pull request"):
        corrections.compare("Set/c1")
