"""The corrections readers open as pull requests on the corpus (fidopt/corrections.py), on a hub of folders: the open
ones that add a correction are listed, and --apply takes one correction a pull request, a drawn one only, read at one
commit, checked as a reader's data, and put in place over the reference as it is now."""
import gzip
import json
import re
import types
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk

from fidopt import corrections
from fidopt.site import keyed


def diff(*paths: str) -> str:
    """A pull request's diff that adds these files, as Hugging Face gives it."""
    return "".join(f"diff --git a/{p} b/{p}\nnew file mode 100644\n--- /dev/null\n+++ b/{p}\n@@ -0,0 +1 @@\n+{{}}\n" for p in paths)


ONE = "corrections/Set/c1/20261125T120000-reader"
PULLS = {3: diff(f"{ONE}/correction.json", f"{ONE}/retouch.json", f"{ONE}/retouch.bin"),
         4: diff("Set/test/c1/image.ome.zarr/zarr.json"),  # a pull request that corrects nothing
         5: diff("corrections/Set/c2/a/correction.json", "corrections/Other/c9/b/correction.json", "corrections/Other/c9/b/labels.nii.gz")}
HEAD, MOVED, BASE = "a" * 40, "b" * 40, "c" * 40  # pull request 3's branch when it is read, once it moves, and the region's revision


@pytest.fixture
def hub(tmp_path, monkeypatch):
    """Three open pull requests, the latest first, and the files of pull request 3 at its branch's commit: a branch that
    moves once read, every download said with the commit it asked for. No published report."""
    pulls = [types.SimpleNamespace(num=n, title=f"pull request {n}", author=f"reader{n}", url=f"https://huggingface.co/datasets/{corrections.REPO}/discussions/{n}",
                                   created_at=datetime(2026, 11, n, tzinfo=timezone.utc)) for n in (5, 4, 3)]
    monkeypatch.setattr(corrections, "_pulls", lambda repository: iter(pulls if repository == corrections.REPO else []))
    monkeypatch.setattr(corrections, "_diff", lambda repository, pr: PULLS[pr])
    heads, asked = iter([HEAD]), []
    monkeypatch.setattr(corrections, "_head", lambda pr: next(heads, MOVED))
    monkeypatch.setattr(corrections, "_download", lambda at, path: asked.append(at) or tmp_path / "pr" / path)
    monkeypatch.setattr(corrections.published, "reports", lambda: None)
    (tmp_path / "pr" / ONE).mkdir(parents=True)
    return types.SimpleNamespace(folder=tmp_path / "pr" / ONE, asked=asked)


def written(path: Path, array: np.ndarray) -> str:
    sitk.WriteImage(sitk.GetImageFromArray(array), str(path))
    return str(path)


@pytest.fixture
def case(hub, tmp_path, monkeypatch):
    """A segmentation's case of 4x4x4 voxels whose reference a first correction, accepted, set to 1 at [0, 0, 0:2]; the
    report on a result there, on this machine; and a second reader's retouch drawn on the region as it was before that
    correction (a 2x2x2 region at the origin, all 0): they set [1, 1, 1] to 2 and left the rest as they saw it."""
    reference = np.zeros((4, 4, 4), np.uint8)
    reference[0, 0, 0:2] = 1
    folder = tmp_path / "results" / "box" / "m" / "Set.scout" / "c1"
    folder.mkdir(parents=True)
    (folder / "report.json").write_text(json.dumps({"case": {"task": "segmentation", "inputs": {
        "image": {"path": written(tmp_path / "image.nii.gz", np.zeros((4, 4, 4), np.float32))}, "truth": {"path": written(tmp_path / "truth.nii.gz", reference)}}}}))
    monkeypatch.setattr(corrections, "results", lambda: tmp_path / "results")
    seen = np.zeros((2, 2, 2), "<u2")  # what the workbench showed: the reference before the first correction
    head = json.dumps({"task": "segmentation", "shape": [2, 2, 2], "start": [0, 0, 0], "layers": []}).encode()
    region = gzip.compress(len(head).to_bytes(4, "little") + head + seen.tobytes())
    regions = {(BASE, keyed(folder), "o001"): region}
    monkeypatch.setattr(corrections, "_region_at", lambda at, key, remark: regions.get((at, key, remark)))
    drawn = seen.copy()
    drawn[1, 1, 1] = 2
    pull = {"dataset": "Set", "case": "c1", "kind": "retouch", "files": ["retouch.json", "retouch.bin"], "base": BASE}
    (hub.folder / "correction.json").write_text(json.dumps(pull))
    (hub.folder / "retouch.json").write_text(json.dumps({"shape": [2, 2, 2], "start": [0, 0, 0], "spacing": [1, 1, 1], "key": keyed(folder), "remark": "o001"}))
    (hub.folder / "retouch.bin").write_bytes(drawn.tobytes())
    return types.SimpleNamespace(folder=folder, pull=pull, reference=reference)


def test_the_open_pull_requests_that_add_a_correction_are_listed_the_first_first(hub):
    listed = corrections.listed()
    assert [(c["pr"], c["by"], c["corrections"]) for c in listed] == [
        (3, "reader3", [ONE]), (5, "reader5", ["corrections/Other/c9/b", "corrections/Set/c2/a"])]
    assert listed[0]["at"] == "2026-11-03T00:00:00+00:00" and listed[0]["url"].endswith("/discussions/3")


def test_the_corrections_of_each_corpus_repository_are_listed(hub, monkeypatch):
    """A dataset under non-commercial terms is corrected in its own corpus repository, read beside the open one."""
    restrictive = [types.SimpleNamespace(num=2, title="t", author="kim", url="u", created_at=datetime(2026, 11, 4, tzinfo=timezone.utc))]
    monkeypatch.setattr(corrections, "_pulls", lambda repository: iter(restrictive if repository == corrections.CORPORA["non-commercial"] else []))
    monkeypatch.setattr(corrections, "_diff", lambda repository, pr: "+++ b/corrections/Closed/c3/a/correction.json\n")
    assert [(c["repository"], c["pr"], c["corrections"]) for c in corrections.listed()] == [
        ("fideus-labs/fidopt-restrictive", 2, ["corrections/Closed/c3/a"])]



def test_a_corpus_repository_that_cannot_be_read_leaves_the_others_listed(hub, monkeypatch, capsys):
    def pulls(repository):
        if repository != corrections.REPO:
            raise OSError("unreachable")
        return iter([types.SimpleNamespace(num=3, title="t", author="ann", url="u", created_at=datetime(2026, 11, 3, tzinfo=timezone.utc))])
    monkeypatch.setattr(corrections, "_pulls", pulls)
    assert [c["pr"] for c in corrections.listed()] == [3]
    assert "fideus-labs/fidopt-restrictive could not be read" in capsys.readouterr().err


def test_one_drawn_correction_a_pull_request_is_put_in_place(hub, tmp_path):
    """A pull request of two corrections, or of none, is refused before anything is read; so is a file sent as it is,
    and a mask with nothing marked: there is nothing to put back in place."""
    for pr, said in ((5, "adds 2 corrections"), (4, "adds 0 corrections")):
        with pytest.raises(SystemExit, match=said):
            corrections.apply(pr, tmp_path / "new.nii.gz")
    for kind, files in (("file", ["labels.nii.gz"]), ("mask", [])):
        (hub.folder / "correction.json").write_text(json.dumps({"dataset": "Set", "case": "c1", "kind": kind, "files": files}))
        with pytest.raises(SystemExit, match=rf"holds no region drawn on the workbench \(a {kind}\)"):
            corrections.apply(3, tmp_path / "new.nii.gz")
    assert not (tmp_path / "new.nii.gz").exists()


def test_a_retouch_writes_what_its_reader_changed_over_a_correction_accepted_since(case, hub, tmp_path):
    """The second retouch was drawn before the first correction was accepted: put in place, it writes the voxel its
    reader changed and leaves the first correction's voxels as the reference holds them now, not as that reader saw
    them. Every file of the pull request is read at the commit its branch pointed at, though it moved since."""
    corrections.apply(3, tmp_path / "new.nii.gz")
    expected = case.reference.copy()
    expected[1, 1, 1] = 2
    assert (sitk.GetArrayFromImage(sitk.ReadImage(str(tmp_path / "new.nii.gz"))) == expected).all()
    assert hub.asked and set(hub.asked) == {HEAD}


def test_a_retouch_without_the_region_it_was_drawn_on_is_refused(case, hub, tmp_path):
    """Without a base revision, or with one whose region the published results do not hold, nothing tells what the
    reader changed: refused, nothing written."""
    for base, said in ((None, "no base revision"), ("../main", "no base revision"), ("d" * 40, "do not hold at d{40}")):
        (hub.folder / "correction.json").write_text(json.dumps({**case.pull, "base": base}))
        with pytest.raises(SystemExit, match=said):
            corrections.apply(3, tmp_path / "new.nii.gz")
    assert not (tmp_path / "new.nii.gz").exists()


@pytest.mark.parametrize("start, shape, said", [([-1, 0, 0], [2, 2, 2], "is not one"), ([0, 0, 0], [2, 0, 2], "is not one"),
                                                ([0, 0, 0.5], [2, 2, 2], "is not one"), ([0, 0, True], [2, 2, 2], "is not one"),
                                                ([0, 0], [2, 2, 2], "is not one"), ([3, 3, 3], [2, 2, 2], "does not fit its case")])
def test_a_region_that_is_not_a_place_in_its_image_is_refused(case, hub, tmp_path, monkeypatch, start, shape, said):
    """A pull request is a reader's data: its region's start and shape are three whole numbers, from 0 and above 0, and
    the region lies inside the image, or nothing is cut or written."""
    head = json.loads((hub.folder / "retouch.json").read_text())
    (hub.folder / "retouch.json").write_text(json.dumps({**head, "start": start, "shape": shape}))
    shown = json.dumps({"shape": shape, "start": start, "layers": []}).encode()  # the region drawn on, where it is
    monkeypatch.setattr(corrections, "_region_at", lambda at, key, remark: gzip.compress(len(shown).to_bytes(4, "little") + shown + bytes(16)))
    with pytest.raises(SystemExit, match=said):
        corrections.apply(3, tmp_path / "new.nii.gz")
    assert not (tmp_path / "new.nii.gz").exists()


def test_a_region_whose_labels_are_not_its_size_is_refused(case, hub, tmp_path):
    (hub.folder / "retouch.bin").write_bytes(bytes(6))
    with pytest.raises(SystemExit, match="holds 6 bytes, not the 16 of a region of"):
        corrections.apply(3, tmp_path / "new.nii.gz")


def test_a_retouch_on_another_case_or_beyond_its_reference_s_labels_is_refused(case, hub, tmp_path):
    """A reader's data: the case its folder names is its correction's and the result's it was drawn on, and a label the
    reference's type cannot hold is refused, never wrapped into another."""
    (hub.folder / "correction.json").write_text(json.dumps({**case.pull, "case": "c2"}))
    with pytest.raises(SystemExit, match="names Set/c1, and its correction or the result"):
        corrections.apply(3, tmp_path / "new.nii.gz")
    (hub.folder / "correction.json").write_text(json.dumps(case.pull))
    drawn = np.zeros((2, 2, 2), "<u2")
    drawn[1, 1, 1] = 257
    (hub.folder / "retouch.bin").write_bytes(drawn.tobytes())
    with pytest.raises(SystemExit, match="label 257, which a reference of uint8 cannot hold"):
        corrections.apply(3, tmp_path / "new.nii.gz")
    assert not (tmp_path / "new.nii.gz").exists()


def test_the_report_is_read_among_the_published_ones_too(case, hub, tmp_path, monkeypatch):
    """A report published and not on this machine is found where the site reads it; with neither, both are named."""
    published = tmp_path / "published"
    published.mkdir()
    (tmp_path / "results" / "box").rename(published / "box")
    monkeypatch.setattr(corrections.published, "reports", lambda: published)
    corrections.apply(3, tmp_path / "new.nii.gz")
    assert (tmp_path / "new.nii.gz").exists()
    # as it is published: its files named without their folders, the reference given with --truth stands for them
    report = published / "box" / "m" / "Set.scout" / "c1" / "report.json"
    said = json.loads(report.read_text())
    report.write_text(json.dumps({"case": {**said["case"], "inputs": {r: {"path": Path(e["path"]).name} for r, e in said["case"]["inputs"].items()}}}))
    with pytest.raises(SystemExit, match="names no reference on this machine: give the case's reference with --truth"):
        corrections.apply(3, tmp_path / "bare.nii.gz")
    corrections.apply(3, tmp_path / "bare.nii.gz", tmp_path / "truth.nii.gz")
    assert (tmp_path / "bare.nii.gz").exists()
    monkeypatch.setattr(corrections.published, "reports", lambda: None)
    with pytest.raises(SystemExit, match=re.escape(f"neither in {tmp_path / 'results'} nor among the published reports of fideus-labs/fidopt-results")):
        corrections.apply(3, tmp_path / "again.nii.gz")
