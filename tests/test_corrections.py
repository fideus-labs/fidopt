"""The corrections readers open as pull requests on the corpus (fidopt/corrections.py), on a hub of folders: the open
ones that add a correction are listed, and --apply takes one correction a pull request, a drawn one only."""
import json
import types
from datetime import datetime, timezone

import pytest

from fidopt import corrections


def diff(*paths: str) -> str:
    """A pull request's diff that adds these files, as Hugging Face gives it."""
    return "".join(f"diff --git a/{p} b/{p}\nnew file mode 100644\n--- /dev/null\n+++ b/{p}\n@@ -0,0 +1 @@\n+{{}}\n" for p in paths)


ONE = "corrections/Set/c1/20261125T120000-reader"
PULLS = {3: diff(f"{ONE}/correction.json", f"{ONE}/retouch.json", f"{ONE}/retouch.bin"),
         4: diff("Set/test/c1/image.ome.zarr/zarr.json"),  # a pull request that corrects nothing
         5: diff("corrections/Set/c2/a/correction.json", "corrections/Other/c9/b/correction.json", "corrections/Other/c9/b/labels.nii.gz")}


@pytest.fixture
def hub(tmp_path, monkeypatch):
    """Three open pull requests, the latest first, and the files of pull request 3 at its revision."""
    pulls = [types.SimpleNamespace(num=n, title=f"pull request {n}", author=f"reader{n}", url=f"https://huggingface.co/datasets/{corrections.REPO}/discussions/{n}",
                                   created_at=datetime(2026, 11, n, tzinfo=timezone.utc)) for n in (5, 4, 3)]
    monkeypatch.setattr(corrections, "_pulls", lambda: iter(pulls))
    monkeypatch.setattr(corrections, "_diff", lambda pr: PULLS[pr])
    monkeypatch.setattr(corrections, "_download", lambda pr, path: tmp_path / str(pr) / path)
    (tmp_path / "3" / ONE).mkdir(parents=True)
    return tmp_path / "3" / ONE


def test_the_open_pull_requests_that_add_a_correction_are_listed_the_first_first(hub):
    listed = corrections.listed()
    assert [(c["pr"], c["by"], c["corrections"]) for c in listed] == [
        (3, "reader3", [ONE]), (5, "reader5", ["corrections/Other/c9/b", "corrections/Set/c2/a"])]
    assert listed[0]["at"] == "2026-11-03T00:00:00+00:00" and listed[0]["url"].endswith("/discussions/3")


def test_one_drawn_correction_a_pull_request_is_put_in_place(hub, tmp_path):
    """A pull request of two corrections, or of none, is refused before anything is read; so is a file sent as it is,
    and a mask with nothing marked: there is nothing to put back in place."""
    for pr, said in ((5, "adds 2 corrections"), (4, "adds 0 corrections")):
        with pytest.raises(SystemExit, match=said):
            corrections.apply(pr, tmp_path / "new.nii.gz")
    for kind, files in (("file", ["labels.nii.gz"]), ("mask", [])):
        (hub / "correction.json").write_text(json.dumps({"dataset": "Set", "case": "c1", "kind": kind, "files": files}))
        with pytest.raises(SystemExit, match=rf"holds no region drawn on the workbench \(a {kind}\)"):
            corrections.apply(3, tmp_path / "new.nii.gz")
    assert not (tmp_path / "new.nii.gz").exists()
