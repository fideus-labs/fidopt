"""The corrections readers open as pull requests on the corpus (fidopt/corrections.py), on a hub of folders: the open
ones that add a correction are listed."""
import types
from datetime import datetime, timezone

import pytest

from fidopt import corrections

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
    monkeypatch.setattr(corrections, "_pulls", lambda repository: iter(restrictive if repository == corrections.CORPORA["non-commercial"] else []))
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
