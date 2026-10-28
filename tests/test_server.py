"""The scoring server and its client, end to end on a small registration dataset: `python -m pytest tests/test_server.py`."""
import contextlib
import datetime
import io
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).parent))
from test_contracts import grid  # noqa: E402

from fidopt import build, corpus, fields, run, server, submit, tables  # noqa: E402

TestClient = pytest.importorskip("fastapi.testclient").TestClient


@contextlib.contextmanager
def corpus_of_two_pairs():
    """A repository with one registration dataset of two pairs (labels, landmarks), its corpus, its zero-field rows."""
    with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
        root = Path(folder)
        repository = root / "repository"
        (repository / "datasets" / "Reg").mkdir(parents=True)
        (repository / "methods").mkdir()
        shutil.copy(corpus.REPOSITORY / "datasets" / "structures.json", repository / "datasets" / "structures.json")
        (repository / "datasets" / "Reg" / "dataset.json").write_text(json.dumps({
            "title": "r", "anatomy": "abdomen", "setting": "x", "modalities": ["ct", "ct"], "aligned": True, "origin": [],
            "cases": ["c1", "c2"], "truth": {"labels": {"1": "liver"}, "quality": {"labels": "expert"}}, "source": {"layout": {}}}))
        fixed = grid((16, 18, 20))
        for index, name in enumerate(("c1", "c2")):
            case = root / "data" / "Reg" / name
            (case / "truth").mkdir(parents=True)
            labels = sitk.Image(fixed.GetSize(), sitk.sitkUInt8)
            labels.CopyInformation(fixed)
            labels[4:10, 5:11, 6:12] = 1
            for image, path in ((fixed + 100 + index, case / "fixed.nii.gz"), (fixed + 100, case / "moving.nii.gz"),
                                (labels, case / "truth" / "fixed_labels.nii.gz"), (labels, case / "truth" / "moving_labels.nii.gz")):
                sitk.WriteImage(image, str(path))
            points = np.array([fixed.TransformIndexToPhysicalPoint(p) for p in ((3, 4, 5), (8, 9, 10))])
            np.savetxt(case / "truth" / "fixed_landmarks.csv", points, delimiter=",")
            np.savetxt(case / "truth" / "moving_landmarks.csv", points + 1.5, delimiter=",")
            (root / "fields").mkdir(exist_ok=True)
            sitk.WriteImage(fields.zero(fixed), str(root / "fields" / f"{name}.nii.gz"))
        saved = build.REPOSITORY, corpus.REPOSITORY, run.METHODS, server.REPOSITORY, {k: os.environ.get(k) for k in ("FIDOPT_DATA", "FIDOPT_SERVER", "HF_TOKEN")}
        build.REPOSITORY = corpus.REPOSITORY = server.REPOSITORY = repository
        run.METHODS = repository / "methods"
        os.environ.update(FIDOPT_DATA=str(root / "data"), FIDOPT_SERVER=str(root / "server"))
        try:
            rows = json.loads(run.run("identity", "Reg", None, "cpu", "none", 60).read_text())  # the repository's zero field
            yield root, tables.line("Reg", "identity", {row["case"]: row for row in rows})
        finally:
            build.REPOSITORY, corpus.REPOSITORY, run.METHODS, server.REPOSITORY, environment = saved
            for key, value in environment.items():
                os.environ.pop(key, None) if value is None else os.environ.update({key: value})


class Counting:
    """The test client, counting the files it sends."""

    def __init__(self, client) -> None:
        self.client, self.puts = client, 0

    def __getattr__(self, name):
        return getattr(self.client, name)

    def put(self, *args, **kwargs):
        self.puts += 1
        return self.client.put(*args, **kwargs)


def test_a_zero_field_through_the_server_is_the_repositorys_line(monkeypatch):
    with corpus_of_two_pairs() as (root, local):
        monkeypatch.setattr(server, "account", {"tok-a": "alice", "tok-b": "bob"}.__getitem__)
        client = Counting(TestClient(server.app()))
        monkeypatch.setenv("HF_TOKEN", "tok-a")
        line = submit.submit("zero", "Reg", root / "fields", "http://testserver", session=client, wait=0.05)
        for key in ("dice", "hd95", "tre", "sdlogj", "folds"):
            assert abs(line[key] - local[key]) < 1e-6, (key, line[key], local[key])
        assert line["cases"] == 2 and line["failed"] == 0 and "rows" not in line  # a line, never a case's score
        entry = server.log()[-1]
        assert entry["account"] == "alice" and entry["method"] == "zero" and len(entry["files"]) == client.puts
        assert not any((root / "server" / "submissions" / entry["id"] / "stores").glob("*"))  # the fields deleted once scored

        # an upload cut after the first case resumes with the second: what the server holds is not sent again
        monkeypatch.setenv("HF_TOKEN", "tok-b")
        headers = {"Authorization": "Bearer tok-b"}
        opened = client.post("/submissions", json={"method": "zero", "dataset": "Reg"}, headers=headers).json()
        with tempfile.TemporaryDirectory() as scratch:
            first = submit.store(root / "fields" / "c1.nii.gz", Path(scratch) / "c1.zarr")
            for file in (p for p in first.rglob("*") if p.is_file()):
                client.put(f"/submissions/{opened['id']}/c1.zarr/{file.relative_to(first)}", data=file.read_bytes(), headers=headers)
        assert client.post(f"/submissions/{opened['id']}/score", headers=headers).status_code == 422  # c2 is missing
        sent = client.puts
        submit.submit("zero", "Reg", root / "fields", "http://testserver", resume=opened["id"], session=client, wait=0.05)
        assert client.puts - sent == sum(1 for name in server.log()[-1]["files"] if name.startswith("c2.zarr/"))

        # someone else's submission is out of reach, and so is a path out of a store
        assert client.get(f"/submissions/{opened['id']}", headers={"Authorization": "Bearer tok-a"}).status_code == 403
        assert client.get(f"/submissions/{opened['id']}").status_code == 401
        other = client.post("/submissions", json={"method": "zero", "dataset": "Reg"}, headers=headers).json()
        assert client.put(f"/submissions/{other['id']}/c1.zarr/../../escape", data=b"x", headers=headers).status_code in (404, 405, 422)
        assert client.put(f"/submissions/{other['id']}/c1.zarr/%2E%2E/escape", data=b"x", headers=headers).status_code == 422
        assert client.put(f"/submissions/{other['id']}/notacase.zarr/zarr.json", data=b"x", headers=headers).status_code == 422


def test_the_fourth_submission_in_thirty_days_is_refused_and_a_restart_reopens(monkeypatch):
    with corpus_of_two_pairs() as (root, _):
        monkeypatch.setattr(server, "account", {"tok-a": "alice"}.__getitem__)
        client = TestClient(server.app())
        headers = {"Authorization": "Bearer tok-a"}
        now = datetime.datetime.now(datetime.UTC)
        with (root / "server" / "log.jsonl").open("w") as log:  # three in the window, one out of it
            for days in (1, 10, 29, 31):
                log.write(json.dumps({"account": "alice", "dataset": "Reg", "time": (now - datetime.timedelta(days=days)).isoformat()}) + "\n")
        opened = client.post("/submissions", json={"method": "m", "dataset": "Reg"}, headers=headers).json()
        assert opened["left"] == 0
        with tempfile.TemporaryDirectory() as scratch:
            for case in ("c1", "c2"):
                local = submit.store(root / "fields" / f"{case}.nii.gz", Path(scratch) / f"{case}.zarr")
                for file in (p for p in local.rglob("*") if p.is_file()):
                    client.put(f"/submissions/{opened['id']}/{case}.zarr/{file.relative_to(local)}", data=file.read_bytes(), headers=headers)
        assert client.post(f"/submissions/{opened['id']}/score", headers=headers).status_code == 429
        assert client.get(f"/submissions/{opened['id']}", headers=headers).json()["status"] == "open"  # refused, not counted

        # a submission a restart caught scoring opens again, its files kept; the log is the server's file
        record = server.Submission(opened["id"])
        record.save({**record.record, "status": "scoring"})
        restarted = TestClient(server.app())
        status = restarted.get(f"/submissions/{opened['id']}", headers=headers).json()
        assert status["status"] == "open" and status["received"] and len(server.log()) == 4


def test_a_field_is_sent_within_its_tolerance():
    field = grid((20, 22, 24))
    values = np.random.default_rng(0).normal(0, 15, (*field.GetSize()[::-1], 3)).astype(np.float32)
    image = sitk.GetImageFromArray(values, isVector=True)
    image.CopyInformation(field)
    with tempfile.TemporaryDirectory() as scratch:
        sitk.WriteImage(image, f"{scratch}/f.nii.gz")
        import zarr
        sent = zarr.open_array(str(submit.store(Path(f"{scratch}/f.nii.gz"), Path(scratch) / "f.zarr")))[:]
    assert sent.shape == values.shape and np.abs(sent - values).max() <= submit.TOLERANCE
