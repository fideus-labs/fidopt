"""The scoring server and its client, end to end on small datasets of each task: `python -m pytest tests/test_server.py`."""
import contextlib
import datetime
import io
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).parent))
from test_contracts import grid  # noqa: E402

from fidopt import build, corpus, fields, run, server, submit, tables  # noqa: E402

TestClient = pytest.importorskip("fastapi.testclient").TestClient


@contextlib.contextmanager
def corpus_of_two_pairs(monkeypatch):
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
        monkeypatch.setattr(build, "REPOSITORY", repository)
        monkeypatch.setattr(corpus, "REPOSITORY", repository)
        monkeypatch.setattr(server, "REPOSITORY", repository)
        monkeypatch.setattr(run, "METHODS", repository / "methods")
        monkeypatch.setenv("FIDOPT_DATA", str(root / "data"))
        monkeypatch.setenv("FIDOPT_SERVER", str(root / "server"))
        rows = json.loads(run.run("identity", "Reg", None, "cpu", "none", 60).read_text())  # the repository's zero field
        yield root, tables.line("Reg", "identity", {row["case"]: row for row in rows})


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
    with corpus_of_two_pairs(monkeypatch) as (root, local):
        monkeypatch.setattr(server, "account", {"tok-a": "alice", "tok-b": "bob"}.__getitem__)
        client = Counting(TestClient(server.app()))
        monkeypatch.setenv("HF_TOKEN", "tok-a")
        line = submit.submit("zero", "Reg", root / "fields", "http://testserver", session=client, wait=0.05)
        for key in ("dice", "hd95", "tre", "sdlogj", "folds"):
            assert abs(line[key] - local[key]) < 1e-6, (key, line[key], local[key])
        assert line["cases"] == 2 and line["failed"] == 0 and "rows" not in line and not any(k.startswith("_") for k in line)  # never a case's score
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
    with corpus_of_two_pairs(monkeypatch) as (root, _):
        monkeypatch.setattr(server, "account", {"tok-a": "alice"}.__getitem__)
        client = TestClient(server.app())
        headers = {"Authorization": "Bearer tok-a"}
        now = datetime.datetime.now(datetime.UTC)
        with (root / "server" / "log.jsonl").open("w") as log:  # three in the window, one out of it
            for days in (1, 10, 29, 31):
                log.write(json.dumps({"id": f"d{days}", "account": "alice", "dataset": "Reg", "time": (now - datetime.timedelta(days=days)).isoformat()}) + "\n")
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

        # a submission being scored holds its place: two scored and one scoring leave none
        (root / "server" / "log.jsonl").write_text("".join(json.dumps({"id": f"l{i}", "account": "alice", "dataset": "Reg", "time": now.isoformat()}) + "\n" for i in range(2)))
        record.save({**record.record, "status": "scoring"})
        assert server.scored_lately("alice", "Reg", now) == 3
        with (root / "server" / "log.jsonl").open("a") as log:  # logged, the log being copied before it is marked scored: once
            log.write(json.dumps({"id": opened["id"], "account": "alice", "dataset": "Reg", "time": now.isoformat()}) + "\n")
        assert server.scored_lately("alice", "Reg", now) == 3


def test_a_submission_whose_store_is_malformed_opens_again(monkeypatch):
    """Whatever the sender's files make fail, the submission opens again with the reason: none stays scoring."""
    with corpus_of_two_pairs(monkeypatch) as (root, _):
        monkeypatch.setattr(server, "account", {"tok-a": "alice"}.__getitem__)
        client, headers = TestClient(server.app()), {"Authorization": "Bearer tok-a"}
        opened = client.post("/submissions", json={"method": "m", "dataset": "Reg"}, headers=headers).json()
        with tempfile.TemporaryDirectory() as scratch:
            for case in ("c1", "c2"):
                local = submit.store(root / "fields" / f"{case}.nii.gz", Path(scratch) / f"{case}.zarr")
                (local / "zarr.json").write_text("[]")  # JSON, but no array's metadata
                for file in (p for p in local.rglob("*") if p.is_file()):
                    client.put(f"/submissions/{opened['id']}/{case}.zarr/{file.relative_to(local)}", data=file.read_bytes(), headers=headers)
        client.post(f"/submissions/{opened['id']}/score", headers=headers)
        for _ in range(100):
            status = client.get(f"/submissions/{opened['id']}", headers=headers).json()
            if status["status"] != "scoring":
                break
            time.sleep(0.05)
        assert status["status"] == "open" and status.get("error")


def test_a_store_is_read_only_as_submit_writes_it_and_on_its_cases_grid(monkeypatch):
    """A codec submit does not use is refused before a byte is decoded (one could unpickle the sender's code); a
    result off the case's grid is refused, as fidopt score refuses it."""
    with corpus_of_two_pairs(monkeypatch) as (root, _), tempfile.TemporaryDirectory() as scratch:
        case = corpus.cases("Reg")[0]
        local = submit.store(root / "fields" / "c1.nii.gz", Path(scratch) / "c1.zarr")
        assert server.result_of(case, local).GetSize() == sitk.ReadImage(str(root / "fields" / "c1.nii.gz")).GetSize()
        meta = json.loads((local / "zarr.json").read_text())
        (local / "zarr.json").write_text(json.dumps({**meta, "codecs": [{"name": "numcodecs.pickle"}]}))
        with pytest.raises(ValueError, match="Zarr v3"):
            server.result_of(case, local)
        moved = sitk.ReadImage(str(root / "fields" / "c1.nii.gz"))
        moved.SetOrigin([o + 100 for o in moved.GetOrigin()])
        sitk.WriteImage(moved, f"{scratch}/moved.nii.gz")
        with pytest.raises(ValueError, match="origin"):
            server.result_of(case, submit.store(Path(f"{scratch}/moved.nii.gz"), Path(scratch) / "moved.zarr"))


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


def test_a_label_map_and_a_synthetic_image_through_the_server_score_as_they_do_locally(monkeypatch, tmp_path):
    """A segmentation and a synthesis take their results through the server as a registration does: the line it answers
    is the one fidopt score gives on this machine, the label map and the image sent without loss."""
    with contextlib.redirect_stdout(io.StringIO()):
        root = tmp_path
        repository, image = root / "repository", grid((16, 18, 20)) - 1000  # air, and a body of soft tissue within
        image[3:13, 3:15, 3:17] = 40
        (repository / "methods").mkdir(parents=True)
        shutil.copy(corpus.REPOSITORY / "datasets" / "structures.json", root / "structures.json")
        labels = sitk.Image(image.GetSize(), sitk.sitkUInt8)
        labels.CopyInformation(image)
        labels[4:10, 5:11, 6:12] = 1
        rng = np.random.default_rng(0)
        specs = {"Seg": ({"task": "segmentation", "modalities": ["ct"], "truth": {"labels": {"1": "liver"}, "quality": {"labels": "expert"}}},
                         "truth/labels.nii.gz", labels),
                 "Syn": ({"task": "synthesis", "modalities": ["mr", "ct"], "truth": {"dynamic_range": 1000.0}}, "truth/target.nii.gz", image)}
        for name, (spec, truth, value) in specs.items():
            (repository / "datasets" / name).mkdir(parents=True)
            shutil.copy(root / "structures.json", repository / "datasets" / "structures.json")
            (repository / "datasets" / name / "dataset.json").write_text(json.dumps({
                "title": name, "anatomy": "abdomen", "setting": "x", "aligned": True, "origin": [], "cases": ["c1", "c2"],
                "source": {"layout": {}}, **spec}))
            for index, case in enumerate(("c1", "c2")):
                (root / "data" / name / case / "truth").mkdir(parents=True)
                sitk.WriteImage(image, str(root / "data" / name / case / "image.nii.gz"))
                sitk.WriteImage(value, str(root / "data" / name / case / truth))
                result = sitk.Cast(value, sitk.sitkFloat32) + float(index)  # a second case off the truth
                if name == "Syn":
                    noise = sitk.GetImageFromArray(rng.normal(0, 7, image.GetSize()[::-1]).astype(np.float32))
                    noise.CopyInformation(image)
                    result = result + noise
                (root / "outputs" / name).mkdir(parents=True, exist_ok=True)
                sitk.WriteImage(result, str(root / "outputs" / name / f"{case}.nii.gz"))
        monkeypatch.setattr(build, "REPOSITORY", repository)
        monkeypatch.setattr(corpus, "REPOSITORY", repository)
        monkeypatch.setattr(server, "REPOSITORY", repository)
        monkeypatch.setattr(run, "METHODS", repository / "methods")
        monkeypatch.setenv("FIDOPT_DATA", str(root / "data"))
        monkeypatch.setenv("FIDOPT_SERVER", str(root / "server"))
        monkeypatch.setenv("FIDOPT_RESULTS", str(root / "results"))
        monkeypatch.setattr(server, "account", {"tok-a": "alice"}.__getitem__)
        monkeypatch.setenv("HF_TOKEN", "tok-a")
        client = TestClient(server.app())
        for name, measures in (("Seg", ("dice", "sdice")), ("Syn", ("mae", "psnr", "ssim"))):
            rows = json.loads(run.run("elsewhere", name, None, "cpu", "local", 0, root / "outputs" / name).read_text())
            local = tables.line(name, "elsewhere", {row["case"]: row for row in rows})
            line = submit.submit("elsewhere", name, root / "outputs" / name, "http://testserver", session=client, wait=0.05)
            assert line["cases"] == 2 and line["failed"] == 0 and all(local[k] is not None for k in measures), local
            for key in measures:
                assert abs(line[key] - local[key]) < 1e-6, (name, key, line[key], local[key])
        # a label map of the right size on another spacing is refused before its scoring, as fidopt score refuses it
        (root / "stretched").mkdir()
        for case in ("c1", "c2"):
            stretched = sitk.ReadImage(str(root / "outputs" / "Seg" / f"{case}.nii.gz"))
            stretched.SetSpacing([2 * s for s in stretched.GetSpacing()])
            sitk.WriteImage(stretched, str(root / "stretched" / f"{case}.nii.gz"))
        scored = len(server.log())
        with pytest.raises(SystemExit, match="spacing"):
            submit.submit("elsewhere", "Seg", root / "stretched", "http://testserver", session=client, wait=0.05)
        assert len(server.log()) == scored  # not counted


def test_a_label_map_and_a_synthetic_image_are_sent_without_loss():
    image = grid((20, 22, 24))
    values = np.random.default_rng(0).normal(0, 15, image.GetSize()[::-1]).astype(np.float32)
    with tempfile.TemporaryDirectory() as scratch:
        import zarr
        for kind, array in (("segmentation", np.round(np.abs(values)).astype(np.float32)), ("synthesis", values)):
            written = sitk.GetImageFromArray(array)
            written.CopyInformation(image)
            sitk.WriteImage(written, f"{scratch}/{kind}.nii.gz")
            sent = zarr.open_array(str(submit.store(Path(f"{scratch}/{kind}.nii.gz"), Path(scratch) / f"{kind}.zarr", kind)))[:]
            assert np.array_equal(sent, array) and (sent.dtype == np.int32) == (kind == "segmentation")
        whole = np.round(np.abs(values))  # whole numbers but where infinite: only the finiteness check refuses it
        infinite = sitk.GetImageFromArray(np.where(whole > 3, np.inf, whole).astype(np.float32))
        infinite.CopyInformation(image)
        for refused, wrong in (("fractional.nii.gz", written * 0.5), ("infinite.mha", infinite)):  # nothing is sent
            sitk.WriteImage(wrong, f"{scratch}/{refused}")  # a MetaImage keeps an infinity a NIfTI file may not
            with pytest.raises(SystemExit):
                submit.store(Path(f"{scratch}/{refused}"), Path(scratch) / "refused.zarr", "segmentation")


def test_a_server_that_does_not_answer_is_said_so():
    import requests
    with pytest.raises(SystemExit, match="does not answer"):
        submit._call(requests.Session(), "get", "http://127.0.0.1:9/datasets")  # nothing listens there
