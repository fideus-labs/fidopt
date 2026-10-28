"""The scoring server: a test line for fields computed elsewhere, scored against a truth the caller never sees.

    fidopt server [--host 127.0.0.1] [--port 8000]   # FIDOPT_DATA: the corpus, with its truth;
                                                      # FIDOPT_SERVER: the server's own folder

An account is a Hugging Face account: the caller's token (``Authorization: Bearer``), resolved by ``whoami``; the
server keeps nothing of it. A submission names a method and a dataset, then receives one field a test case as a Zarr
store, ``<case>.zarr``, file by file: a file sent again replaces itself, so an interrupted upload resumes where it
stopped. Once every case is in, it is scored by the benchmark's own evaluation and answered with its line, the means
over the cases, never a case's score. An account scores a dataset three times in thirty days; a submission refused
before its scoring (a case missing, a store unreadable, a field off the case's grid) does not count.

The log, one JSON line a scored submission (who, what, when, the hash of every file received, the line, the server's
commit, KonfAI's version, the corpus' checksums), is the server's record; with FIDOPT_SERVER_LOG_REPO it is copied
after each submission to that private Hugging Face dataset repository (FIDOPT_SERVER_TOKEN may write there), so
that losing the machine loses nothing. The fields are deleted once scored. A submission caught scoring by a restart
opens again, its files kept.
"""
import datetime
import hashlib
import json
import os
import re
import shutil
import subprocess  # nosec B404
import threading
import uuid
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from .corpus import REPOSITORY, cases, datasets, descriptor, task

CAP, WINDOW = 3, datetime.timedelta(days=30)
_STORE_FILE = re.compile(r"^(?P<case>[^/]+)\.zarr/(?P<rest>[A-Za-z0-9_./-]+)$")
_scoring = threading.Lock()  # one evaluation at a time: it holds the machine


def root() -> Path:
    if "FIDOPT_SERVER" not in os.environ:
        raise SystemExit("FIDOPT_SERVER is not set: the server's own folder (its log, the submissions being received).")
    return Path(os.environ["FIDOPT_SERVER"])


def account(token: str) -> str:
    """The Hugging Face account a token belongs to."""
    from huggingface_hub import whoami

    return whoami(token=token)["name"]


def log() -> list[dict]:
    path = root() / "log.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def scored_lately(who: str, dataset: str, now: datetime.datetime) -> int:
    """How many of the account's submissions on the dataset were scored in the window."""
    return sum(1 for entry in log() if entry["account"] == who and entry["dataset"] == dataset
               and now - datetime.datetime.fromisoformat(entry["time"]) < WINDOW)


class Submission:
    """A submission's folder: ``submission.json`` (who, what, its status) and ``stores/`` (the files received)."""

    def __init__(self, identifier: str) -> None:
        self.folder = root() / "submissions" / identifier
        self.stores = self.folder / "stores"

    @property
    def record(self) -> dict:
        return json.loads((self.folder / "submission.json").read_text())

    def save(self, record: dict) -> None:
        temporary = self.folder / "submission.json.part"
        temporary.write_text(json.dumps(record))
        temporary.replace(self.folder / "submission.json")

    def received(self) -> dict[str, str]:
        """{path: sha256} of the files in, under their store's name."""
        if not self.stores.exists():
            return {}
        return {str(p.relative_to(self.stores)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(self.stores.rglob("*")) if p.is_file()}


def reopen_interrupted() -> None:
    """A submission caught scoring by a restart opens again: its files are kept, it is scored when asked again."""
    for path in (root() / "submissions").glob("*/submission.json"):
        record = json.loads(path.read_text())
        if record["status"] == "scoring":
            Submission(record["id"]).save({**record, "status": "open"})


def field_of(case, store: Path) -> sitk.Image:
    """The field a store holds, on the case's fixed grid: the array must be the grid's, components last."""
    import zarr

    array = np.asarray(zarr.open_array(str(store), mode="r")[:], dtype=np.float32)
    from . import store
    reader = store.geometry(case.fixed)
    expected = (*reader.GetSize()[::-1], reader.GetDimension())
    if array.shape != expected:
        raise ValueError(f"{case.name}: a field of shape {expected} (the fixed grid, components last) is expected, got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{case.name}: the field holds non-finite values")
    field = sitk.GetImageFromArray(array, isVector=True)
    field.SetOrigin(reader.GetOrigin())
    field.SetSpacing(reader.GetSpacing())
    field.SetDirection(reader.GetDirection())
    return field


def _record_of_the_run() -> dict:
    def commit() -> str:
        try:
            return subprocess.run(["git", "-C", str(REPOSITORY), "rev-parse", "HEAD"], capture_output=True, text=True,  # nosec B603 B607
                                  check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return "unknown"
    try:
        import importlib.metadata
        konfai = importlib.metadata.version("konfai")
    except Exception:  # noqa: BLE001 - a record, not a requirement
        konfai = "unknown"
    return {"commit": commit(), "konfai": konfai}


def copy_log() -> None:
    """The log copied to FIDOPT_SERVER_LOG_REPO, when it is set; a failed copy is said, never fatal: the next one
    carries it."""
    repository = os.environ.get("FIDOPT_SERVER_LOG_REPO")
    if not repository:
        return
    try:
        from huggingface_hub import upload_file

        upload_file(path_or_fileobj=str(root() / "log.jsonl"), path_in_repo="log.jsonl", repo_id=repository, repo_type="dataset",
                    token=os.environ.get("FIDOPT_SERVER_TOKEN"), commit_message="a submission scored")
    except Exception as error:  # noqa: BLE001 - the local log is the record; the copy is a backup
        print(f"the log was not copied to {repository}: {error}")


def score(identifier: str, gpu: str = "cpu") -> None:
    """Score a submission whose every case is in: its line, its log entry; the fields deleted. A refusal leaves it
    open and uncounted."""
    from . import tables
    from .run import run

    submission = Submission(identifier)
    record = submission.record
    with _scoring:
        work = submission.folder / "work"
        try:
            fields = work / "fields"
            fields.mkdir(parents=True, exist_ok=True)
            for case in cases(record["dataset"]):
                sitk.WriteImage(field_of(case, submission.stores / f"{case.slug}.zarr"), str(fields / f"{case.name}.nii.gz"))
            previous = os.environ.get("FIDOPT_RESULTS")
            os.environ["FIDOPT_RESULTS"] = str(work / "results")  # the server's rows, never the repository's
            try:
                rows = json.loads(run(record["method"], record["dataset"], None, gpu, "server", 0, fields).read_text())
            finally:
                os.environ.pop("FIDOPT_RESULTS") if previous is None else os.environ.update(FIDOPT_RESULTS=previous)
            # the line as the boards make it, a failed case counted as unregistered against the repository's zero field
            line = tables.line(record["dataset"], record["method"], {row["case"]: row for row in rows})
        except (ValueError, RuntimeError, OSError) as error:
            submission.save({**record, "status": "open", "error": str(error)[-500:]})
            return
        finally:
            shutil.rmtree(work, ignore_errors=True)
        checksums = REPOSITORY / "datasets" / record["dataset"] / "checksums.json"
        entry = {"id": identifier, "account": record["account"], "method": record["method"], "dataset": record["dataset"],
                 "time": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"), "files": submission.received(),
                 "line": line, **_record_of_the_run(),
                 "corpus": hashlib.sha256(checksums.read_bytes()).hexdigest()[:12] if checksums.exists() else None}
        with (root() / "log.jsonl").open("a") as file:
            file.write(json.dumps(entry) + "\n")
        copy_log()
        shutil.rmtree(submission.stores, ignore_errors=True)
        submission.save({**record, "status": "scored", "line": line})


def app(gpu: str = "cpu"):
    """The server as a FastAPI application."""
    from fastapi import FastAPI, Header, HTTPException, Request

    (root() / "submissions").mkdir(parents=True, exist_ok=True)
    reopen_interrupted()
    server = FastAPI(title="fidopt scoring server")

    def caller(authorization: str | None) -> str:
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(401, "A Hugging Face token is expected: Authorization: Bearer <token>.")
        try:
            return account(authorization.removeprefix("Bearer ").strip())
        except Exception as error:  # noqa: BLE001 - any failure to resolve the token refuses the call
            raise HTTPException(401, "This token belongs to no Hugging Face account.") from error

    def owned(identifier: str, who: str) -> Submission:
        if not re.fullmatch(r"[0-9a-f]{16}", identifier) or not (Submission(identifier).folder / "submission.json").exists():
            raise HTTPException(404, f"No submission '{identifier}'.")
        submission = Submission(identifier)
        if submission.record["account"] != who:
            raise HTTPException(403, "This submission is another account's.")
        return submission

    @server.get("/datasets")
    def listed() -> dict:
        """The datasets the server scores, and their test cases: what a submission holds."""
        return {name: {"task": task(descriptor(name)), "cases": [case.replace("/", "__") for case in descriptor(name)["cases"]]}
                for name in datasets() if task(descriptor(name)) == "registration" and descriptor(name).get("cases")}

    @server.post("/submissions")
    def create(body: dict, authorization: str | None = Header(None)) -> dict:
        who = caller(authorization)
        method, dataset = str(body.get("method", "")), str(body.get("dataset", ""))
        if not re.fullmatch(r"[A-Za-z0-9_.@-]{1,80}", method):
            raise HTTPException(422, "A method is named with letters, digits and _ . @ -, at most 80.")
        if dataset not in datasets() or task(descriptor(dataset)) != "registration":
            raise HTTPException(404, f"No registration dataset '{dataset}' here.")
        identifier = uuid.uuid4().hex[:16]
        submission = Submission(identifier)
        submission.stores.mkdir(parents=True)
        submission.save({"id": identifier, "account": who, "method": method, "dataset": dataset, "status": "open",
                         "created": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")})
        return {"id": identifier, "cases": [case.slug for case in cases(dataset)],
                "left": CAP - scored_lately(who, dataset, datetime.datetime.now(datetime.UTC))}

    @server.put("/submissions/{identifier}/{path:path}")
    async def receive(identifier: str, path: str, request: Request, authorization: str | None = Header(None)) -> dict:
        submission = owned(identifier, caller(authorization))
        record, found = submission.record, _STORE_FILE.match(path)
        if record["status"] != "open":
            raise HTTPException(409, f"This submission is {record['status']}: it takes no more files.")
        if found is None or ".." in path.split("/") or found["case"] not in {c.slug for c in cases(record["dataset"])}:
            raise HTTPException(422, "A file goes under <case>.zarr/, the case one of the dataset's test cases.")
        content = await request.body()
        target = submission.stores / path
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".part")
        temporary.write_bytes(content)
        temporary.replace(target)  # a file sent twice replaces itself whole
        return {"sha256": hashlib.sha256(content).hexdigest()}

    @server.get("/submissions/{identifier}")
    def status(identifier: str, authorization: str | None = Header(None)) -> dict:
        submission = owned(identifier, caller(authorization))
        return {**submission.record, "received": submission.received()}

    @server.post("/submissions/{identifier}/score")
    def start(identifier: str, authorization: str | None = Header(None)) -> dict:
        who = caller(authorization)
        submission = owned(identifier, who)
        record = submission.record
        if record["status"] != "open":
            raise HTTPException(409, f"This submission is {record['status']}.")
        missing = [c.slug for c in cases(record["dataset"]) if not (submission.stores / f"{c.slug}.zarr" / "zarr.json").exists()]
        if missing:
            raise HTTPException(422, f"Cases not received yet: {', '.join(missing)}.")
        if scored_lately(who, record["dataset"], datetime.datetime.now(datetime.UTC)) >= CAP:
            raise HTTPException(429, f"{CAP} submissions on {record['dataset']} in {WINDOW.days} days already: the next one opens"
                                " when the oldest leaves the window.")
        submission.save({**record, "status": "scoring", "error": None})
        threading.Thread(target=score, args=(identifier, gpu), daemon=True).start()
        return {"status": "scoring"}

    return server


def serve(host: str, port: int, gpu: str) -> None:
    import uvicorn

    uvicorn.run(app(gpu), host=host, port=port)
