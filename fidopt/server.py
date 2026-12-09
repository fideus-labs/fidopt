"""The scoring server: a test line for results computed elsewhere, scored against a truth the caller never sees.

    fidopt server [--host 127.0.0.1] [--port 8000]   # FIDOPT_DATA: the corpus, with its truth;
                                                      # FIDOPT_SERVER: the server's own folder

An account is a Hugging Face account: the caller's token (``Authorization: Bearer``), resolved by ``whoami``; the
server keeps nothing of it. A submission names a method and a dataset, then receives one result a test case (a field,
a label map or a synthetic image, submit.py) as a Zarr store, ``<case>.zarr``, file by file: a file sent again replaces itself, so an interrupted upload resumes where it
stopped. Once every case is in, it is scored by the benchmark's own evaluation and answered with its line, the means
over the cases, never a case's score. An account scores a dataset three times in thirty days; a submission refused
before its scoring (a case missing, a store unreadable, a result off the case's grid) does not count.

The log, one JSON line a scored submission (who, what, when, the hash of every file received, the line, the server's
commit, KonfAI's version, the corpus' checksums), is the server's record; with FIDOPT_SERVER_LOG_REPO it is copied
after each submission to that private Hugging Face dataset repository (FIDOPT_SERVER_TOKEN may write there), so
that losing the machine loses nothing. The results are deleted once scored. A submission caught scoring by a restart
opens again, its files kept.
"""
import contextlib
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

from .corpus import REPOSITORY, RESULTS, cases, datasets, descriptor, label_map_flaw, task

CAP, WINDOW = 3, datetime.timedelta(days=30)
_STORE_FILE = re.compile(r"^(?P<case>[^/]+)\.zarr/(?P<rest>[A-Za-z0-9_./-]+)$")
_scoring = threading.Lock()  # one evaluation at a time: it holds the machine
_accepting = threading.Lock()  # a quota read and its reservation, one request at a time
#: What a store may be, as submit.py writes it: a Zarr v3 array of numbers, through these codecs only (a codec that
#: unpickles would run the sender's code here)
DTYPES = {"int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64", "float32", "float64"}
CODECS = {"bytes", "zstd", "numcodecs.zfpy"}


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
    """How many of the account's submissions on the dataset were scored in the window, or are being scored."""
    scoring = [json.loads(p.read_text()) for p in (root() / "submissions").glob("*/submission.json")]
    logged = {entry["id"] for entry in log() if entry["account"] == who and entry["dataset"] == dataset
              and now - datetime.datetime.fromisoformat(entry["time"]) < WINDOW}
    # one logged and not yet marked scored (the log is being copied) counts once
    return len(logged) + sum(1 for r in scoring if r["status"] == "scoring" and r["account"] == who and r["dataset"] == dataset
                             and r["id"] not in logged)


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
        held = {}
        try:
            files = sorted(p for p in self.stores.rglob("*") if p.is_file())
        except FileNotFoundError:  # the scoring deleted the stores, or never had any
            return held
        for p in files:
            with contextlib.suppress(FileNotFoundError):  # deleted once scored while it was listed: a status asked during the scoring
                held[str(p.relative_to(self.stores))] = hashlib.sha256(p.read_bytes()).hexdigest()
        return held


def reopen_interrupted() -> None:
    """A submission caught scoring by a restart opens again: its files are kept, it is scored when asked again."""
    for path in (root() / "submissions").glob("*/submission.json"):
        record = json.loads(path.read_text())
        if record["status"] == "scoring":
            Submission(record["id"]).save({**record, "status": "open"})


def result_of(case, path: Path) -> sitk.Image:
    """The result a store holds, on its case's grid: a field on the fixed grid, components last; a label map of whole
    numbers or a synthetic image on the case image's grid. The store's attributes say its grid (spacing, origin,
    direction), held to the case's as fidopt score holds a file."""
    import zarr

    from . import store
    from .fields import off_grid

    kind = task(descriptor(case.dataset))
    meta = json.loads((path / "zarr.json").read_text())
    if (meta.get("zarr_format") != 3 or meta.get("node_type") != "array" or meta.get("data_type") not in DTYPES
            or not {c.get("name") for c in meta.get("codecs", [])} <= CODECS):
        raise ValueError(f"{case.name}: a Zarr v3 array of numbers, as fidopt submit writes it, is expected")
    stored = zarr.open_array(str(path), mode="r", zarr_format=3)
    array = np.asarray(stored[:])
    reader = store.geometry(case.fixed if kind == "registration" else case.image)
    expected = (*reader.GetSize()[::-1], *([reader.GetDimension()] if kind == "registration" else []))
    if array.shape != expected:
        raise ValueError(f"{case.name}: a {RESULTS[kind]} of shape {expected} (the case's grid"
                         f"{', components last' if kind == 'registration' else ''}) is expected, got {array.shape}")
    grid = [stored.attrs.get(k) for k in ("spacing", "origin", "direction")]
    if None in grid:
        raise ValueError(f"{case.name}: the store's attributes say its grid: spacing, origin, direction (fidopt submit)")
    sent = sitk.Image(reader.GetSize(), sitk.sitkUInt8)
    sent.SetSpacing(grid[0]), sent.SetOrigin(grid[1]), sent.SetDirection(grid[2])
    if off := off_grid(sent, reader, f"the {RESULTS[kind]}"):
        raise ValueError(f"{case.name}: {off}")
    if kind == "segmentation" and (flaw := label_map_flaw(array) if np.issubdtype(array.dtype, np.integer) else
                                   f"it holds {array.dtype}, not whole numbers"):
        raise ValueError(f"{case.name}: not a label map, {flaw}")
    array = array.astype(np.int32 if kind == "segmentation" else np.float32)
    if not np.isfinite(array).all():
        raise ValueError(f"{case.name}: the {RESULTS[kind]} holds non-finite values")
    result = sitk.GetImageFromArray(array, isVector=kind == "registration")
    result.SetOrigin(reader.GetOrigin())
    result.SetSpacing(reader.GetSpacing())
    result.SetDirection(reader.GetDirection())
    return result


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
    """Score a submission whose every case is in: its line, its log entry; the results deleted. A refusal leaves it
    open and uncounted."""
    from . import tables
    from .run import run

    submission = Submission(identifier)
    record = submission.record
    with _scoring:
        work = submission.folder / "work"
        try:
            results = work / "outputs"
            results.mkdir(parents=True, exist_ok=True)
            for case in cases(record["dataset"]):
                sitk.WriteImage(result_of(case, submission.stores / f"{case.slug}.zarr"), str(results / f"{case.slug}.nii.gz"))
            previous = os.environ.get("FIDOPT_RESULTS")
            os.environ["FIDOPT_RESULTS"] = str(work / "results")  # the server's rows, never the repository's
            try:
                rows = json.loads(run(record["method"], record["dataset"], None, gpu, "server", 0, results, again=True).read_text())
            finally:
                os.environ.pop("FIDOPT_RESULTS") if previous is None else os.environ.update(FIDOPT_RESULTS=previous)
            # the line as the boards make it: a failed registration counted as unregistered against the repository's zero
            # field, a failed segmentation as an empty map
            line = tables.public(tables.line(record["dataset"], record["method"], {row["case"]: row for row in rows}))
        except Exception as error:  # noqa: BLE001 - the sender's files are anything: a refusal, never a submission stuck scoring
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
                for name in datasets() if descriptor(name).get("cases")}

    @server.post("/submissions")
    def create(body: dict, authorization: str | None = Header(None)) -> dict:
        who = caller(authorization)
        method, dataset = str(body.get("method", "")), str(body.get("dataset", ""))
        if not re.fullmatch(r"[A-Za-z0-9_.@-]{1,80}", method):
            raise HTTPException(422, "A method is named with letters, digits and _ . @ -, at most 80.")
        if dataset not in datasets() or not descriptor(dataset).get("cases"):
            raise HTTPException(404, f"No dataset '{dataset}' here.")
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
        with _accepting:  # the place is taken before another request counts them
            if scored_lately(who, record["dataset"], datetime.datetime.now(datetime.UTC)) >= CAP:
                raise HTTPException(429, f"{CAP} submissions on {record['dataset']} in {WINDOW.days} days already: the next"
                                    " one opens when the oldest leaves the window.")
            submission.save({**record, "status": "scoring", "error": None})
        threading.Thread(target=score, args=(identifier, gpu), daemon=True).start()
        return {"status": "scoring"}

    return server


def serve(host: str, port: int, gpu: str) -> None:
    import uvicorn

    uvicorn.run(app(gpu), host=host, port=port)
