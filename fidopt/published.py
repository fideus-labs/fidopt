"""The benchmark's scores. Their one copy is the Hugging Face dataset fideus-labs/fidopt-results: one Parquet table per
task under ``scores/``, one line per case. ``results/published.json`` pins the revision the boards read, so that a
commit of this repository always gives the same boards.

A line holds the row as ``fidopt run`` wrote it (``row``, JSON) and, for readers that want no JSON, the row's main
values as columns. ``scores/evaluations.parquet`` holds how each file of rows was scored (its ``.evaluation.yml``).

What this machine ran and did not publish yet stays in ``results/<machine>/<method>/<dataset>.json``, read over the
published rows: an agent sees its method beside the baselines without publishing anything. ``fidopt publish`` sends those
files, and ``--drop`` removes them once the hub holds them. A folder named by $FIDOPT_RESULTS stands alone: tuning's and
the tests' rows are never mixed with the benchmark's.
"""
import functools
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

from .corpus import REPOSITORY, builds, descriptor, results, task

REPO = "fideus-labs/fidopt-results"
PIN = REPOSITORY / "results" / "published.json"
#: The tables that could not be read: the boards then hold this machine's rows alone, and fidopt table exits 1
UNREAD: set[str] = set()
TASKS = ("registration", "segmentation", "synthesis")
EVALUATIONS = "evaluations"
#: The row's values kept as columns of a line, beside the row itself: its measures and costs, then what dates it.
NUMBERS = ("dice", "sdice", "hd95", "tre", "sdlogj", "mae", "psnr", "ssim", "rtre", "seg_dice", "seg_hd95", "folds",
           "seconds", "ram_mb", "vram_mb")
TEXTS = ("error", "date", "built")
#: {(machine, method, dataset, case): row}
Rows = dict[tuple[str, str, str, str], dict]


def revision() -> str | None:
    """The pinned revision, or None: nothing published yet, or a folder of rows that stands alone."""
    if "FIDOPT_RESULTS" in os.environ or not PIN.exists():
        return None
    return json.loads(PIN.read_text())["revision"]


def _download(name: str, at: str | None) -> Path | None:
    """The table ``name`` at the revision ``at``, from the local cache once fetched; None when that revision has none."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import RemoteEntryNotFoundError  # the hub said so: an unreachable hub is an error
    try:
        return Path(hf_hub_download(REPO, f"scores/{name}.parquet", repo_type="dataset", revision=at))
    except RemoteEntryNotFoundError:
        return None


def _upload(folder: Path, message: str) -> str:
    """Send the tables of ``folder`` in one commit, and return its revision."""
    from huggingface_hub import HfApi
    return HfApi().upload_folder(repo_id=REPO, repo_type="dataset", folder_path=folder, path_in_repo="scores",
                                 commit_message=message).oid


def _read(path: Path, columns: list[str]) -> list[dict]:
    import pyarrow.parquet as parquet
    return parquet.read_table(path, columns=columns).to_pylist()


@functools.lru_cache(maxsize=None)
def _table(name: str, at: str) -> dict[str, dict[tuple[str, str], dict[str, str]]]:
    """{dataset: {(method, machine): {case: the row, still JSON}}}. A table that cannot be read leaves the boards to this
    machine's rows, and says so: a board with a line missing must never look complete."""
    try:
        path = _download(name, at)
    except Exception as error:  # the network, a missing token, a repository private for now
        print(f"fidopt: the published scores of {name} could not be read ({type(error).__name__}): "
              "only this machine's rows are shown. Is HF_TOKEN set?", file=sys.stderr)
        UNREAD.add(name)
        return {}
    out: dict = {}
    for line in _read(path, ["machine", "method", "dataset", "case", "row"]) if path else []:
        out.setdefault(line["dataset"], {}).setdefault((line["method"], line["machine"]), {})[line["case"]] = line["row"]
    return out


def rows(dataset: str) -> dict[tuple[str, str], dict[str, dict]]:
    """{(method, machine): {case: row}} of the dataset at the pinned revision."""
    if not (at := revision()):
        return {}
    lines = _table(task(descriptor(dataset)), at).get(dataset, {})
    return {key: {case: json.loads(row) for case, row in cases.items()} for key, cases in lines.items()}


def scored() -> set[str]:
    """The datasets with rows at the pinned revision."""
    return {dataset for name in TASKS for dataset in _table(name, at)} if (at := revision()) else set()


def _lines(found: Rows) -> dict[str, list[dict]]:
    """The lines of each task's table, in a stable order: the same rows make the same table."""
    tables: dict[str, list[dict]] = {name: [] for name in TASKS}
    for (machine, method, dataset, case), row in sorted(found.items()):
        numbers = {k: float(row[k]) if isinstance(row.get(k), (int, float)) else None for k in NUMBERS}
        texts = {k: row[k] if isinstance(row.get(k), str) else None for k in TEXTS}
        tables[task(descriptor(dataset))].append({"machine": machine, "method": method, "dataset": dataset, "case": case,
                                                  **numbers, **texts, "row": json.dumps(row)})
    return tables


def write(found: Rows, records: dict[tuple[str, str, str], str], folder: Path) -> None:
    """Write the tables of the rows ``found`` and of the scoring ``records`` into ``folder``. The columns are stated:
    a task without a value in a column keeps it, so that a reader's query works on every table."""
    import pyarrow
    import pyarrow.parquet as parquet
    schema = pyarrow.schema([*[(k, pyarrow.string()) for k in ("machine", "method", "dataset", "case")],
                             *[(k, pyarrow.float64()) for k in NUMBERS], *[(k, pyarrow.string()) for k in TEXTS],
                             ("row", pyarrow.string())])
    for name, lines in _lines(found).items():
        parquet.write_table(pyarrow.Table.from_pylist(lines, schema), folder / f"{name}.parquet", compression="zstd")
    lines = [{"machine": m, "method": k, "dataset": d, "evaluation": text} for (m, k, d), text in sorted(records.items())]
    schema = pyarrow.schema([(k, pyarrow.string()) for k in ("machine", "method", "dataset", "evaluation")])
    parquet.write_table(pyarrow.Table.from_pylist(lines, schema), folder / f"{EVALUATIONS}.parquet", compression="zstd")


def _local(folder: Path) -> tuple[Rows, dict[tuple[str, str, str], str], list[Path]]:
    """The rows and scoring records of ``folder``, and their files."""
    found: Rows = {}
    records = {}
    files = []
    for path in sorted(folder.glob("*/*/*.json")):
        machine, method = path.parent.parent.name, path.parent.name
        found |= {(machine, method, path.stem, row["case"]): row for row in json.loads(path.read_text())}
        files.append(path)
        record = path.with_name(f"{path.stem}.evaluation.yml")
        if record.exists():
            records[(machine, method, path.stem)] = record.read_text()
            files.append(record)
    return found, records, files


def _hub(at: str | None) -> tuple[Rows, dict[tuple[str, str, str], str]]:
    """Every row and scoring record the hub holds at the revision ``at`` (None: its latest)."""
    found: Rows = {}
    for name in TASKS:
        path = _download(name, at)
        for line in _read(path, ["machine", "method", "dataset", "case", "row"]) if path else []:
            found[(line["machine"], line["method"], line["dataset"], line["case"])] = json.loads(line["row"])
    path = _download(EVALUATIONS, at)
    columns = ["machine", "method", "dataset", "evaluation"]
    records = {(x["machine"], x["method"], x["dataset"]): x["evaluation"] for x in (_read(path, columns) if path else [])}
    return found, records


def _same(a: object, b: object) -> bool:
    """Equal rows: compared as text, a NaN being equal to itself once read back."""
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def publish(folder: Path | None = None, drop: bool = False) -> str:
    """Send the rows of ``folder`` (this machine's) to the hub, over what it holds, a row replacing that of its case;
    a row of another build of its case than the one the repository records is refused (stale: run it again). The
    tables are read back from the commit and compared before anything is pinned or removed. Returns the revision."""
    if "FIDOPT_RESULTS" in os.environ:  # rows kept apart (a tuning's, a study's) are not the benchmark's
        raise SystemExit("FIDOPT_RESULTS is set: these rows are kept apart from the benchmark's and are never published")
    folder = folder or results()
    found, records, files = _local(folder)
    if not found:
        raise SystemExit(f"no rows to publish under {folder}")
    asked: dict[str, set[str]] = {}
    for (_, _, dataset, case) in found:
        asked.setdefault(dataset, set()).add(case)
    now = {dataset: builds(dataset, cases) for dataset, cases in asked.items()}
    if stale := sorted(key for key, row in found.items() if now[key[2]][key[3]] not in (None, row.get("built"))):
        raise SystemExit(f"{len(stale)} rows of another build than the repository records, {'/'.join(stale[0])} the first: "
                         "run them again (fidopt run)")
    held, recorded = _hub(None)
    merged, scored_as = {**held, **found}, {**recorded, **records}
    with tempfile.TemporaryDirectory() as scratch:
        write(merged, scored_as, Path(scratch))
        at = _upload(Path(scratch), f"{len(found)} rows of {len(files)} files")
    back, recorded_back = _hub(at)
    if not _same(sorted(map(list, back)), sorted(map(list, merged))) or recorded_back != scored_as \
            or any(not _same(back[key], row) for key, row in merged.items()):
        raise SystemExit(f"revision {at} does not hold the rows sent: nothing pinned, nothing removed")
    PIN.parent.mkdir(exist_ok=True)
    PIN.write_text(json.dumps({"revision": at}) + "\n")
    if drop:
        for path in files:
            path.unlink()
        for method in {path.parent for path in files}:
            if not any(method.iterdir()):
                shutil.rmtree(method)
    return at
