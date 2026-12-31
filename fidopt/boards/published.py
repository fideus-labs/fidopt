"""The benchmark's scores. Their one copy is on Hugging Face, one repository a license as the corpus (REPOS): one
Parquet table per task under ``scores/``, one line per case; a dataset's rows are in the repository of its ``use``.
The boards read their latest revision. Beside the tables, ``notes.json`` (the notes on results, tables.notes) and
``<machine>/machine.json`` (each reference machine's card) are in the first.

A line holds the row as ``fidopt run`` wrote it (``row``, JSON) and, for readers that want no JSON, the row's main
values as columns. ``scores/evaluations.parquet`` holds how each file of rows was scored (its ``.evaluation.yml``).

What this machine ran and did not publish yet stays in ``results/<machine>/<method>/<dataset>.json``, and a prompted
method's in ``<dataset>.<protocol>.json`` (prompted.py), its lines' dataset named so too, read over the published
rows: an agent sees its method beside the baselines without publishing anything. ``fidopt publish`` sends those files,
and ``--drop`` removes them once the hub holds them. A folder named by $FIDOPT_RESULTS stands alone: tuning's and the
tests' rows are never mixed with the benchmark's.

KonfAI Scout's reports, a vision model's reading of a result, are beside the scores under
``scout/<machine>/<method>/<dataset>.scout/<case>[--<structure>]/`` (``remarks``).
"""
import functools
import json
import os
import shutil
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import huggingface_hub

from ..corpus import builds, descriptor, results, slug, task, unslug, use

#: The scores of the datasets of each ``use``, as the corpus splits them (corpus.CORPORA)
REPOS = {"open": "fideus-labs/fidopt-results", "restricted": "fideus-labs/fidopt-results-restrictive"}
#: The tables that could not be read: the boards then hold this machine's rows alone, and fidopt table exits 1
UNREAD: set[str] = set()
TASKS = ("registration", "segmentation", "synthesis")
EVALUATIONS = "evaluations"
#: The most paths the hub answers for in one request: it refuses 1000 parameters
ASKED = 900
#: How grave KonfAI Scout says a remark is (konfai_scout/report.py)
SEVERITIES = ("minor", "moderate", "major", "critical")
#: The row's values kept as columns of a line, beside the row itself: its measures and costs, then what dates it.
NUMBERS = ("dice", "sdice", "dice_first", "dice_auc", "sdice_auc", "hd95", "tre", "sdlogj", "mae", "psnr", "ssim", "rtre", "seg_dice", "seg_hd95", "folds",
           "seconds", "ram_mb", "vram_mb")
TEXTS = ("error", "date", "built", "truth")
#: How the error of a case past what a run is given begins: the method's own limit, the one failure a published line holds
LIMITS = TOO_LARGE, NO_RAM, TOO_LONG = "out of GPU memory", "out of RAM", "out of time"
#: {(machine, method, dataset, case): row}, a prompted method's dataset named ``<dataset>.<protocol>`` (``board``)
Rows = dict[tuple[str, str, str, str], dict]


def named(dataset: str, protocol: str | None) -> str:
    """The name of a dataset's board, or of a prompted method's ``protocol`` on it: what ``board`` reads back."""
    return f"{dataset}.{protocol}" if protocol else dataset


def broken(row: dict) -> bool:
    """Whether a row's failure says nothing of the method: any but a case past the memory of its machine or its time."""
    return "error" in row and not row["error"].startswith(LIMITS)


def board(name: str) -> tuple[str, str | None]:
    """The dataset and the protocol of a board's name: ``<dataset>``, or ``<dataset>.<protocol>`` for a prompted
    method's rows (prompted.py), as their file is named. A dataset's name holds no dot."""
    dataset, _, protocol = name.partition(".")
    return dataset, protocol or None


def repo(dataset: str) -> str:
    """The repository of the dataset's scores and result images (``dataset`` may name a protocol's board)."""
    return REPOS["open" if use(descriptor(board(dataset)[0]).get("license")) == "open" else "restricted"]  # ask: with the restrictive


def kept_apart() -> bool:
    """Rows of a folder that stands alone (FIDOPT_RESULTS): no published row is read beside them."""
    return "FIDOPT_RESULTS" in os.environ


def _download(repository: str, path: str, at: str | None = None) -> Path | None:
    """The file ``path`` of ``repository`` at the revision ``at`` (None: the latest), from the local cache once
    fetched; None when that revision has none."""
    try:
        return Path(huggingface_hub.hf_hub_download(repository, path, repo_type="dataset", revision=at))
    except huggingface_hub.errors.RemoteEntryNotFoundError:  # the hub said so: an unreachable hub is an error
        return None


def _head(repository: str) -> str:
    """The revision ``repository`` is at."""
    return huggingface_hub.HfApi().dataset_info(repository, expand=["sha"]).sha


def _upload(repository: str, folder: Path, message: str, parent: str) -> str:
    """Send the tables in ``folder`` to ``repository``'s ``scores/`` in one commit, and return its revision. The hub
    refuses it when the repository is no longer at ``parent``: the tables would drop what another machine sent since."""
    return huggingface_hub.HfApi().upload_folder(repo_id=repository, repo_type="dataset", folder_path=folder, path_in_repo="scores",
                                                 commit_message=message, parent_commit=parent).oid


@functools.cache
def notes() -> list[dict]:
    """notes.json of the scores: the notes on results (tables.notes). Not read, the boards say so as for a table."""
    try:
        path = _download(REPOS["open"], "notes.json")
    except Exception as error:  # the network, a missing token
        print(f"fidopt: the notes on results could not be read ({type(error).__name__})", file=sys.stderr)
        UNREAD.add("notes")
        return []
    return json.loads(path.read_text()) if path else []


def machines() -> dict[str, dict]:
    """Each reference machine's card, <machine>/machine.json of the scores; none when they cannot be read."""
    try:
        names = [e.path for e in huggingface_hub.HfApi().list_repo_tree(REPOS["open"], repo_type="dataset") if not hasattr(e, "size")]  # the folders
    except Exception as error:  # the network, a missing token
        print(f"fidopt: the machines' cards could not be read ({type(error).__name__})", file=sys.stderr)
        return {}
    cards = {name: _download(REPOS["open"], f"{name}/machine.json") for name in sorted(names)}
    return {name: json.loads(path.read_text()) for name, path in cards.items() if path}


def images() -> set[str]:
    """The published rows' result images, each by its folder, <machine>/<method>/<dataset>/<case>; none when they cannot
    be read. They are asked for by path: the hub lists no repository of this many files (an empty list, and no error)."""
    paths = [f"{machine}/{slug(method)}/{name}/{case.replace('/', '__')}" for table in TASKS for name, lines in _table(table).items()
             for (method, machine), rows in lines.items() for case in rows]
    kept: set[str] = set()
    try:
        for repository in REPOS.values():
            here = {found.path for at in range(0, len(paths), ASKED)
                    for found in huggingface_hub.HfApi().get_paths_info(repository, paths[at:at + ASKED], repo_type="dataset")}
            if not here:  # each repository holds some
                raise LookupError(repository)
            kept |= here
    except Exception as error:  # the network, a missing token
        print(f"fidopt: the results' images could not be read ({type(error).__name__}: {error})", file=sys.stderr)
        return set()
    return kept


def remarks() -> list[dict]:
    """What KonfAI Scout found wrong in the published results, or in the ground truth they are scored against
    (``truth``), the gravest first: each remark it stands behind that has a place, ``box`` (its two corners, LPS). None
    of a repository that cannot be read, which is said, nor beside rows kept apart."""
    found = []
    if kept_apart():
        return found
    for repository in REPOS.values():
        try:
            at = _head(repository)
            paths = [entry.path for entry in huggingface_hub.HfApi().list_repo_tree(repository, "scout", recursive=True, revision=at, repo_type="dataset")
                     if entry.path.endswith("/report.json")]
            with ThreadPoolExecutor(8) as pool:
                files = list(pool.map(lambda path: _download(repository, path, at), paths))
            for path, file in zip(paths, files):
                try:
                    report = json.loads(file.read_text())
                    _, _, method, folder, case, _ = path.split("/")
                    case, _, structure = case.partition("--")
                    found += [{"dataset": folder.removesuffix(".scout"), "case": case, "method": unslug(method), "structure": structure,
                               "date": report["created_at"][:10], "truth": o["defect"] == "reference_error", "severity": o["severity"], "confidence": o["confidence"],
                               "defect": o["defect"], "text": o["description"], "report": f"{repository}/resolve/main/{path.removesuffix('/report.json')}", "id": o["id"],  # its pictures are beside it
                               "box": [o["box_mm"]["min"], o["box_mm"]["max"]]}
                              for o in report["observations"] if o["kind"] != "measured_property" and o["confidence"] >= 0.5 and o.get("box_mm")]
                except (AttributeError, KeyError, TypeError, ValueError) as error:  # this one alone is left out
                    print(f"fidopt: KonfAI Scout's report {path} is not written as one ({type(error).__name__}): it is not shown", file=sys.stderr)
        except huggingface_hub.errors.EntryNotFoundError:  # no report there
            continue
        except Exception as error:  # the network, a missing token
            print(f"fidopt: KonfAI Scout's reports of {repository} could not be read ({type(error).__name__}): they are not shown", file=sys.stderr)
    return sorted(found, key=lambda r: (-SEVERITIES.index(r["severity"]) if r["severity"] in SEVERITIES else 1, -r["confidence"]))


def answers() -> list[dict]:
    """What readers answered to KonfAI Scout's remarks, merged on the results repository: ``said`` is right, wrong, or
    other when something is wrong there, but in the other one of the result and the ground truth (scout.js). A reader
    counts once a remark, by their last answer; one not signed in is known by their browser (``reader``)."""
    at, repository = _head(REPOS["open"]), REPOS["open"]
    try:
        paths = sorted(entry.path for entry in huggingface_hub.HfApi().list_repo_tree(repository, "scout/answers", revision=at, repo_type="dataset"))
    except huggingface_hub.errors.EntryNotFoundError:  # nobody answered yet
        return []
    last = {}
    for path in paths:  # named by their date
        sent = json.loads(_download(repository, path, at).read_text())
        last |= {(sent["by"] or sent.get("reader") or path, a["report"], a["id"], a["date"]): a for a in sent["answers"]}
    return list(last.values())


def _read(path: Path | None, *columns: str) -> list[dict]:
    """The lines of a table: whose they are, and these ``columns``; none for a table the hub does not have."""
    import pyarrow.parquet as parquet
    return parquet.read_table(path, columns=["machine", "method", "dataset", *columns]).to_pylist() if path else []


@functools.cache
def _table(name: str) -> dict[str, dict[tuple[str, str], dict[str, str]]]:
    """{board: {(method, machine): {case: the row, still JSON}}} of the task's tables, a board a dataset or a prompted
    method's protocol on it (``board``). A table that cannot be read
    leaves the boards to this machine's rows, and says so: a board with a line missing must never look complete."""
    out: dict = {}
    for repository in REPOS.values():
        try:
            path = _download(repository, f"scores/{name}.parquet")
        except Exception as error:  # the network, a missing token, a repository this account cannot read
            print(f"fidopt: the published scores of {name} in {repository} could not be read ({type(error).__name__}): "
                  "only this machine's rows are shown. Offline, or HF_TOKEN not set?", file=sys.stderr)
            UNREAD.add(name)
            continue
        for line in _read(path, "case", "row"):
            out.setdefault(line["dataset"], {}).setdefault((line["method"], line["machine"]), {})[line["case"]] = line["row"]
    return out


def rows(dataset: str, protocol: str | None = None) -> dict[tuple[str, str], dict[str, dict]]:
    """{(method, machine): {case: row}} of the dataset, as published: of the methods given no prompt, or those of a
    prompted method's ``protocol``."""
    if kept_apart():
        return {}
    lines = _table(task(descriptor(dataset))).get(named(dataset, protocol), {})
    return {key: {case: json.loads(row) for case, row in cases.items()} for key, cases in lines.items()}


def scored() -> set[str]:
    """The datasets with published rows."""
    return set() if kept_apart() else {board(name)[0] for task_ in TASKS for name in _table(task_)}


def _lines(found: Rows) -> dict[str, list[dict]]:
    """The lines of each task's table, in a stable order: the same rows make the same table."""
    tables: dict[str, list[dict]] = {name: [] for name in TASKS}
    for (machine, method, dataset, case), row in sorted(found.items()):
        numbers = {k: float(row[k]) if isinstance(row.get(k), (int, float)) else None for k in NUMBERS}
        texts = {k: row[k] if isinstance(row.get(k), str) else None for k in TEXTS}
        tables[task(descriptor(board(dataset)[0]))].append({"machine": machine, "method": method, "dataset": dataset, "case": case,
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
    """The rows and scoring records of ``folder``, and their files; not those of ``fidopt score`` (``submitted/``), which
    are results computed elsewhere, for their author's eyes."""
    found: Rows = {}
    records = {}
    files = []
    for path in sorted(folder.glob("*/*/*.json")):
        machine, method = path.parent.parent.name, unslug(path.parent.name)
        if machine == "submitted":
            continue
        try:
            found |= {(machine, method, path.stem, row["case"]): row for row in json.loads(path.read_text())}
        except ValueError as error:
            raise SystemExit(f"{path} is no JSON ({error}): remove it, and run the line again") from None
        files.append(path)
        record = path.with_name(f"{path.stem}.evaluation.yml")
        if record.exists():
            records[(machine, method, path.stem)] = record.read_text()
            files.append(record)
    return found, records, files


def _hub(repository: str, at: str | None) -> tuple[Rows, dict[tuple[str, str, str], str]]:
    """Every row and scoring record ``repository`` holds at the revision ``at`` (None: its latest)."""
    found: Rows = {}
    for name in TASKS:
        for line in _read(_download(repository, f"scores/{name}.parquet", at), "case", "row"):
            found[(line["machine"], line["method"], line["dataset"], line["case"])] = json.loads(line["row"])
    records = _read(_download(repository, f"scores/{EVALUATIONS}.parquet", at), "evaluation")
    return found, {(x["machine"], x["method"], x["dataset"]): x["evaluation"] for x in records}


def _same(a: object, b: object) -> bool:
    """Equal rows: compared as text, a NaN being equal to itself once read back."""
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def _refuse_stale(found: Rows) -> None:
    """Stop at a row of a case that is not one of its dataset's test cases (a development case's, or one the dataset no
    longer has), or of another build of its case than the one its dataset records: it must be run again."""
    tests = {d: set(descriptor(board(d)[0])["cases"]) for d in {key[2] for key in found}}
    if strays := sorted(key for key in found if key[3] not in tests[key[2]]):
        raise SystemExit(f"{len(strays)} rows of cases that are not test cases of their dataset, {'/'.join(strays[0])} the "
                         "first: a development case's rows are for your own eyes, and a case the dataset no longer has is "
                         "on no board; remove them from the file, never published")
    now = {d: builds(board(d)[0], {key[3] for key in found if key[2] == d}) for d in {key[2] for key in found}}
    if stale := sorted(key for key, row in found.items() if now[key[2]][key[3]] not in (None, row.get("built"))):
        raise SystemExit(f"{len(stale)} rows of another build than their dataset records, {'/'.join(stale[0])} the first: "
                         "run them again (fidopt run)")


def _refuse_unpublished(found: Rows) -> None:
    """Stop at a row of a method that is not published or does not say what its weights saw; the zero field's and the
    rows scored from files (``fidopt score``, never among them: ``_local``) are not an app's."""
    from ..run import described, undeclared
    if tuned := sorted({key[1] for key, row in found.items() if "set" in row or "apps" in row}):
        raise SystemExit(f"{', '.join(tuned)}: rows of settings of your own (--set) or of an app from a folder (FIDOPT_APPS), "
                         "never published: the boards run the published app as its app.json says")
    if unknown := sorted({key[1] for key in found if key[0] != "none"
                          and (not described(key[1]) or undeclared(key[1]))}):
        raise SystemExit(f"{', '.join(unknown)}: not a published method that says what its weights saw. Its pull request "
                         "on the apps repository of its task comes first")


def _refuse_partial(found: Rows, held: Rows) -> None:
    """Stop at a line that is not whole, with the rows the hub holds of it, or that has a failed case (``broken``), or whose cases
    did not run the same app with the same KonfAI: a mean over them would be no version's."""
    for line in sorted({key[:3] for key in found}):
        cases = descriptor(board(line[2])[0])["cases"]
        rows = {c: found.get((*line, c), held.get((*line, c), {"error": ""})) for c in cases}
        if left := [c for c, row in rows.items() if broken(row)]:
            raise SystemExit(f"{'/'.join(line)}: {len(left)} of its {len(cases)} cases missing or failed, {left[0]} the first: only a "
                             "whole line is published, nothing sent; run it again (fidopt run)")
        if len({tuple(row.get(k) for k in ("app", "version", "app_revision", "konfai")) for row in rows.values()}) > 1:
            raise SystemExit(f"{'/'.join(line)}: its cases ran different versions of the app or of KonfAI, nothing sent; run it again "
                             "without --case: the cases of an older version run again (fidopt run)")


def publish(folder: Path | None = None, drop: bool = False) -> dict[str, str]:
    """Send the rows of ``folder`` (this machine's) to the hub, each to the repository of its dataset, over what it
    holds, a row replacing that of its case; a row of another
    build of its case than the one its dataset records is refused (stale: run it again), as is a line not whole. The tables are read back from
    each commit and compared before anything is removed. Returns the revision of each repository sent to."""
    if "FIDOPT_RESULTS" in os.environ:  # rows kept apart (a tuning's, a study's) are not the benchmark's
        raise SystemExit("FIDOPT_RESULTS is set: these rows are kept apart from the benchmark's and are never published")
    if "FIDOPT_APPS" in os.environ:  # an app of that folder would pass for the published one of its name
        raise SystemExit("FIDOPT_APPS is set: only rows of published apps are sent; unset it")
    if "FIDOPT_DATASETS" in os.environ:  # nor a dataset, or a truth, of a local copy
        raise SystemExit("FIDOPT_DATASETS is set: only rows on the corpus as published are sent; unset it")
    folder = folder or results()
    found, records, files = _local(folder)
    if not found:
        raise SystemExit(f"no rows to publish under {Path(folder).resolve()}")
    _refuse_unpublished(found)
    _refuse_stale(found)
    tables = {}
    for repository in sorted({repo(key[2]) for key in found}):  # every table read before anything is sent
        try:
            tables[repository] = (at := _head(repository), *_hub(repository, at))
        except Exception as error:  # the network, a missing token: nothing is sent over a table that was not read
            raise SystemExit(f"{repository} could not be read ({type(error).__name__}: {error}): nothing sent. Is HF_TOKEN set?") from None
    _refuse_partial(found, {key: row for _, held, _ in tables.values() for key, row in held.items()})
    sent = {}
    for repository, (head, held, recorded) in tables.items():
        mine = {key: row for key, row in found.items() if repo(key[2]) == repository}
        merged = {**held, **mine}
        scored_as = {**recorded, **{key: text for key, text in records.items() if repo(key[2]) == repository}}
        try:
            with tempfile.TemporaryDirectory() as scratch:
                write(merged, scored_as, Path(scratch))
                at = _upload(repository, Path(scratch), f"{len(mine)} rows", head)
            back, recorded_back = _hub(repository, at)
        except Exception as error:  # sending again is harmless: a row replaces that of its case
            raise SystemExit(f"{repository}: {type(error).__name__}: {error}; sent before it: {', '.join(sent) or 'nothing'}; "
                             "nothing removed, publish again (HF_TOKEN must be allowed to write there)") from None
        if back.keys() != merged.keys() or recorded_back != scored_as \
                or any(not _same(back[key], row) for key, row in merged.items()):
            raise SystemExit(f"{repository} at {at} does not hold the rows sent: nothing removed")
        sent[repository] = at
    if drop:
        for path in files:
            path.unlink()
        for method in {path.parent for path in files}:
            if not any(method.iterdir()):
                shutil.rmtree(method)
    return sent

