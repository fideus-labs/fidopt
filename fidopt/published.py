"""The benchmark's scores. Their one copy is on Hugging Face, one repository a licence as the corpus (REPOS): one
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

A contributor's rows come as a pull request (``propose``, ``fidopt publish --pr``) that adds them under
``submissions/<machine>/<method>/<dataset>.json``, once their method is published; a maintainer runs a few of their
cases again (``accept``, ``fidopt publish --accept``) and publishes them as the line of ``<account>:<machine>``.

KonfAI Scout's reports (scout.py) are published beside the scores, under ``scout/``, laid out as they are beside the
rows: ``scout/<machine>/<method>/<dataset>.scout/<case>/``. The site reads those of the open datasets at the latest revision of their repository.
"""
import functools
import json
import math
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

from .corpus import builds, descriptor, results, task, unslug

#: The scores of the datasets of each ``use``, as the corpus splits them (corpus.CORPORA)
REPOS = {"open": "fideus-labs/fidopt-results", "non-commercial": "fideus-labs/fidopt-results-restrictive"}
#: The tables that could not be read: the boards then hold this machine's rows alone, and fidopt table exits 1
UNREAD: set[str] = set()
TASKS = ("registration", "segmentation", "synthesis")
EVALUATIONS = "evaluations"
#: The row's values kept as columns of a line, beside the row itself: its measures and costs, then what dates it.
NUMBERS = ("dice", "sdice", "dice_first", "dice_auc", "sdice_auc", "hd95", "tre", "sdlogj", "mae", "psnr", "ssim", "rtre", "seg_dice", "seg_hd95", "folds",
           "seconds", "ram_mb", "vram_mb")
TEXTS = ("error", "date", "built", "truth")
#: {(machine, method, dataset, case): row}, a prompted method's dataset named ``<dataset>.<protocol>`` (``board``)
Rows = dict[tuple[str, str, str, str], dict]


def named(dataset: str, protocol: str | None) -> str:
    """The name of a dataset's board, or of a prompted method's ``protocol`` on it: what ``board`` reads back."""
    return f"{dataset}.{protocol}" if protocol else dataset


def board(name: str) -> tuple[str, str | None]:
    """The dataset and the protocol of a board's name: ``<dataset>``, or ``<dataset>.<protocol>`` for a prompted
    method's rows (prompted.py), as their file is named. A dataset's name holds no dot."""
    dataset, _, protocol = name.partition(".")
    return dataset, protocol or None


def repo(dataset: str) -> str:
    """The repository of the dataset's scores and result images (``dataset`` may name a protocol's board)."""
    return REPOS["open" if descriptor(board(dataset)[0]).get("use", "open") == "open" else "non-commercial"]  # ask: with the restrictive


def kept_apart() -> bool:
    """Rows of a folder that stands alone (FIDOPT_RESULTS): no published row is read beside them."""
    return "FIDOPT_RESULTS" in os.environ


def _download(repository: str, path: str, at: str | None = None) -> Path | None:
    """The file ``path`` of ``repository`` at the revision ``at`` (None: the latest), from the local cache once
    fetched; None when that revision has none."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import RemoteEntryNotFoundError  # the hub said so: an unreachable hub is an error
    try:
        return Path(hf_hub_download(repository, path, repo_type="dataset", revision=at))
    except RemoteEntryNotFoundError:
        return None


def _upload(repository: str, folder: Path, message: str, where: str = "scores", replaced: list[str] | None = None) -> str:
    """Send ``folder`` (the tables, or reports for ``scout``) to ``repository`` in one commit, and return its revision.
    What the hub holds under ``replaced`` (patterns under ``where``) and ``folder`` does not is removed in that commit."""
    from huggingface_hub import HfApi
    return HfApi().upload_folder(repo_id=repository, repo_type="dataset", folder_path=folder, path_in_repo=where,
                                 commit_message=message, delete_patterns=replaced).oid


@functools.cache
def revision() -> str | None:
    """The latest revision of the open datasets' scores: the one the site reads KonfAI Scout's reports at, and a
    correction is drawn on. None for rows kept apart, or a hub that cannot be read, which is said."""
    if kept_apart():
        return None
    from huggingface_hub import HfApi
    try:
        return HfApi().dataset_info(REPOS["open"]).sha
    except Exception as error:  # the network, a missing token
        print(f"fidopt: {REPOS['open']} could not be read ({type(error).__name__}): no published report is shown", file=sys.stderr)
        return None


def reports() -> Path | None:
    """The folder of KonfAI Scout's published reports on the open datasets at ``revision()``, from the local cache once
    fetched; None when there is none or the hub cannot be read, which is said."""
    if not (at := revision()):
        return None
    from huggingface_hub import HfApi, snapshot_download
    from huggingface_hub.errors import EntryNotFoundError
    try:  # ponytail: every report is fetched; name the files a page shows once the reports weigh on a build
        next(iter(HfApi().list_repo_tree(REPOS["open"], path_in_repo="scout", repo_type="dataset", revision=at)), None)
        return Path(snapshot_download(REPOS["open"], repo_type="dataset", revision=at, allow_patterns="scout/**")) / "scout"
    except EntryNotFoundError:  # no report published at that revision: nothing to fetch, and nothing to list
        return None
    except Exception as error:  # the network, a missing token
        print(f"fidopt: KonfAI Scout's published reports could not be read ({type(error).__name__}): "
              "only this machine's are shown. Is HF_TOKEN set?", file=sys.stderr)
        return None


def _send_reports(repository: str, folder: Path, found: list[Path]) -> None:
    """Send KonfAI Scout's reports ``found`` (case folders under ``folder``) to ``repository``, each report replacing
    that of its case. A report names the files it read by their paths on this machine: their file names are sent
    instead, and what else lies under this machine's home (a measurement's work folder) is written from ``~``."""
    with tempfile.TemporaryDirectory() as scratch:
        for case in found:
            copy = shutil.copytree(case, Path(scratch) / case.relative_to(folder))
            report = json.loads((case / "report.json").read_text())
            local = [held.get("path") for held in report["case"]["inputs"].values()] + [report.get("transcript_path")]
            for name in ("report.json", "report.md"):
                if (copy / name).exists():
                    text = (copy / name).read_text()
                    for path in sorted(filter(None, local), key=len, reverse=True):
                        text = text.replace(path, Path(path).name)
                    (copy / name).write_text(text.replace(str(Path.home()), "~"))
        # a report replaces its case's whole: a view the former one cited and this one does not goes with it
        _upload(repository, Path(scratch), f"{len(found)} reports of KonfAI Scout", "scout",
                [f"{case.relative_to(folder).as_posix()}/**" for case in found])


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
    from huggingface_hub import HfApi
    try:
        names = [e.path for e in HfApi().list_repo_tree(REPOS["open"], repo_type="dataset") if "/" not in e.path]
    except Exception as error:  # the network, a missing token
        print(f"fidopt: the machines' cards could not be read ({type(error).__name__})", file=sys.stderr)
        return {}
    cards = {name: _download(REPOS["open"], f"{name}/machine.json") for name in sorted(names)}
    return {name: json.loads(path.read_text()) for name, path in cards.items() if path}


def _read(path: Path, columns: list[str]) -> list[dict]:
    import pyarrow.parquet as parquet
    return parquet.read_table(path, columns=columns).to_pylist()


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
                  "only this machine's rows are shown. Is HF_TOKEN set?", file=sys.stderr)
            UNREAD.add(name)
            continue
        for line in _read(path, ["machine", "method", "dataset", "case", "row"]) if path else []:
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
        found |= {(machine, method, path.stem, row["case"]): row for row in json.loads(path.read_text())}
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
        path = _download(repository, f"scores/{name}.parquet", at)
        for line in _read(path, ["machine", "method", "dataset", "case", "row"]) if path else []:
            found[(line["machine"], line["method"], line["dataset"], line["case"])] = json.loads(line["row"])
    path = _download(repository, f"scores/{EVALUATIONS}.parquet", at)
    columns = ["machine", "method", "dataset", "evaluation"]
    records = {(x["machine"], x["method"], x["dataset"]): x["evaluation"] for x in (_read(path, columns) if path else [])}
    return found, records


def _same(a: object, b: object) -> bool:
    """Equal rows: compared as text, a NaN being equal to itself once read back."""
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def _refuse_stale(found: Rows) -> None:
    """Stop at a row of another build of its case than the one its dataset records: it must be run again."""
    now = {d: builds(board(d)[0], {key[3] for key in found if key[2] == d}) for d in {key[2] for key in found}}
    if stale := sorted(key for key, row in found.items() if now[key[2]][key[3]] not in (None, row.get("built"))):
        raise SystemExit(f"{len(stale)} rows of another build than their dataset records, {'/'.join(stale[0])} the first: "
                         "run them again (fidopt run)")


def _refuse_unpublished(found: Rows) -> None:
    """Stop at a row of a method that is not published or does not say what its weights saw; the zero field's and the
    rows scored from files (``fidopt score``, never among them: ``_local``) are not an app's."""
    from .run import described, undeclared
    if unknown := sorted({key[1] for key in found if key[0] != "none"
                          and (not described(key[1]) or undeclared(key[1]))}):
        raise SystemExit(f"{', '.join(unknown)}: not a published method that says what its weights saw. Its pull request "
                         "on the apps repository of its task comes first")


def publish(folder: Path | None = None, drop: bool = False) -> dict[str, str]:
    """Send the rows of ``folder`` (this machine's) to the hub, each to the repository of its dataset, over what it
    holds, a row replacing that of its case, and KonfAI Scout's reports of those results before them; a row of another
    build of its case than the one its dataset records is refused (stale: run it again). The tables are read back from
    each commit and compared before anything is removed. Returns the revision of each repository sent to."""
    if "FIDOPT_RESULTS" in os.environ:  # rows kept apart (a tuning's, a study's) are not the benchmark's
        raise SystemExit("FIDOPT_RESULTS is set: these rows are kept apart from the benchmark's and are never published")
    folder = folder or results()
    found, records, files = _local(folder)
    if not found:
        raise SystemExit(f"no rows to publish under {folder}")
    _refuse_unpublished(found)
    _refuse_stale(found)
    sent, reported, shipped = {}, [path.parent for path in sorted(folder.glob("*/*/*.scout/*/report.json"))], []
    for repository in sorted({repo(key[2]) for key in found}):
        mine = {key: row for key, row in found.items() if repo(key[2]) == repository}
        held, recorded = _hub(repository, None)
        merged = {**held, **mine}
        scored_as = {**recorded, **{key: text for key, text in records.items() if repo(key[2]) == repository}}
        if theirs := [case for case in reported if repo(case.parent.name.removesuffix(".scout")) == repository]:
            _send_reports(repository, folder, theirs)
            shipped += theirs
        with tempfile.TemporaryDirectory() as scratch:
            write(merged, scored_as, Path(scratch))
            at = _upload(repository, Path(scratch), f"{len(mine)} rows")
        back, recorded_back = _hub(repository, at)
        if not _same(sorted(map(list, back)), sorted(map(list, merged))) or recorded_back != scored_as \
                or any(not _same(back[key], row) for key, row in merged.items()):
            raise SystemExit(f"{repository} at {at} does not hold the rows sent: nothing removed")
        sent[repository] = at
    if drop:
        for path in files:
            path.unlink()
        for case in shipped:
            shutil.rmtree(case)
        for kept in {case.parent for case in shipped}:
            if not any(kept.iterdir()):
                kept.rmdir()
        for method in {path.parent for path in files}:
            if not any(method.iterdir()):
                shutil.rmtree(method)
    return sent


#: Where a pull request on a scores repository puts a contributor's rows, laid out as results/ is
SUBMISSIONS = "submissions"
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")  # a machine's or an account's name, as a folder
PULL = re.compile(r"(?:https://huggingface\.co/datasets/)?([\w.-]+/[\w.-]+)(?:/discussions/|#)(\d+)")
#: How many of a file's cases a maintainer runs again before accepting it, and how far a value run again may be from the
#: submitted one: RELATIVE of the larger, or ABSOLUTE in the metric's unit (a GPU's runs differ by a few voxels)
SPOT, RELATIVE, ABSOLUTE = 3, 0.02, {"tre": 0.5, "hd95": 1.0, "seg_hd95": 1.0}
SCORED = [k for k in NUMBERS if k not in ("seconds", "ram_mb", "vram_mb")]  # time and memory are the machine's


def _propose(repository: str, folder: Path, message: str) -> str:
    """Open a pull request on ``repository`` that adds ``folder`` under submissions/, and return its address."""
    from huggingface_hub import HfApi
    return HfApi().upload_folder(repo_id=repository, repo_type="dataset", folder_path=folder, path_in_repo=SUBMISSIONS,
                                 commit_message=message, create_pr=True).pr_url


def propose(folder: Path | None = None) -> dict[str, str]:
    """Open, on the scores repository of each dataset, a pull request with this machine's rows of methods that are
    published (their pull request on the apps repository merged), as results/ holds them; the maintainers run a few
    cases again before they accept it (``accept``). Returns the address of each pull request."""
    if refused := [k for k in ("FIDOPT_RESULTS", "FIDOPT_APPS") if k in os.environ]:
        raise SystemExit(f"{' and '.join(refused)} set: these rows are not of a published method's app, run as the benchmark runs it")
    folder = folder or results()
    found, records, files = _local(folder)
    found = {key: row for key, row in found.items() if key[0] != "none"}  # the zero field is the maintainers'
    if not found:
        raise SystemExit(f"no rows to propose under {folder}")
    _refuse_unpublished(found)
    _refuse_stale(found)
    opened = {}
    for repository in sorted({repo(key[2]) for key in found}):
        theirs = [p for p in files if p.parent.parent.name != "none"
                  and repo(p.name.removesuffix(".evaluation.yml").removesuffix(".json")) == repository]
        with tempfile.TemporaryDirectory() as scratch:
            for path in theirs:
                (Path(scratch) / path.relative_to(folder)).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(path, Path(scratch) / path.relative_to(folder))
            methods = sorted({unslug(p.parent.name) for p in theirs})
            opened[repository] = _propose(repository, Path(scratch), f"Rows of {', '.join(methods)}")
    return opened


def _pull(repository: str, number: int) -> tuple[str, dict[str, Path]]:
    """An open pull request's author and the files it holds under submissions/, at the one commit its branch points at."""
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    details = api.get_discussion_details(repository, number, repo_type="dataset")
    if not details.is_pull_request or details.status != "open":
        raise SystemExit(f"{repository}#{number} is not an open pull request")
    at = api.list_repo_commits(repository, revision=f"refs/pr/{number}", repo_type="dataset")[0].commit_id
    paths = [p for p in api.list_repo_files(repository, revision=at, repo_type="dataset") if p.startswith(f"{SUBMISSIONS}/")]
    return details.author, {p: Path(hf_hub_download(repository, p, repo_type="dataset", revision=at)) for p in paths}


def _close(repository: str, number: int, text: str) -> None:
    from huggingface_hub import HfApi
    HfApi().change_discussion_status(repository, number, "closed", comment=text, repo_type="dataset")


def _agrees(submitted: dict, again: dict) -> bool:
    """Whether a row run again gives the submitted one: both failed, or every score within the tolerance above."""
    if ("error" in submitted) != ("error" in again):
        return False
    for k in SCORED:
        a, b = submitted.get(k), again.get(k)
        a, b = (x if isinstance(x, (int, float)) and not math.isnan(x) else None for x in (a, b))
        if (a is None) != (b is None) or a is not None and not (a == b or math.isfinite(a) and math.isfinite(b) and
                                                                abs(a - b) <= max(RELATIVE * max(abs(a), abs(b)), ABSOLUTE.get(k, 0.01))):
            return False
    return True


def accept(pull: str, gpu: str, timeout: float, count: int = SPOT) -> dict[str, str]:
    """Read a contributor's pull request of rows (``propose``), run ``count`` of each file's cases again on this
    machine, drawn at random, and when every one gives its row, publish the rows as the line of ``<author>:<machine>``
    and close the pull request with what was run. A pull request is its author's data: every file is checked before
    it is used, and none of it runs. Returns the revision of the scores published."""
    import random

    from . import prompted
    from .corpus import datasets
    from .run import described, method_info, run, undeclared
    if refused := [k for k in ("FIDOPT_APPS",) if k in os.environ]:
        raise SystemExit(f"{' and '.join(refused)} set: the cases would run again through this machine's method, not the published one")
    if not (found := PULL.fullmatch(pull.strip())):
        raise SystemExit(f"{pull}: not a pull request on Hugging Face (https://huggingface.co/datasets/<repo>/discussions/<n>)")
    repository, number = found[1], int(found[2])
    if repository not in REPOS.values():
        raise SystemExit(f"{repository} is not a scores repository: {', '.join(REPOS.values())}")
    author, held = _pull(repository, number)
    if not NAME.fullmatch(author or ""):
        raise SystemExit(f"{repository}#{number}: its author's name cannot name a line")
    with tempfile.TemporaryDirectory() as scratch:
        mine, spot = Path(scratch) / "rows", Path(scratch) / "again"
        sample = {}
        for path, local in sorted(held.items()):
            parts = path.split("/")[1:]
            if len(parts) != 3 or not NAME.fullmatch(parts[0]) or parts[0] == "none":
                raise SystemExit(f"{path}: not {SUBMISSIONS}/<machine>/<method>/<dataset>.json")
            machine, method, name = parts[0], unslug(parts[1]), parts[2]
            dataset, protocol = board(name.removesuffix(".evaluation.yml").removesuffix(".json"))
            if dataset not in datasets() or repo(dataset) != repository or not described(method) or undeclared(method) \
                    or protocol not in (prompted.protocols(method) or [None]):
                raise SystemExit(f"{path}: not a published method on a dataset of {repository}")
            target = mine / f"{author}:{machine}" / parts[1] / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if name.endswith(".evaluation.yml"):
                shutil.copy(local, target)
                continue
            rows = json.loads(local.read_text())
            cases = descriptor(dataset)["cases"]
            version = method_info(method).get("version")
            if not isinstance(rows, list) or any(not isinstance(r, dict) or r.get("case") not in cases or r.get("version") != version
                                                 for r in rows) or len({r["case"] for r in rows}) != len(rows):
                raise SystemExit(f"{path}: one row a test case of the dataset, at the method's version of now ({version}), expected")
            target.write_text(json.dumps(rows))
            # drawn where nobody can foresee it, so that no case can count on not being run again; the comment names them
            draw = random.SystemRandom().sample(sorted(r["case"] for r in rows), min(count, len(rows)))
            sample[path] = (method, dataset, protocol, {r["case"]: r for r in rows}, draw)
        if not sample:
            raise SystemExit(f"{repository}#{number} holds no rows under {SUBMISSIONS}/")
        before = os.environ.get("FIDOPT_RESULTS")
        os.environ["FIDOPT_RESULTS"] = str(spot)  # the cases run again are kept apart, never published
        try:
            differ = []
            for method, dataset, protocol, rows, draw in sample.values():
                again = {r["case"]: r for r in json.loads(run(method, dataset, draw, gpu, "spot", timeout, again=True,
                                                              protocol=protocol).read_text())}
                differ += [f"{method} {dataset} {case}" for case in draw if not _agrees(rows[case], again.get(case, {"error": "no row"}))]
        finally:
            os.environ.pop("FIDOPT_RESULTS") if before is None else os.environ.update(FIDOPT_RESULTS=before)
        if differ:
            raise SystemExit(f"run again, {len(differ)} cases do not give their row, {differ[0]} the first: nothing published")
        sent, lines = publish(mine), sorted(p.name for p in mine.iterdir())
    ran = "; ".join(f"{m} on {d}{f' ({p})' if p else ''}: {', '.join(draw)}" for m, d, p, _, draw in sample.values())
    _close(repository, number, f"Run again on a maintainer's machine, each case giving its row ({ran}). "
                               f"Published in {sent[repository]}, as the lines of {', '.join(lines)}.")
    return sent
