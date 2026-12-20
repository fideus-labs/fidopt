"""The scores' one copy: the tables give back the rows as written, a machine's rows read over them, each dataset's in the
repository of its licence, and a commit that does not hold what was sent removes nothing."""
import json
import os
import shutil
import tempfile
from pathlib import Path

import pytest

from fidopt import published, tables

ROWS = {("m", "ants", "x", "a"): {"case": "a", "tre": 2.0, "per_label": {"1": [0.5, None]}, "date": "2026-10-30"},
        ("m", "ants", "x", "b"): {"case": "b", "error": "failed", "tre": float("nan")},
        ("m", "demons", "x", "a"): {"case": "a", "tre": 3}}


@pytest.fixture
def hub(monkeypatch):
    """A hub of folders, one a revision of a repository; the dataset "r" is for non-commercial research only."""
    root = Path(tempfile.mkdtemp())
    commits: dict[str, list[Path]] = {}

    def download(repository, path, at=None):
        mine = commits.get(repository, [])
        if not mine:
            return None
        found = (root / at if at else mine[-1]) / Path(path).name
        return found if found.exists() else None

    def upload(repository, folder, message, where="scores", replaced=None):
        if where != "scores":  # KonfAI Scout's reports, beside the tables: a case's folder is replaced whole
            for case in replaced or []:
                shutil.rmtree(root / where / case.removesuffix("/**"), ignore_errors=True)
            return shutil.copytree(folder, root / where, dirs_exist_ok=True).name
        mine = commits.setdefault(repository, [])
        mine.append(root / f"{repository.replace('/', '_')}{len(mine)}")
        shutil.copytree(folder, mine[-1])
        return mine[-1].name

    import fidopt.run
    monkeypatch.setattr(published, "_download", download)
    monkeypatch.setattr(published, "_upload", upload)
    monkeypatch.setattr(fidopt.run, "described", lambda method: method != "unpublished")  # every other method published
    monkeypatch.setattr(fidopt.run, "undeclared", lambda method: False)
    monkeypatch.setattr(published, "task", lambda info: "registration")
    monkeypatch.setattr(published, "descriptor", lambda name: {"cases": ["a", "b"], "use": "non-commercial" if name == "r" else "open"})
    monkeypatch.setattr(tables, "descriptor", lambda name: {"cases": ["a", "b"]})
    monkeypatch.setattr(tables, "builds", lambda name, cases: dict.fromkeys(cases))  # no build recorded
    monkeypatch.setattr(published, "builds", lambda name, cases: dict.fromkeys(cases))
    monkeypatch.delenv("FIDOPT_RESULTS", raising=False)
    yield root


def tree(root: Path, rows: dict) -> Path:
    for (machine, method, dataset, case), row in rows.items():
        path = root / machine / method / f"{dataset}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps([*(json.loads(path.read_text()) if path.exists() else []), row]))
        path.with_name(f"{dataset}.evaluation.yml").write_text(f"{method}\n")
    return root


def test_rows_of_a_method_not_published_are_refused_before_anything_is_sent(hub):
    with pytest.raises(SystemExit, match="unpublished: not a published method"):
        published.publish(tree(hub / "local", {**ROWS, ("m", "unpublished", "x", "a"): {"case": "a", "tre": 2.0}}))
    assert not published.scored()  # nothing reached the hub


def test_results_computed_elsewhere_are_never_published(hub):
    """fidopt score's rows (submitted/) stay on the machine: an official line is a run of the method's app."""
    local = tree(hub / "local", {**ROWS, ("submitted", "mine", "x", "a"): {"case": "a", "tre": 0.1}})
    published.publish(local, drop=True)
    assert not any(method == "mine" for method, _ in published.rows("x"))
    assert (local / "submitted" / "mine" / "x.json").exists()


def test_the_tables_give_back_the_rows_as_written_and_a_machines_rows_read_over_them(hub, monkeypatch):
    local = tree(hub / "local", ROWS)
    sent = published.publish(local, drop=True)
    assert list(sent) == [published.REPOS["open"]]
    assert not list(local.glob("*/*/*"))  # the hub holds them: no second copy stays here
    assert published.scored() == {"x"}
    read = published.rows("x")
    assert read[("demons", "m")]["a"] == ROWS[("m", "demons", "x", "a")] and read[("ants", "m")]["a"]["per_label"] == {"1": [0.5, None]}
    assert read[("ants", "m")]["b"]["error"] == "failed" and read[("ants", "m")]["b"]["tre"] != read[("ants", "m")]["b"]["tre"]
    # an agent's own run, unpublished, beside the baselines; its case replaces the published one
    mine = hub / "mine"
    tree(mine, {("m", "new", "x", "a"): {"case": "a", "tre": 1.0}, ("m", "ants", "x", "a"): {"case": "a", "tre": 9.0}})
    monkeypatch.setattr(tables, "results", lambda: mine)
    board = tables.load("x")
    assert list(board) == [("ants", "m"), ("demons", "m"), ("new", "m")]
    assert board[("ants", "m")]["a"]["tre"] == 9.0 and board[("ants", "m")]["b"]["error"] == "failed"
    assert tables.scored("x") and not tables.scored("y")


def test_a_new_row_replaces_its_case_and_keeps_the_others(hub):
    published.publish(tree(hub / "first", ROWS))
    sent = published.publish(tree(hub / "second", {("m", "ants", "x", "a"): {"case": "a", "tre": 7.0}}))
    held, _ = published._hub(published.REPOS["open"], sent[published.REPOS["open"]])
    assert held[("m", "ants", "x", "a")]["tre"] == 7.0 and held[("m", "demons", "x", "a")] == ROWS[("m", "demons", "x", "a")]
    assert len(held) == len(ROWS)


def test_a_commit_that_does_not_hold_the_rows_removes_nothing(hub, monkeypatch):
    local = tree(hub / "local", ROWS)
    monkeypatch.setattr(published, "_upload", lambda repository, folder, message: "lost")
    with pytest.raises(SystemExit):
        published.publish(local, drop=True)
    assert list(local.glob("*/*/*.json"))


def test_a_datasets_rows_go_to_the_repository_of_its_licence_and_are_read_from_there(hub):
    """Commercial and non-commercial data never share a repository: neither do their scores."""
    sent = published.publish(tree(hub / "local", {**ROWS, ("m", "ants", "r", "a"): {"case": "a", "tre": 4.0}}))
    assert sorted(sent) == sorted(published.REPOS.values())
    assert {key[2] for key in published._hub(published.REPOS["non-commercial"], None)[0]} == {"r"}
    assert {key[2] for key in published._hub(published.REPOS["open"], None)[0]} == {"x"}
    assert published.rows("r")[("ants", "m")]["a"]["tre"] == 4.0 and published.scored() == {"x", "r"}


def test_an_ask_datasets_rows_lie_with_the_non_commercial_ones(monkeypatch):
    """A dataset whose cases are not redistributed keeps its scores in the restrictive repository, never the open one."""
    monkeypatch.setattr(published, "descriptor", lambda name: {"use": "ask"})
    assert published.repo("y") == published.REPOS["non-commercial"]


def test_a_folder_named_by_fidopt_results_stands_alone(hub, monkeypatch):
    published.publish(tree(hub / "local", ROWS))
    monkeypatch.setenv("FIDOPT_RESULTS", str(hub / "tuning"))
    assert published.rows("x") == {} and published.scored() == set()


def test_rows_kept_apart_are_never_published(hub, monkeypatch):
    monkeypatch.setenv("FIDOPT_RESULTS", str(hub / "tuning"))
    with pytest.raises(SystemExit, match="never published"):
        published.publish(tree(hub / "local", ROWS))


def test_scores_that_cannot_be_read_are_said_not_to_be_read(hub, monkeypatch, capsys):
    def refused(repository, path, at=None):
        raise OSError("401")

    monkeypatch.setattr(published, "_download", refused)
    assert published.rows("x") == {}
    assert "could not be read" in capsys.readouterr().err


def test_every_task_has_a_table_with_the_same_columns(hub):
    import pyarrow.parquet as parquet
    folder = hub / "tables"
    folder.mkdir()
    published.write(ROWS, {("m", "ants", "x"): "yml"}, folder)
    columns = {name: parquet.read_schema(folder / f"{name}.parquet").names for name in published.TASKS}
    assert columns["registration"] == columns["segmentation"] == columns["synthesis"] and "tre" in columns["synthesis"]
    assert os.path.exists(folder / "evaluations.parquet")


def test_a_row_of_another_build_is_not_published(hub, monkeypatch):
    local = tree(hub / "local", {("m", "ants", "x", "a"): {"case": "a", "tre": 1.0, "built": "old"}})
    monkeypatch.setattr(published, "builds", lambda name, cases: {case: "new" for case in cases})
    with pytest.raises(SystemExit, match="another build"):
        published.publish(local)
    assert list(local.glob("*/*/*.json"))  # nothing removed


def test_a_table_that_cannot_be_read_is_said_so(hub, monkeypatch):
    """No token, no network: the boards hold this machine's rows alone, and fidopt table exits 1 so an agent knows."""
    def refused(repository, path, at=None):
        raise OSError("401 Unauthorized")
    monkeypatch.setattr(published, "_download", refused)
    monkeypatch.setattr(published, "UNREAD", set())
    assert published.rows("x") == {} and published.UNREAD == {"registration"}


def test_scouts_reports_are_published_with_the_rows_and_name_no_path_of_this_machine(hub):
    local = tree(hub / "local", ROWS)
    case = local / "m" / "ants" / "x.scout" / "a"
    (case / "evidence").mkdir(parents=True)
    (case / "evidence" / "v1.png").write_bytes(b"png")
    held = str(hub / "corpus" / "x" / "a" / "image.nii.gz")
    (case / "report.json").write_text(json.dumps({"case": {"inputs": {"image": {"path": held}}}, "transcript_path": None,
                                                  "tool_calls": [{"read": held}],
                                                  "measurements": [{"request": {"dataset": str(Path.home() / "work" / "m001")}}]}))
    published.publish(local, drop=True)
    sent = hub / "scout" / "m" / "ants" / "x.scout" / "a"
    assert (sent / "evidence" / "v1.png").read_bytes() == b"png" and str(hub) not in (sent / "report.json").read_text()
    assert json.loads((sent / "report.json").read_text())["case"]["inputs"]["image"]["path"] == "image.nii.gz"
    assert str(Path.home()) not in (sent / "report.json").read_text()
    assert not list(local.glob("*/*/*"))  # the hub holds the reports too
    again = tree(hub / "again", {("m", "ants", "x", "a"): ROWS[("m", "ants", "x", "a")]})
    (again / "m" / "ants" / "x.scout" / "a").mkdir(parents=True)
    (again / "m" / "ants" / "x.scout" / "a" / "report.json").write_text(json.dumps({"case": {"inputs": {}}, "again": True}))
    published.publish(again)
    assert not (sent / "evidence").exists() and json.loads((sent / "report.json").read_text())["again"]  # the new report, whole


@pytest.fixture
def published_method(monkeypatch):
    """Every method published, at version 1, saying what its weights saw; every dataset known."""
    import fidopt.corpus
    import fidopt.run
    monkeypatch.setattr(fidopt.run, "described", lambda method: method != "unpublished")
    monkeypatch.setattr(fidopt.run, "undeclared", lambda method: False)
    monkeypatch.setattr(fidopt.run, "method_info", lambda method: {"version": "1"})
    monkeypatch.setattr(fidopt.corpus, "datasets", lambda: ["x", "r"])
    monkeypatch.delenv("FIDOPT_APPS", raising=False)


def test_a_contributor_proposes_rows_in_one_pull_request_a_repository_never_the_zero_field(hub, published_method, monkeypatch):
    proposed = {}
    monkeypatch.setattr(published, "_propose", lambda repository, folder, message: proposed.setdefault(
        repository, sorted(str(p.relative_to(folder)) for p in folder.rglob("*.json"))) and f"{repository}/pr")
    local = tree(hub / "local", {("laptop", "ants", "x", "a"): {"case": "a", "tre": 2.0},
                                 ("laptop", "ants", "r", "a"): {"case": "a", "tre": 2.0},
                                 ("none", "identity", "x", "a"): {"case": "a", "tre": 9.0}})
    assert published.propose(local) == {r: f"{r}/pr" for r in published.REPOS.values()}
    assert proposed == {published.REPOS["open"]: ["laptop/ants/x.json"], published.REPOS["non-commercial"]: ["laptop/ants/r.json"]}
    with pytest.raises(SystemExit, match="unpublished"):
        published.propose(tree(hub / "other", {("laptop", "unpublished", "x", "a"): {"case": "a", "tre": 2.0}}))


def accepting(hub, monkeypatch, tre_again: float) -> list[str]:
    """A pull request of mike's, two rows of ants on x from his laptop; the cases run again give ``tre_again``."""
    import fidopt.run
    sent = tree(hub / "pull", {("laptop", "ants", "x", c): {"case": c, "tre": 2.0, "version": "1"} for c in ("a", "b")})
    files = {f"submissions/{p.relative_to(sent)}": p for p in sent.rglob("*") if p.is_file()}
    monkeypatch.setattr(published, "_pull", lambda repository, number: ("mike", files))
    closed = []
    monkeypatch.setattr(published, "_close", lambda repository, number, text: closed.append(text))

    def again(method, dataset, cases, gpu, machine, timeout, again=False, protocol=None):
        path = published.results() / machine / method / f"{dataset}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps([{"case": c, "tre": tre_again} for c in cases]))
        return path
    monkeypatch.setattr(fidopt.run, "run", again)
    published.accept("https://huggingface.co/datasets/fideus-labs/fidopt-results/discussions/7", "cpu", 60, count=1)
    return closed


def test_a_maintainer_runs_a_case_again_then_publishes_the_rows_as_the_contributors_line(hub, published_method, monkeypatch):
    closed = accepting(hub, monkeypatch, 2.01)
    assert set(published.rows("x")[("ants", "mike:laptop")]) == {"a", "b"}
    assert "FIDOPT_RESULTS" not in os.environ and "mike:laptop" in closed[0]


def test_rows_a_case_run_again_does_not_give_are_not_published(hub, published_method, monkeypatch):
    with pytest.raises(SystemExit, match="nothing published"):
        accepting(hub, monkeypatch, 3.0)
    assert not published.rows("x") and "FIDOPT_RESULTS" not in os.environ


def test_a_score_run_again_agrees_within_a_gpus_spread_and_an_infinite_one_only_with_itself():
    assert published._agrees({"tre": 2.0}, {"tre": 2.3}) and not published._agrees({"tre": 2.0}, {"tre": 2.6})
    assert published._agrees({"dice": float("inf")}, {"dice": float("inf")})
    assert not published._agrees({"tre": float("inf")}, {"tre": 2.0}) and not published._agrees({"error": "x"}, {"tre": 2.0})
