"""The scores' one copy: the tables give back the rows as written, a machine's rows read over them, each dataset's in the
repository of its license, and a commit that does not hold what was sent removes nothing."""
import json
import os
import shutil
import types
from pathlib import Path

import pytest

from fidopt import cli
from fidopt.boards import published, tables

ROWS = {("m", "ants", "x", "a"): {"case": "a", "tre": 2.0, "per_label": {"1": [0.5, None]}, "date": "2026-10-30"},
        ("m", "ants", "x", "b"): {"case": "b", "hd95": float("nan"), "tre": 4.0},
        ("m", "demons", "x", "a"): {"case": "a", "tre": 3}, ("m", "demons", "x", "b"): {"case": "b", "tre": 3}}
R = {("m", "ants", "r", case): {"case": case, "tre": 4.0} for case in "ab"}


@pytest.fixture
def hub(monkeypatch, tmp_path):
    """A hub of folders, one a revision of a repository; the dataset "r" is for non-commercial research only."""
    root = tmp_path / "hub"
    root.mkdir()
    commits: dict[str, list[Path]] = {}

    def download(repository, path, at=None):
        mine = commits.get(repository, [])
        if not mine:
            return None
        found = (root / at if at else mine[-1]) / Path(path).name
        return found if found.exists() else None

    def head(repository):
        return commits[repository][-1].name if commits.get(repository) else ""

    def upload(repository, folder, message, parent):
        assert parent == head(repository), "the repository moved since"
        mine = commits.setdefault(repository, [])
        mine.append(root / f"{repository.replace('/', '_')}{len(mine)}")
        shutil.copytree(folder, mine[-1])
        return mine[-1].name

    import fidopt.run
    monkeypatch.setattr(published, "_download", download)
    monkeypatch.setattr(published, "_head", head)
    monkeypatch.setattr(published, "_upload", upload)
    monkeypatch.setattr(fidopt.run, "described", lambda method: method != "unpublished")  # every other method published
    monkeypatch.setattr(fidopt.run, "undeclared", lambda method: False)
    monkeypatch.setattr(published, "task", lambda info: "registration")
    monkeypatch.setattr(published, "descriptor", lambda name: {"cases": ["a", "b"], "license": "CC-BY-NC-4.0" if name == "r" else "CC-BY-4.0"})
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


def test_results_computed_elsewhere_are_never_published(hub):
    """fidopt score's rows (submitted/) stay on the machine: an official line is a run of the method's app."""
    local = tree(hub / "local", {**ROWS, ("submitted", "mine", "x", "a"): {"case": "a", "tre": 0.1}})
    published.publish(local, drop=True)
    assert not any(method == "mine" for method, _ in published.rows("x"))
    assert (local / "submitted" / "mine" / "x.json").exists()


@pytest.mark.parametrize("limit", published.LIMITS)
def test_a_case_the_machine_could_not_hold_is_published_as_a_failure(hub, limit):
    """A limit of the method, which its line shows; any other failure stops the line (the refusals below)."""
    row = {"case": "a", "error": f"{limit}: it needs at least 40.1 GiB", "vram_mb": 31000}
    published.publish(tree(hub / "local", {("m", "ants", "x", "a"): row, ("m", "ants", "x", "b"): {"case": "b", "tre": 1.0}}))
    assert published.rows("x")[("ants", "m")]["a"]["error"] == row["error"]


def test_a_line_whose_cases_ran_two_versions_is_not_published(hub):
    """One case run again after the app or KonfAI changed: the line's mean would be neither version's."""
    line = lambda case, konfai: {("m", "ants", "x", case): {"case": case, "tre": 1.0, "konfai": konfai}}
    published.publish(tree(hub / "former", {**line("a", "1.9.1"), **line("b", "1.9.1")}))
    with pytest.raises(SystemExit, match="different versions"):
        published.publish(tree(hub / "one", line("a", "1.9.2")))
    published.publish(tree(hub / "both", {**line("a", "1.9.2"), **line("b", "1.9.2")}))
    assert {row["konfai"] for row in published.rows("x")[("ants", "m")].values()} == {"1.9.2"}


def test_the_tables_give_back_the_rows_as_written_and_a_machines_rows_read_over_them(hub, monkeypatch):
    local = tree(hub / "local", ROWS)
    sent = published.publish(local, drop=True)
    assert list(sent) == [published.REPOS["open"]]
    assert not list(local.glob("*/*/*"))  # the hub holds them: no second copy stays here
    assert published.scored() == {"x"}
    read = published.rows("x")
    assert read[("demons", "m")]["a"] == ROWS[("m", "demons", "x", "a")] and read[("ants", "m")]["a"]["per_label"] == {"1": [0.5, None]}
    assert read[("ants", "m")]["b"]["tre"] == 4.0 and read[("ants", "m")]["b"]["hd95"] != read[("ants", "m")]["b"]["hd95"]
    # an agent's own run, unpublished, beside the baselines; its case replaces the published one
    mine = hub / "mine"
    tree(mine, {("m", "new", "x", "a"): {"case": "a", "tre": 1.0}, ("m", "ants", "x", "a"): {"case": "a", "tre": 9.0}})
    monkeypatch.setattr(tables, "results", lambda: mine)
    board = tables.load("x")
    assert list(board) == [("ants", "m"), ("demons", "m"), ("new", "m")]
    assert board[("ants", "m")]["a"]["tre"] == 9.0 and board[("ants", "m")]["b"]["tre"] == 4.0
    assert tables.scored("x") and not tables.scored("y")


def test_a_new_row_replaces_its_case_and_keeps_the_others(hub):
    published.publish(tree(hub / "first", ROWS))
    sent = published.publish(tree(hub / "second", {("m", "ants", "x", "a"): {"case": "a", "tre": 7.0}}))
    held, _ = published._hub(published.REPOS["open"], sent[published.REPOS["open"]])
    assert held[("m", "ants", "x", "a")]["tre"] == 7.0 and held[("m", "demons", "x", "a")] == ROWS[("m", "demons", "x", "a")]
    assert len(held) == len(ROWS)


def test_a_commit_that_does_not_hold_the_rows_removes_nothing(hub, monkeypatch):
    local = tree(hub / "local", ROWS)
    monkeypatch.setattr(published, "_upload", lambda repository, folder, message, parent: "lost")
    with pytest.raises(SystemExit):
        published.publish(local, drop=True)
    assert list(local.glob("*/*/*.json"))


def test_rows_sent_from_two_machines_at_once_are_never_lost(hub, monkeypatch):
    """The tables are read, then sent whole: what another machine sent in between would go with them."""
    mine, other = tree(hub / "mine", ROWS), tree(hub / "other", {("n", "ants", "x", case): {"case": case, "tre": 9.0} for case in "ab"})
    write = published.write

    def meanwhile(*arguments):
        monkeypatch.setattr(published, "write", write)
        published.publish(other)
        write(*arguments)
    monkeypatch.setattr(published, "write", meanwhile)
    with pytest.raises(SystemExit):
        published.publish(mine, drop=True)
    assert list(mine.glob("*/*/*.json"))
    published.publish(mine)
    assert published._hub(published.REPOS["open"], None)[0].keys() == {*ROWS, ("n", "ants", "x", "a"), ("n", "ants", "x", "b")}


def test_a_datasets_rows_go_to_the_repository_of_its_license_and_are_read_from_there(hub):
    """Commercial and non-commercial data never share a repository: neither do their scores."""
    sent = published.publish(tree(hub / "local", {**ROWS, **R}))
    assert sorted(sent) == sorted(published.REPOS.values())
    assert {key[2] for key in published._hub(published.REPOS["restricted"], None)[0]} == {"r"}
    assert {key[2] for key in published._hub(published.REPOS["open"], None)[0]} == {"x"}
    assert published.rows("r")[("ants", "m")]["a"]["tre"] == 4.0 and published.scored() == {"x", "r"}


def test_nothing_is_sent_while_one_repository_cannot_be_read(hub, monkeypatch):
    """Every table is read before the first commit: no repository gets the rows while another's table is unknown."""
    read = published._hub
    def unreadable(repository, at):
        if repository == published.REPOS["restricted"]:
            raise OSError("no access")
        return read(repository, at)
    monkeypatch.setattr(published, "_hub", unreadable)
    with pytest.raises(SystemExit, match="nothing sent"):
        published.publish(tree(hub / "local", {**ROWS, **R}))
    assert read(published.REPOS["open"], None) == ({}, {})


def test_an_ask_datasets_rows_lie_with_the_non_commercial_ones(monkeypatch):
    """A dataset whose cases are not redistributed keeps its scores in the restrictive repository, never the open one."""
    monkeypatch.setattr(published, "descriptor", lambda name: {"license": "LicenseRef-no-redistribution"})
    assert published.repo("y") == published.REPOS["restricted"]


def test_a_folder_named_by_fidopt_results_stands_alone(hub, monkeypatch):
    published.publish(tree(hub / "local", ROWS))
    monkeypatch.setenv("FIDOPT_RESULTS", str(hub / "tuning"))
    assert published.rows("x") == {} and published.scored() == set()


def test_every_task_has_a_table_with_the_same_columns(hub):
    import pyarrow.parquet as parquet
    folder = hub / "tables"
    folder.mkdir()
    published.write(ROWS, {("m", "ants", "x"): "yml"}, folder)
    columns = {name: parquet.read_schema(folder / f"{name}.parquet").names for name in published.TASKS}
    assert columns["registration"] == columns["segmentation"] == columns["synthesis"] and "tre" in columns["synthesis"]
    assert os.path.exists(folder / "evaluations.parquet")


def test_a_table_that_cannot_be_read_is_said_so(hub, monkeypatch, capsys):
    """No token, no network: the boards hold this machine's rows alone, it is said, and fidopt table exits 1 so an agent
    knows."""
    def refused(repository, path, at=None):
        raise OSError("401 Unauthorized")
    monkeypatch.setattr(published, "_download", refused)
    monkeypatch.setattr(published, "UNREAD", set())
    assert published.rows("x") == {} and published.UNREAD == {"registration"}
    assert "could not be read" in capsys.readouterr().err


def test_rows_that_are_not_a_published_apps_run_on_the_test_cases_are_never_published(hub, monkeypatch):
    """A method not published, a development case, settings of one's own, an app from a folder, a row of another build,
    a line not whole, rows kept apart (FIDOPT_RESULTS) or sent beside a folder of apps: refused before anything is sent, nothing removed."""
    monkeypatch.setattr(published, "builds", lambda name, cases: {case: "new" for case in cases})
    for i, (rows, said) in enumerate((({**ROWS, ("m", "unpublished", "x", "a"): {"case": "a", "tre": 2.0}}, "unpublished: not a published method"),
                                      ({("m", "ants", "x", "dev1"): {"case": "dev1", "tre": 1.0}}, "not test cases"),
                                      ({("m", "ants", "x", "a"): {"case": "a", "tre": 1.0, "set": ["iterations=5"]}}, "settings of your own"),
                                      ({("m", "ants", "x", "a"): {"case": "a", "tre": 1.0, "apps": "local-1"}}, "from a folder"),
                                      ({("m", "ants", "x", "a"): {"case": "a", "tre": 1.0, "built": "old"}}, "another build"),
                                      ({("m", "ants", "x", "a"): {"case": "a", "tre": 1.0, "built": "new"}}, "1 of its 2 cases missing or failed, b"),
                                      ({("m", "ants", "x", "a"): {"case": "a", "error": "x", "built": "new"},
                                        ("m", "ants", "x", "b"): {"case": "b", "tre": 1.0, "built": "new"}}, "missing or failed, a"))):
        with pytest.raises(SystemExit, match=said):
            published.publish(local := tree(hub / str(i), rows), drop=True)
        assert list(local.glob("*/*/*.json"))  # nothing removed
    for variable, said in (("FIDOPT_RESULTS", "never published"), ("FIDOPT_APPS", "FIDOPT_APPS is set"), ("FIDOPT_DATASETS", "FIDOPT_DATASETS is set")):
        with monkeypatch.context() as patch:
            patch.setenv(variable, str(hub / "elsewhere"))
            with pytest.raises(SystemExit, match=said):
                published.publish(tree(hub / variable, ROWS))
    assert not published.scored()  # nothing reached the hub


def test_what_scout_found_is_read_once_it_stands_behind_it_and_has_a_place(hub, monkeypatch, capsys):
    """remarks: of each published report, what has a place and a confidence of a half at least, the gravest first; none
    beside rows kept apart."""
    seen = {"kind": "suspected_error", "defect": "missing", "severity": "minor", "confidence": 0.9, "description": "a part is missing", "id": "o001", "box_mm": {"min": [0, 0, 0], "max": [5, 5, 5]}}
    report = {"created_at": "2026-11-24T10:00:00", "observations": [
        seen, {**seen, "defect": "reference_error", "severity": "major", "confidence": 0.5, "description": "the reference is cut flat"},
        {**seen, "confidence": 0.4}, {**seen, "box_mm": None}, {**seen, "kind": "measured_property"}]}
    path = "scout/m/an__App/x.scout/a_1--liver/report.json"
    (hub / "report.json").write_text(json.dumps(report))
    first = next(iter(published.REPOS.values()))
    monkeypatch.setattr(published, "_download", lambda repository, path, at=None: hub / "report.json")
    monkeypatch.setattr(published, "_head", lambda repository: "sha")
    monkeypatch.setattr(published.huggingface_hub.HfApi, "list_repo_tree",
                        lambda self, repository, *a, **k: [types.SimpleNamespace(path=p) for p in (path, path + ".lock")] if repository == first else [])
    blamed, missed = published.remarks()
    assert (blamed["dataset"], blamed["case"], blamed["structure"], blamed["truth"], blamed["severity"], blamed["date"]) == ("x", "a_1", "liver", True, "major", "2026-11-24")
    assert (missed["truth"], missed["text"], missed["box"]) == (False, "a part is missing", [[0, 0, 0], [5, 5, 5]])
    assert (missed["report"], missed["id"], missed["defect"]) == (f"{first}/resolve/main/{path.removesuffix('/report.json')}", "o001", "missing")
    # a severity this version does not know comes last; a report cut short is left out alone, and said
    (hub / "report.json").write_text(json.dumps(report | {"observations": [{**seen, "severity": "odd"}, *report["observations"]]}))
    (hub / "cut.json").write_text('{"created_at"')
    cut = "scout/m/an__App/x.scout/cut/report.json"
    monkeypatch.setattr(published, "_download", lambda repository, path, at=None: hub / ("cut.json" if path == cut else "report.json"))
    monkeypatch.setattr(published.huggingface_hub.HfApi, "list_repo_tree",
                        lambda self, repository, *a, **k: [types.SimpleNamespace(path=p) for p in (cut, path)] if repository == first else [])
    assert [(r["case"], r["severity"]) for r in published.remarks()] == [("a_1", "major"), ("a_1", "minor"), ("a_1", "odd")]
    assert cut in capsys.readouterr().err
    monkeypatch.setenv("FIDOPT_RESULTS", str(hub))
    assert published.remarks() == []


def test_a_reader_s_last_answer_to_scout_is_the_one_counted(hub, monkeypatch, capsys):
    """answers, and the command that prints them: a reader who changed their mind counts once,
    signed in or known by their browser, two readers count twice."""
    said = lambda by, *answers, **more: {"by": by, **more, "answers": [{"report": "r", "id": i, "date": "2026-11-24", "defect": "leak", "severity": "minor", "confidence": 0.7, "said": s} for i, s in answers]}
    files = {"scout/answers/1-ana.json": said("ana", ("o001", "wrong"), ("o002", "right")), "scout/answers/2-ana.json": said("ana", ("o001", "right")),
             "scout/answers/3-bo.json": said("bo", ("o001", "other")),
             "scout/answers/4-reader.json": said("", ("o003", "wrong"), reader="n1"), "scout/answers/5-reader.json": said("", ("o003", "right"), reader="n1")}
    for path, sent in files.items():
        (hub / Path(path).name).write_text(json.dumps(sent))
    monkeypatch.setattr(published, "_download", lambda repository, path, at=None: hub / Path(path).name)
    monkeypatch.setattr(published, "_head", lambda repository: "sha")
    monkeypatch.setattr(published.huggingface_hub.HfApi, "list_repo_tree", lambda self, *a, **k: [types.SimpleNamespace(path=p) for p in files])
    assert sorted((a["id"], a["said"]) for a in published.answers()) == [("o001", "other"), ("o001", "right"), ("o002", "right"), ("o003", "right")]
    monkeypatch.setattr("sys.argv", ["fidopt", "scout"])
    cli.main()
    out = capsys.readouterr().out
    assert "every remark" in out and "75%" in out and "70% sure" in out and "other: leak" in out and "wrong: leak" not in out
