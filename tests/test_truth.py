"""A dataset's truth versions (truth.py): their UUIDv7, the version a row was scored against, the one a leaderboard ranks."""

import json
import time
import uuid

import pytest

from fidopt.corpus import truth


@pytest.mark.parametrize("own", [True, False])
def test_a_version_is_a_uuid7_in_the_order_it_was_made(monkeypatch, own):
    if not own:  # Python before 3.14
        monkeypatch.delattr(uuid, "uuid7", raising=False)
    before = time.time_ns() // 1_000_000
    first = truth.uuid7()
    time.sleep(0.002)
    second = truth.uuid7()
    after = time.time_ns() // 1_000_000
    for made in (first, second):
        parsed = uuid.UUID(made)
        assert parsed.version == 7 and parsed.variant == uuid.RFC_4122
    assert first < second and before - 1 <= (uuid.UUID(second).int >> 80) <= after + 1  # its time, in milliseconds


INFO = {"truth": {"labels": {"1": "liver"}, "versions": [{"id": "A"}, {"id": "B"}, {"id": "C"}]}}


def test_a_row_is_scored_against_its_own_version_or_the_first():
    assert truth.current(INFO) == "C"
    assert truth.of({"truth": "B"}, INFO) == "B"
    assert truth.of({}, INFO) == "A"
    assert truth.current({"truth": {}}) is None and truth.of({}, {"truth": {}}) is None


def test_a_leaderboard_ranks_the_newest_version_scored():
    assert truth.ranked(INFO, [{}, {"truth": "B"}]) == "B"
    assert truth.ranked(INFO, [{}]) == "A"
    assert truth.ranked(INFO, []) == "C"  # nothing scored: the current one


def test_a_leaderboard_reads_the_rows_of_one_version(monkeypatch, tmp_path):
    from fidopt.boards import tables
    info = {"cases": ["a", "b"], "truth": {"versions": [{"id": "A"}, {"id": "B"}]}}
    monkeypatch.setattr(tables, "descriptor", lambda dataset: info)
    monkeypatch.setattr(tables, "builds", lambda dataset, names: dict.fromkeys(names))
    monkeypatch.setattr(tables.published, "rows", lambda dataset, protocol=None: {} if protocol else {("m", "x"): {"a": {"case": "a"}, "b": {"case": "b", "truth": "B"}},
                                                                    ("n", "x"): {"a": {"case": "a"}}})
    monkeypatch.setattr(tables, "results", lambda: tmp_path)
    assert tables.load("D") == {("m", "x"): {"b": {"case": "b", "truth": "B"}}}  # B, the newest scored; n has no row of it


def test_a_correction_waits_for_the_truth_as_released(monkeypatch, tmp_path):
    """Its first version is the truth as released: a correction before it would pass the rows scored on the released
    truth for rows scored on the corrected one."""
    from conftest import hub
    hub(monkeypatch, tmp_path, {"Set": {"truth": {}}})
    with pytest.raises(SystemExit, match="no version yet"):
        truth.add("Set", "a reader's retouch", ["https://huggingface.co/datasets/fideus-labs/fidopt/discussions/1"])
    first, second = truth.add("Set", "as released"), truth.add("Set", "a reader's retouch", ["https://huggingface.co/datasets/fideus-labs/fidopt/discussions/1"])
    held = json.loads((tmp_path / "datasets" / "Set" / "dataset.json").read_text())["truth"]["versions"]
    assert [v["id"] for v in held] == [first["id"], second["id"]] and held[1]["corrections"] == ["https://huggingface.co/datasets/fideus-labs/fidopt/discussions/1"]


def test_a_correction_is_a_corpus_pull_request():
    with pytest.raises(SystemExit, match="not a pull request"):
        truth.add("Set", "a reader's retouch", ["https://example.org/1"])
