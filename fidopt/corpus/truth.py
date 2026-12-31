"""A dataset's truth and its versions (PROTOCOL.md, "The ground truth's versions").

A truth changes when the corpus accepts a correction, or when a dataset's annotations are audited: each published state of it is a version, named by a UUIDv7, unique and in the order it was
made. `dataset.json` lists them under `truth.versions`, oldest first; the last is the current one. A row records the
version it was scored against (`truth`); a row without one was scored against the first. A leaderboard ranks the rows
of one version: the newest that has rows.
"""

from __future__ import annotations

import datetime
import json
import os
import re
import time
import uuid

from . import writable


def uuid7() -> str:
    """A UUIDv7 (RFC 9562): 48 bits of Unix milliseconds, then random bits; Python's own where it has one (3.14)."""
    if hasattr(uuid, "uuid7"):
        return str(uuid.uuid7())
    value = (time.time_ns() // 1_000_000) << 80 | int.from_bytes(os.urandom(10)) & ((1 << 80) - 1)
    value = value & ~(0xF << 76) | 0x7 << 76  # the version
    value = value & ~(0x3 << 62) | 0x2 << 62  # the variant
    return str(uuid.UUID(int=value))


def versions(info: dict) -> list[dict]:
    """The versions of a descriptor's truth, oldest first: none for a truth never versioned."""
    return info.get("truth", {}).get("versions", [])


def current(info: dict) -> str | None:
    """The version a run scores against: the last one, None for a truth never versioned."""
    listed = versions(info)
    return listed[-1]["id"] if listed else None


def of(row: dict, info: dict) -> str | None:
    """The version a row was scored against: its own, else the first, None for a truth never versioned."""
    listed = versions(info)
    return row.get("truth") or (listed[0]["id"] if listed else None)


def ranked(info: dict, rows: list[dict]) -> str | None:
    """The version a leaderboard ranks: the newest some row was scored against, the current one before any."""
    scored = {of(row, info) for row in rows}
    return next((v["id"] for v in reversed(versions(info)) if v["id"] in scored), current(info))


def add(dataset: str, what: str, corrections: list[str] = ()) -> dict:
    """Add a version to the dataset's truth, as the corpus publishes a new state of it: a UUIDv7, the day, what changed
    and the correction pull requests it takes. The first version of a truth never versioned is its first state: the
    provider's release, or the seed the dataset was made from. Returns the version."""
    if odd := [c for c in corrections if not re.fullmatch(r"https://huggingface\.co/datasets/[\w.-]+/[\w.-]+/discussions/\d+", c)]:
        raise SystemExit(f"{odd[0]}: not a pull request of a corpus repository, as fidopt corrections lists them "
                         "(https://huggingface.co/datasets/<repository>/discussions/<n>)")
    if not what.strip():
        raise SystemExit("--what says what changed, in words: the dataset's page shows them")
    path = writable(dataset) / "dataset.json"
    info = json.loads(path.read_text())
    if corrections and not versions(info):  # else the rows scored before would pass for scored against the corrected one
        raise SystemExit(f"{dataset}'s truth has no version yet: add its state as released first (fidopt truth {dataset} --what ...), "
                         "then the corrections")
    if versions(info) and (versions(info)[-1]["what"], versions(info)[-1].get("corrections", [])) == (what, list(corrections)):
        raise SystemExit(f"{dataset}'s truth already ends with this version, {current(info)}")
    version = {"id": uuid7(), "date": datetime.date.today().isoformat(), "what": what,
               **({"corrections": list(corrections)} if corrections else {})}
    info.setdefault("truth", {}).setdefault("versions", []).append(version)
    path.write_text(json.dumps(info, indent=1, ensure_ascii=False) + "\n")  # as the corpus writes its descriptors
    return version
