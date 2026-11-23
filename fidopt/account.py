"""An account on fidopt.io, for the command line: who uses the benchmark, counted only for those who ask.

    fidopt login KEY     keep the key of your account (fidopt.io shows it once you are signed in there)
    fidopt logout        forget it

With a key kept, each ``fidopt run``, ``score``, ``tune`` and ``submit`` tells fidopt.io that it ran: the command, the
dataset and the number of cases named, under your account. Nothing else leaves: no method, no path, no result.
Without a key nothing is sent at all. The users' board on fidopt.io counts these calls (web/worker.mjs).
"""
import json
import os
import urllib.request
from pathlib import Path

from .site import SITE

KEY = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "fidopt" / "key"
COUNTED = ("run", "score", "tune", "submit")


def login(key: str) -> Path:
    KEY.parent.mkdir(parents=True, exist_ok=True)
    KEY.write_text(key.strip() + "\n")
    KEY.chmod(0o600)
    return KEY


def logout() -> None:
    KEY.unlink(missing_ok=True)


def used(command: str, dataset: str | None, cases: int | None) -> None:
    """Tell fidopt.io of one use, when a key is kept. Never in a run's way: three seconds at most, and a failure is silent."""
    if command not in COUNTED or not KEY.exists():
        return
    request = urllib.request.Request(f"{SITE}api/use", method="POST", data=json.dumps({"command": command, "dataset": dataset or "", "cases": cases}).encode(),
                                     headers={"Authorization": f"Bearer {KEY.read_text().strip()}", "Content-Type": "application/json"})
    try:
        urllib.request.urlopen(request, timeout=3).close()
    except OSError:
        pass
