"""Settings compared on development pairs, the pairs a dataset sets aside for tuning and never tests on.

    fidopt build NAME --from FOLDER --dev           the dataset's development pairs, into $FIDOPT_DEV
    fidopt tune METHOD --family NAME --try LABEL=SETTINGS ...

A family (datasets/families.json) names datasets. Each setting reaches the method as FIDOPT_SETTINGS: an app takes
it as NAME=VALUE pairs separated by spaces, each given to konfai-apps as --set after the method.json's own, and an
adapter that takes settings says how it reads them; its rows go to $FIDOPT_DEV/results/<label>/, never among the
benchmark's. The settings are then ranked as a leaderboard ranks methods: on each dataset by their mean rank over the
measures, then by the mean of those ranks over the family's datasets.
"""
import json
import os
from pathlib import Path

import numpy as np

from . import tables
from .corpus import REPOSITORY, descriptor


def development() -> Path:
    if "FIDOPT_DEV" not in os.environ:
        raise SystemExit("FIDOPT_DEV is not set: the folder that holds the development pairs, one folder per dataset.")
    return Path(os.environ["FIDOPT_DEV"])


def family(name: str) -> list[str]:
    families = json.loads((REPOSITORY / "datasets" / "families.json").read_text())
    if name not in families or name.startswith("_"):
        raise SystemExit(f"no family {name}: {', '.join(k for k in families if not k.startswith('_'))}")
    return families[name]


def board(dataset: str, method: str, labels: list[str]) -> dict[str, dict]:
    """{label: line} on the dataset's development pairs, each ranked against the others (no registration is the
    reference, as on a leaderboard)."""
    pairs = descriptor(dataset)["development"]
    loaded = tables.load(dataset, pairs)
    lines = {(label, "dev"): tables.line(dataset, label, loaded[(tried, label)], pairs)
             for (tried, label) in loaded if tried == method and label in labels}
    return {key[0]: line for key, line in tables.ranked(lines, descriptor(dataset).get("unranked", ()))}


def tune(method: str, name: str, tries: dict[str, str], gpu: str, timeout: float, scout: dict | None = None) -> dict:
    from .run import run  # the scorer's heavy imports, only when something runs
    os.environ["FIDOPT_DATA"] = str(development())
    os.environ["FIDOPT_RESULTS"] = str(development() / "results")
    datasets = family(name)
    for dataset in datasets:
        pairs = descriptor(dataset)["development"]
        run("identity", dataset, pairs, "cpu", "none", timeout)
        for label, settings in tries.items():
            os.environ["FIDOPT_SETTINGS"] = settings
            run(method, dataset, pairs, gpu, label, timeout, scout=scout)
    boards = {d: board(d, method, list(tries)) for d in datasets}
    ranks = {label: [boards[d][label].get("rank") for d in datasets] for label in tries}
    order = sorted(tries, key=lambda label: np.mean([r if r is not None else np.inf for r in ranks[label]]))
    summary = {"method": method, "family": name, "settings": tries, "order": order,
               "boards": {d: {label: {k: v for k, v in line.items() if k != "notes"} for label, line in b.items()} for d, b in boards.items()}}
    out = development() / "results" / f"tune_{name}_{method}.json"
    out.write_text(json.dumps(summary, indent=1) + "\n")
    show(summary)
    return summary


def show(summary: dict) -> None:
    datasets = list(summary["boards"])
    keys = {d: next((k for k in ("dice", "tre", "hd95") if k not in descriptor(d).get("unranked", [])
                     and any(k in line for line in summary["boards"][d].values())), "dice") for d in datasets}
    print(f"\n{summary['method']} on the {summary['family']} development pairs" + "".join(f" | {d} ({keys[d]})" for d in datasets))
    for label in summary["order"]:
        cells = [summary["boards"][d].get(label, {}) for d in datasets]
        ranks = [c.get("rank") for c in cells]
        mean = np.mean(ranks) if all(r is not None for r in ranks) else None
        print(f"{label:28s} {'' if mean is None else f'{mean:5.2f}':>6s}"
              + "".join(f" | {c.get(keys[d], float('nan')):8.3f} #{c.get('rank', float('nan')):<4.1f}" for c, d in zip(cells, datasets))
              + f"   {summary['settings'][label]}")
