"""Configurations compared on development pairs, the pairs a dataset sets aside for tuning and never tests on.

    fidopt build NAME --from FOLDER --dev [--count N]   the dataset's development pairs, into $FIDOPT_DEV
    fidopt build NAME --from FOLDER --train --avoid FILE   the cases a method may train on, into $FIDOPT_TRAIN
    fidopt tune TRIES.json --family NAME

TRIES.json maps a label to one configuration: {"label": {"method": "VBoussot/ImpactReg:Elastix#rigid", "set": ["NAME=VALUE"],
"apps": "folder of a fine-tuned app"}}, only "method" being required. A family (``family`` in a descriptor) names
datasets; a dataset with no development pair, and one a configuration does not apply to, are left out and listed under
"skipped". A configuration's rows go to $FIDOPT_DEV/results/<label>/, never among the benchmark's, and are run again when
its settings change. The configurations are then ranked as a leaderboard ranks methods: on each dataset by their mean rank
over the measures, then by the mean of those ranks over the family's datasets.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

from . import tables
from .corpus import datasets, descriptor, shared
from .corpus import development as drawn


def development() -> Path:
    if "FIDOPT_DEV" not in os.environ:
        raise SystemExit("FIDOPT_DEV is not set: the folder that holds the development pairs, one folder per dataset.")
    return Path(os.environ["FIDOPT_DEV"])


def family(name: str) -> list[str]:
    """The datasets whose descriptor names this family (``family``): those whose development pairs carry a truth that
    people made or verified, a family's configurations being tuned on them."""
    families = {d: descriptor(d).get("family") for d in datasets()}
    if name not in families.values():
        raise SystemExit(f"no family {name}: {', '.join(sorted({f for f in families.values() if f}))}")
    return [d for d, f in families.items() if f == name]


def pairs_of(dataset: str) -> list[str]:
    """The dataset's development pairs: what $FIDOPT_DEV was brought up to (``grow``), else the descriptor's."""
    grown = development() / dataset / "development.json"
    return json.loads(grown.read_text()) if grown.exists() else descriptor(dataset).get("development", [])


def grow(dataset: str, source: Path, count: int, avoid: list[str] = ()) -> list[str]:
    """The dataset's development cases brought up to ``count`` from the cases of ``source``, by the seeded order that
    leaves the test cases as they are (corpus.development; a test patient's other scans go in ``avoid``)."""
    if "from" in descriptor(dataset):
        raise SystemExit(f"{dataset} takes its cases from {descriptor(dataset)['from']['dataset']}: bring that dataset's up")
    have = pairs_of(dataset)
    if count <= len(have):  # brought up, never down: a case taken out of development could then be trained on
        print(f"{dataset}: {len(have)} development cases already")
        return have
    names = drawn(dataset, [p.name for p in source.iterdir() if p.is_dir()], count, avoid, have=have)
    if len(names) < count:
        print(f"{dataset}: {len(names)} development cases, the most this dataset can give (asked for {count})")
    return names


def training() -> Path:
    if "FIDOPT_TRAIN" not in os.environ:
        raise SystemExit("FIDOPT_TRAIN is not set: the folder that holds the cases a method may train on, one folder per dataset.")
    return Path(os.environ["FIDOPT_TRAIN"])


def trainable(dataset: str, pool: list[str], avoid: list[str]) -> list[str]:
    """The cases of ``pool`` a method may train on: neither test nor development (as brought up), nor held out by the
    draw, nor in ``avoid``: the cases that share a subject with a test or development case, which only a person can name."""
    info = descriptor(dataset)
    if "from" in info:
        raise SystemExit(f"{dataset} takes its cases from {info['from']['dataset']}: train on that dataset's")
    barred = {*info["cases"], *info.get("development", []), *pairs_of(dataset), *(info.get("draw") or {}).get("held_out", []), *avoid}
    return sorted(set(pool) - barred)


def warn_shared(dataset: str, names: list[str]) -> None:
    """A loud warning for the cases of ``names`` that share a subject with a test case (corpus.shared)."""
    if found := shared(dataset, names):
        lines = "".join(f"    {case}  shares a subject with  {test}\n" for case, test in sorted(found.items()))
        print(f"\n!!! {dataset}: {len(found)} of these cases share a subject with a test case:\n{lines}!!! A method tuned "
              "or trained on them is not to be scored on those test cases. --skip-shared leaves them out.\n",
              file=sys.stderr, flush=True)


def warn_exposed(dataset: str) -> None:
    """A loud warning when this machine's development or training cases share a subject with a test case of ``dataset``."""
    found = []
    for variable in ("FIDOPT_DEV", "FIDOPT_TRAIN"):
        folder = Path(os.environ.get(variable, "/nonexistent"))
        for held in sorted(folder.iterdir()) if folder.is_dir() else ():
            if held.name in datasets():
                cases = [case.name for case in held.iterdir() if case.is_dir()]
                found += [f"{held.name}/{case}" for case, test in shared(held.name, cases).items() if test.startswith(f"{dataset}/")]
    if found:
        print(f"\n!!! {len(found)} cases on this machine share a subject with a test case of {dataset}: "
              f"{', '.join(found[:8])}{' ...' if len(found) > 8 else ''}\n!!! A method tuned or trained on them may score "
              f"better on {dataset}'s test cases than it otherwise would.\n", file=sys.stderr, flush=True)


def keep(dataset: str, names: list[str]) -> None:
    """The cases of ``grow``, once they are built, beside them in $FIDOPT_DEV/<dataset>/development.json: the descriptor
    stays as it is."""
    (development() / dataset).mkdir(parents=True, exist_ok=True)
    (development() / dataset / "development.json").write_text(json.dumps(names, indent=1) + "\n")


def _apps_digest(folder: Path) -> str:
    """A fine-tuned app's folder, by the names, sizes and dates of its files: another bundle's rows are not this one's."""
    files = sorted((str(p.relative_to(folder)), p.stat().st_size, p.stat().st_mtime_ns) for p in folder.rglob("*") if p.is_file())
    return hashlib.sha256(json.dumps(files).encode()).hexdigest()[:16]


#: The apps folder the shell gave (FIDOPT_APPS), which a configuration without its own "apps" runs from
SHELL_APPS = os.environ.get("FIDOPT_APPS")


def _configure(configuration: dict) -> None:
    """The environment the next run reads its configuration from."""
    apps = configuration.get("apps", SHELL_APPS)
    for key, value in (("FIDOPT_SET", "\n".join(configuration.get("set", []))), ("FIDOPT_APPS", apps),
                       ("FIDOPT_APPS_DIGEST", _apps_digest(Path(apps)) if apps else None)):
        if value:
            os.environ[key] = value
        else:
            os.environ.pop(key, None)


def board(dataset: str, tries: dict[str, dict], pairs: list[str]) -> dict[str, dict]:
    """{label: line} on these development pairs, each ranked against the others (no registration is the reference, as on
    a leaderboard)."""
    loaded = tables.load(dataset, pairs)
    lines = {(label, "dev"): tables.line(dataset, t["method"], loaded[(t["method"], label)], pairs)
             for label, t in tries.items() if (t["method"], label) in loaded}
    return {key[0]: line for key, line in tables.ranked(lines, descriptor(dataset).get("unranked", ()))}


def tune(tries: dict[str, dict], name: str, gpu: str, timeout: float, scout=None) -> dict:
    """The configurations on the family's development pairs, ranked; with ``scout`` (the options scout.config made) each
    one's outputs are also inspected by KonfAI Scout, the reports beside its rows (scout.py)."""
    from .prompted import protocols
    from .run import applies, described, refusal, run  # the scorer's heavy imports, only when something runs
    try:
        for label, configuration in tries.items():  # refused before any run, each read with its own apps
            _configure(configuration)
            if protocols(configuration["method"]):  # ponytail: no prompted tuning board; add one when a prompted app is tuned
                raise SystemExit(f"{label}: {configuration['method']} runs from prompts: tune it with fidopt run on development cases")
            if configuration.get("set") and not described(configuration["method"]):
                raise SystemExit(f"{label}: {configuration['method']} is no app to take these settings: {configuration['set']}")
    finally:
        _configure({})
    os.environ["FIDOPT_DATA"] = str(development())
    os.environ["FIDOPT_RESULTS"] = str(development() / "results")
    boards: dict[str, dict] = {}
    skipped: list[dict] = []
    for dataset in family(name):
        pairs = pairs_of(dataset)
        if not pairs:
            skipped.append({"dataset": dataset, "why": "no development pair"})
            continue
        _configure({})
        if applies("identity", dataset):
            run("identity", dataset, pairs, "cpu", "none", timeout)
        ran = {}
        for label, configuration in tries.items():
            _configure(configuration)  # before applies(): the method may be an app of its own folder
            if why := refusal(configuration["method"], dataset):
                skipped.append({"dataset": dataset, "label": label, "why": f"{configuration['method']} does not apply: {why}"})
                continue
            run(configuration["method"], dataset, pairs, gpu, label, timeout, scout=scout)
            ran[label] = configuration
        _configure({})
        if ran:
            boards[dataset] = board(dataset, ran, pairs)
    ranks = {label: [boards[d].get(label, {}).get("rank") for d in boards] for label in tries}
    order = sorted(tries, key=lambda label: np.mean([np.inf if r is None else r for r in ranks[label]] or [np.inf]))
    summary = {"family": name, "tries": tries, "order": order, "skipped": skipped,
               "boards": {d: {label: {k: v for k, v in line.items() if k != "notes"} for label, line in b.items()} for d, b in boards.items()}}
    (development() / "results").mkdir(parents=True, exist_ok=True)  # nothing ran when every dataset was skipped
    (development() / "results" / f"tune_{name}.json").write_text(json.dumps(summary, indent=1) + "\n")
    show(summary)
    return summary


def _cell(line: dict, key: str) -> str:
    """A configuration's cell on one dataset: its mean and its rank, or "failed" when it failed on every case. Its mean
    is then the unregistered pair's (tables.line scores a failed case so), not a score of its own, and it has no rank."""
    if line.get("failed") and line["failed"] == line["of"]:
        return f" | {'failed':>8s} #{'-':<4s}"
    return f" | {line.get(key, float('nan')):8.3f} #{line.get('rank', float('nan')):<4.1f}"


def show(summary: dict) -> None:
    datasets = list(summary["boards"])
    keys = {d: next((k for k in ("dice", "tre", "hd95") if k not in descriptor(d).get("unranked", [])
                     and any(k in line for line in summary["boards"][d].values())), "dice") for d in datasets}
    print(f"\n{summary['family']} development pairs" + "".join(f" | {d} ({keys[d]})" for d in datasets))
    for label in summary["order"]:
        cells = [summary["boards"][d].get(label, {}) for d in datasets]
        ranks = [c.get("rank") for c in cells]
        mean = np.mean(ranks) if ranks and all(r is not None for r in ranks) else None
        print(f"{label:28s} {'' if mean is None else f'{mean:5.2f}':>6s}"
              + "".join(_cell(c, keys[d]) for c, d in zip(cells, datasets))
              + f"   {summary['tries'][label]['method']} {' '.join(summary['tries'][label].get('set', []))}"
              + "".join(f"   failed {c['failed']}/{c['of']} on {d}" for c, d in zip(cells, datasets) if c.get("failed")))
    for entry in summary["skipped"]:
        print(f"skipped {entry['dataset']}{' for ' + entry['label'] if 'label' in entry else ''}: {entry['why']}")
