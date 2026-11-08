"""Configurations compared on development pairs, the pairs a dataset sets aside for tuning and never tests on.

    fidopt build NAME --from FOLDER --dev [--count N]   the dataset's development pairs, into $FIDOPT_DEV
    fidopt tune TRIES.json --family NAME [--out FILE]

TRIES.json maps a label to one configuration: {"label": {"method": "impact_reg@Elastix#rigid", "set": ["NAME=VALUE"],
"seed": 1, "apps": "folder of a fine-tuned app"}}, only "method" being required. A family (datasets/families.json) names
datasets; a dataset with no development pair, and one a configuration does not apply to, are left out and listed under
"skipped". A configuration's rows go to $FIDOPT_DEV/results/<label>/, never among the benchmark's, and are run again when
its settings change. The configurations are then ranked as a leaderboard ranks methods: on each dataset by their mean rank
over the measures, then by the mean of those ranks over the family's datasets.
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from . import tables
from .corpus import REPOSITORY, descriptor
from .corpus import development as drawn


def development() -> Path:
    if "FIDOPT_DEV" not in os.environ:
        raise SystemExit("FIDOPT_DEV is not set: the folder that holds the development pairs, one folder per dataset.")
    return Path(os.environ["FIDOPT_DEV"])


def family(name: str) -> list[str]:
    families = json.loads((REPOSITORY / "datasets" / "families.json").read_text())
    if name not in families or name.startswith("_"):
        raise SystemExit(f"no family {name}: {', '.join(k for k in families if not k.startswith('_'))}")
    return families[name]


def pairs_of(dataset: str) -> list[str]:
    """The dataset's development pairs: what $FIDOPT_DEV was brought up to (``grow``), else the descriptor's."""
    grown = development() / dataset / "development.json"
    return json.loads(grown.read_text()) if grown.exists() else descriptor(dataset)["development"]


def grow(dataset: str, source: Path, count: int, avoid: list[str] = ()) -> list[str]:
    """The dataset's development cases brought up to ``count`` from the cases of ``source``, by the seeded order that
    leaves the test cases as they are (corpus.development; a test patient's other scans go in ``avoid``). The descriptor
    stays as it is: the list is written beside the cases, in $FIDOPT_DEV/<dataset>/development.json."""
    if "from" in descriptor(dataset):
        raise SystemExit(f"{dataset} takes its cases from {descriptor(dataset)['from']['dataset']}: bring that dataset's up")
    names = drawn(dataset, [p.name for p in source.iterdir() if p.is_dir()], count, avoid)
    if len(names) < count:
        print(f"{dataset}: {len(names)} development cases, the most this dataset can give (asked for {count})")
    folder = development() / dataset
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "development.json").write_text(json.dumps(names, indent=1) + "\n")
    return names


def _apps_digest(folder: Path) -> str:
    """A fine-tuned app's folder, by the names, sizes and dates of its files: another bundle's rows are not this one's."""
    files = sorted((str(p.relative_to(folder)), p.stat().st_size, p.stat().st_mtime_ns) for p in folder.rglob("*") if p.is_file())
    return hashlib.sha256(json.dumps(files).encode()).hexdigest()[:16]


def _configure(configuration: dict) -> None:
    """The environment the next run reads its configuration from."""
    apps = configuration.get("apps")
    for key, value in (("FIDOPT_SET", "\n".join(configuration.get("set", []))), ("FIDOPT_SEED", configuration.get("seed")),
                       ("FIDOPT_APPS", apps), ("FIDOPT_APPS_DIGEST", _apps_digest(Path(apps)) if apps else None)):
        if value in (None, ""):
            os.environ.pop(key, None)
        else:
            os.environ[key] = str(value)


def board(dataset: str, tries: dict[str, dict], pairs: list[str]) -> dict[str, dict]:
    """{label: line} on these development pairs, each ranked against the others (no registration is the reference, as on
    a leaderboard)."""
    loaded = tables.load(dataset, pairs)
    lines = {(label, "dev"): tables.line(dataset, t["method"], loaded[(t["method"], label)], pairs)
             for label, t in tries.items() if (t["method"], label) in loaded}
    return {key[0]: line for key, line in tables.ranked(lines, descriptor(dataset).get("unranked", ()))}


def tune(tries: dict[str, dict], name: str, gpu: str, timeout: float, out: Path | None = None) -> dict:
    from .run import applies, run  # the scorer's heavy imports, only when something runs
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
            if not applies(configuration["method"], dataset):
                skipped.append({"dataset": dataset, "label": label, "why": f"{configuration['method']} does not apply"})
                continue
            _configure(configuration)
            run(configuration["method"], dataset, pairs, gpu, label, timeout)
            ran[label] = configuration
        _configure({})
        boards[dataset] = board(dataset, ran, pairs)
    ranks = {label: [boards[d].get(label, {}).get("rank") for d in boards] for label in tries}
    order = sorted(tries, key=lambda label: np.mean([np.inf if r is None else r for r in ranks[label]] or [np.inf]))
    summary = {"family": name, "tries": tries, "order": order, "skipped": skipped,
               "boards": {d: {label: {k: v for k, v in line.items() if k != "notes"} for label, line in b.items()} for d, b in boards.items()}}
    path = out or development() / "results" / f"tune_{name}.json"
    path.write_text(json.dumps(summary, indent=1) + "\n")
    show(summary)
    return summary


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
              + "".join(f" | {c.get(keys[d], float('nan')):8.3f} #{c.get('rank', float('nan')):<4.1f}" for c, d in zip(cells, datasets))
              + f"   {summary['tries'][label]['method']} {' '.join(summary['tries'][label].get('set', []))}")
    for entry in summary["skipped"]:
        print(f"skipped {entry['dataset']}{' for ' + entry['label'] if 'label' in entry else ''}: {entry['why']}")
