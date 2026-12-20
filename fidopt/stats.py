"""Paired comparisons of configurations on their rows, without running anything: JSON in, JSON out.

    echo '{"op": "compare", ...}' | python -m fidopt.stats

Every number comes from the per-case scores KonfAI Eval wrote into the rows (a failed case counts as tables.line counts
it). The rule that turns these numbers into a decision, and the thresholds, are the caller's:

- ``means``: per dataset, the main measure and each label's means, failures and GPU seconds.
- ``compare``: for each pair of labels, the posterior of the mean paired difference on each dataset and measure
  (Student t with Jeffreys' prior: t(n-1, mean, sd/sqrt(n))), in units of the caller's thresholds, and its average over
  the datasets, each weighing the same, as a family's board weighs them.
- ``bbc``: how much the best label's gain owes to having been picked on these cases (Tsamardinos 2018): bootstrap the
  cases, pick the best in-bag, score it out-of-bag.
- ``family``: the datasets of a family a method can run on, with their development and test cases.

A dataset with fewer than MIN_CASES cases in common takes no part and is listed under "skipped". With ``scope``, a
method, every label is scored on that method's structures (a segmentation compared with a reference that writes only
some of the dataset's).

A request, one JSON object (a label is the folder of $FIDOPT_RESULTS its rows are filed under,
``<label>/<method>/<dataset>.json``, as fidopt tune and fidopt run --machine write them):

    {"op": "family", "family": FAMILY, "method": METHOD}
    {"op": "means", "datasets": {DATASET: [CASE, ...]}, "labels": {LABEL: METHOD}, "scope": METHOD}
    {"op": "compare", "datasets": ..., "labels": ..., "pairs": [[LABEL, LABEL], ...],
     "main": {DATASET: MEASURE}, "thresholds": {DATASET: {MEASURE: UNIT}}}
    {"op": "bbc", "datasets": ..., "labels": ..., "baseline": LABEL, "main": ..., "thresholds": ...}

``scope`` is optional everywhere it is taken.
"""
import json
import sys

import numpy as np

from . import tables
from .corpus import descriptor

DRAWS, BOOTSTRAPS, MIN_CASES = 20000, 2000, 3
#: Higher is better, or lower: tables.METRICS, and the share of folded voxels a row keeps beside them
SENSE = {**{metric: sign for metric, (_, sign) in tables.METRICS.items()}, "folds": -1}

Values = dict[str, dict[str, float]]  # {measure: {case: value}}


def values(dataset: str, method: str, rows: dict[str, dict], cases: list[str]) -> Values:
    """Each measure's value per case, a failed case counted as on the board. Folds have no value for a failed case."""
    out = {measure: {c: v for c, v in by_case.items() if v is not None}
           for measure, by_case in tables.line(dataset, method, rows, cases).get("_cases", {}).items()}
    out["folds"] = {c: rows[c]["folds"] for c in cases if c in rows and "folds" in rows[c] and "error" not in rows[c]}
    return out


def gains(a: dict[str, float], b: dict[str, float], measure: str) -> np.ndarray:
    """On the cases both have, how much better a is than b, a positive number being better whatever the measure."""
    return SENSE[measure] * np.array([a[c] - b[c] for c in sorted(set(a) & set(b))], dtype=float)


def posterior(z: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Draws of the mean of z. A catastrophic case inflates the standard deviation, so it blocks a win."""
    scale = z.std(ddof=1) / np.sqrt(len(z))
    return z.mean() + (scale * rng.standard_t(len(z) - 1, DRAWS) if scale > 0 else np.zeros(DRAWS))


def compared(a: dict[str, Values], b: dict[str, Values], main: dict[str, str], thresholds: dict[str, dict[str, float]]) -> dict:
    """a against b on every dataset of ``thresholds``: the probabilities a rule reads, in units of its thresholds (a gain
    of 1 is one threshold). ``secondary`` holds every measure but the main one, each against its own threshold. Each pair
    on the same draws: what a comparison finds does not depend on what else was asked with it."""
    rng = np.random.default_rng(0)
    draws: dict[str, dict[str, np.ndarray]] = {}
    delta: dict[str, dict[str, float]] = {}
    skipped: list[str] = []
    for dataset, units in thresholds.items():
        z = {m: gains(a[dataset].get(m, {}), b[dataset].get(m, {}), m) for m in units}
        if len(z[main[dataset]]) < MIN_CASES:
            skipped.append(dataset)
            continue
        delta[dataset] = {m: float(g.mean()) for m, g in z.items() if len(g) >= MIN_CASES}
        draws[dataset] = {m: posterior(g, rng) / units[m] for m, g in z.items() if len(g) >= MIN_CASES}
    if not draws:
        return {"skipped": skipped, "error": "no dataset with enough cases in common"}
    family = np.mean([draws[d][main[d]] for d in draws], axis=0)
    out = {"main": {"p_better": float((family > 1).mean()), "p_worse": float((family < -1).mean()), "gain": float(family.mean()),
                    "interval": [float(q) for q in np.quantile(family, [0.025, 0.975])]},
           "datasets": {d: {"measure": main[d], "delta": delta[d][main[d]], "p_better": float((draws[d][main[d]] > 1).mean()),
                            "p_worse": float((draws[d][main[d]] < -1).mean())} for d in draws},
           "secondary": {}, "skipped": skipped}
    for measure in sorted({m for d in draws for m in draws[d]}):  # the main measure of one dataset may be secondary on another
        here = {d: draws[d][measure] for d in draws if measure in draws[d] and measure != main[d]}
        if here:
            average = np.mean(list(here.values()), axis=0)
            out["secondary"][measure] = {"p_inferior": float((average < -1).mean()), "gain": float(average.mean()),
                                         "datasets": {d: float((v < -1).mean()) for d, v in here.items()}}
    return out


def optimism(by_label: dict[str, dict[str, Values]], baseline: str, main: dict[str, str], units: dict[str, float]) -> dict:
    """BBC over the labels' main measure on each dataset, in units of the main thresholds: ``observed`` is the best label's
    gain over the baseline on all the cases, ``corrected`` its bootstrap estimate out of the cases it was picked on."""
    rng = np.random.default_rng(0)
    shared = {d: sorted(set.intersection(*(set(v[d].get(main[d], {})) for v in by_label.values()))) for d in units}
    cases = {d: found for d, found in shared.items() if len(found) >= MIN_CASES}
    datasets, labels = list(cases), [label for label in by_label if label != baseline]
    if not datasets or not labels:
        return {"observed": 0.0, "corrected": 0.0, "optimism": 0.0, "bootstraps": 0}
    table = {d: np.array([[SENSE[main[d]] * (by_label[label][d][main[d]][c] - by_label[baseline][d][main[d]][c]) for c in cases[d]]
                          for label in labels]) / units[d] for d in datasets}  # {dataset: labels x cases}
    observed = float(np.mean([table[d].mean(axis=1) for d in datasets], axis=0).max())
    outside = []
    for _ in range(BOOTSTRAPS):
        picks = {d: rng.integers(0, table[d].shape[1], table[d].shape[1]) for d in datasets}
        inside = np.mean([table[d][:, picks[d]].mean(axis=1) for d in datasets], axis=0)
        best = int(inside.argmax())
        left = [table[d][best, np.setdiff1d(np.arange(table[d].shape[1]), picks[d])] for d in datasets]
        left = [v.mean() for v in left if v.size]
        if left:
            outside.append(float(np.mean(left)))
    corrected = float(np.mean(outside)) if outside else observed
    return {"observed": observed, "corrected": corrected, "optimism": observed - corrected, "bootstraps": len(outside)}


def _loaded(datasets: dict[str, list[str]], labels: dict[str, str], scope: str | None = None) -> tuple[dict[str, dict[str, Values]], dict[str, dict[str, dict]]]:
    """{label: {dataset: values}} and the rows they come from, for ``labels`` ({label: method}), on ``scope``'s structures."""
    rows = {d: tables.load(d, cases) for d, cases in datasets.items()}
    found: dict[str, dict[str, Values]] = {}
    for label, method in labels.items():
        found[label] = {d: values(d, scope or method, rows[d].get((method, label), {}), cases) for d, cases in datasets.items()}
    return found, {d: {label: rows[d].get((method, label), {}) for label, method in labels.items()} for d in datasets}


def _main(dataset: str, present: Values) -> str | None:
    unranked = descriptor(dataset).get("unranked", [])
    return next((m for m in tables.MAIN if m not in unranked and present.get(m)), None)


def means(datasets: dict[str, list[str]], labels: dict[str, str], scope: str | None = None) -> dict:
    found, rows = _loaded(datasets, labels, scope)
    out = {}
    for dataset in datasets:
        lines = {}
        for label in labels:
            here = found[label][dataset]
            lines[label] = {**{m: float(np.mean(list(v.values()))) for m, v in here.items() if v},
                            "cases": len(rows[dataset][label]), "failed": [c for c, r in rows[dataset][label].items() if "error" in r],
                            "seconds": [r["seconds"] for r in rows[dataset][label].values() if "seconds" in r],
                            "gpu_seconds": float(sum(r.get("seconds", 0) for r in rows[dataset][label].values()))}
        out[dataset] = {"main": next((m for label in labels if (m := _main(dataset, found[label][dataset]))), None), "labels": lines}
    return out


def family_cases(name: str, method: str) -> dict:
    """The family's datasets this method can run on, with their development and test cases; the others under skipped."""
    from .run import applies  # the scorer's heavy imports, only for the runner's one call
    from .corpus import development_cases
    from .tune import family
    datasets, skipped = {}, []
    for dataset in family(name):
        pairs = development_cases(dataset)
        if not pairs:
            skipped.append({"dataset": dataset, "why": "no development pair"})
        elif not applies(method, dataset):
            skipped.append({"dataset": dataset, "why": f"{method} does not apply"})
        else:
            datasets[dataset] = {"pairs": pairs, "test": descriptor(dataset)["cases"], "identity": applies("identity", dataset)}
    return {"datasets": datasets, "skipped": skipped}


def answer(request: dict) -> dict | list:
    op = request["op"]
    if op == "family":
        return family_cases(request["family"], request["method"])
    if op == "means":
        return means(request["datasets"], request["labels"], request.get("scope"))
    found, _ = _loaded(request["datasets"], request["labels"], request.get("scope"))
    if op == "compare":
        return [compared(found[a], found[b], request["main"], request["thresholds"]) for a, b in request["pairs"]]
    if op == "bbc":
        units = {d: request["thresholds"][d][request["main"][d]] for d in request["thresholds"]}
        return optimism(found, request["baseline"], request["main"], units)
    raise SystemExit(f"no operation {op}: family, means, compare, bbc")


if __name__ == "__main__":
    from .site import finite

    json.dump(finite(answer(json.load(sys.stdin))), sys.stdout, allow_nan=False)  # JSON has no NaN: null instead
