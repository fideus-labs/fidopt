"""From the result rows to the boards.

A dataset's board: one line per method and machine, the mean of each metric over the dataset's test cases. A case a
method failed on is scored as the unregistered pair (the ``identity`` row of that case), as challenges do with a
missing submission: dropping it would reward the failure. A track's board (datasets/tracks.json: a chosen set of datasets) ranks
the methods that cover all its datasets by their mean rank over them.

results/notes.json flags a result or takes a metric out of it (a ground truth that is the method's own output).

For the Learn2Reg validation tasks the board is also computed the organisers' way (``official``), so that a line can be
read beside theirs, and ``parity`` checks it: the zero field against the per-case values of the organisers' own
zero-displacement submission.
"""
import json

import numpy as np

from .corpus import REPOSITORY, descriptor, results, tracks

NOTES = REPOSITORY / "results" / "notes.json"
#: metric: (column title, +1 when higher is better else -1)
METRICS = {"dice": ("Dice", 1), "hd95": ("HD95 mm", -1), "tre": ("TRE mm", -1), "sdlogj": ("SDlogJ", -1)}


def load(dataset: str, cases: list[str] | None = None) -> dict[tuple[str, str], dict[str, dict]]:
    """{(method, machine): {case: row}} for the dataset's test cases, or for ``cases``."""
    wanted = set(cases or descriptor(dataset)["cases"])
    out = {}
    for path in sorted(results().glob(f"*/*/{dataset}.json")):
        rows = {row["case"]: row for row in json.loads(path.read_text()) if row["case"] in wanted}
        if rows:
            out[(path.parent.name, path.parent.parent.name)] = rows
    return out


def reference(dataset: str, cases: list[str] | None = None) -> dict[str, dict]:
    """The zero-field row of every case, whatever machine it was scored on."""
    return next((rows for (method, _), rows in load(dataset, cases).items() if method == "identity"), {})


def notes(method: str, dataset: str) -> list[dict]:
    path = NOTES
    return [n for n in (json.loads(path.read_text()) if path.exists() else [])
            if n["dataset"] == dataset and n["method"] in (method, method.partition("@")[0])]


def line(dataset: str, method: str, rows: dict[str, dict], cases: list[str] | None = None) -> dict:
    """The board line of one method: means over the test cases (or ``cases``), a failed case counted as unregistered."""
    cases = cases or descriptor(dataset)["cases"]
    zero = reference(dataset, cases)
    failed = [c for c in cases if c in rows and "error" in rows[c]]
    out = {"cases": sum(c in rows for c in cases), "of": len(cases), "failed": len(failed)}
    out["date"] = max((r.get("date", "") for r in rows.values()), default="")
    left_out = {m for n in notes(method, dataset) for m in n.get("exclude", [])}
    left_out |= {"rtre"} if "tre" in left_out else set()
    for metric in (METRICS.keys() | {"rtre"}) - left_out:  # rTRE is shown, never ranked: it is the TRE over a length
        values = [(zero.get(c, {}) if c in failed else rows[c]).get(metric) for c in cases if c in rows]
        values = [v for v in values if v is not None]
        if values and (metric != "rtre" or len(values) == out["cases"]):  # rows scored before rTRE existed have none
            out[metric] = float(np.mean(values))
    for key in ("folds", "seconds", "ram_mb", "vram_mb"):
        values = [rows[c][key] for c in cases if c in rows and key in rows[c] and c not in failed]
        if values:
            out[key] = float(np.mean(values))
    return out


def ranked(lines: dict[tuple[str, str], dict], unranked=()) -> list[tuple[tuple[str, str], dict]]:
    """The lines ordered by their mean rank over the metrics every ranked line has, ``unranked`` metrics left out.
    One line a method is ranked: its latest complete one, when it was measured on several machines. The zero field is
    the reference, not a competitor: its perfect regularity would place it above methods that register. A line that
    failed on every case is that same zero field under a method's name, and is not ranked either."""
    complete = {}
    for key, value in sorted(lines.items(), key=lambda item: item[1].get("date", "")):
        if value["cases"] == value["of"] and key[0] != "identity" and value.get("failed", 0) < value["of"]:
            complete = {k: v for k, v in complete.items() if k[0] != key[0]} | {key: value}
    shared = [m for m in METRICS if m not in unranked and complete and all(m in v for v in complete.values())]
    for metric in shared:
        order = sorted(complete, key=lambda k: -METRICS[metric][1] * complete[k][metric])
        for position, key in enumerate(order, 1):
            complete[key].setdefault("ranks", []).append(position)
    for value in complete.values():
        if "ranks" in value:
            value["rank"] = float(np.mean(value.pop("ranks")))
    return sorted(lines.items(), key=lambda item: (item[1].get("rank", float("inf")), item[0][0] == "identity", item[0]))


def official_case(info: dict, row: dict) -> dict:
    """A case's metrics as MDL-UzL/L2R evaluation computes them. DSC and HD95 over the task's labels: a label absent
    from the fixed or the unwarped moving map is left out, one the warp emptied counts 0 and an infinite distance;
    HD95 in voxels (the official code gives the surface distances a unit spacing)."""
    rule = info["official"]
    out = {"TRE": row.get("tre", np.nan), "SDlogJ": row.get("sdlogj_mask" if rule["sdlogj_in_mask"] else "sdlogj", np.nan)}
    if rule["labels"] and "per_label" in row:
        spacing = row["spacing"]
        assert max(spacing) - min(spacing) < 1e-4, "HD95 in voxels is undefined on an anisotropic grid"
        present = [k for k in rule["labels"] if k in row["labels"]]
        out["DSC"] = float(np.mean([row["per_label"].get(str(k), [0.0])[0] for k in present]))
        out["HD95"] = float(np.mean([row["per_label"].get(str(k), [0, np.inf])[1] / spacing[0] for k in present]))
    return out


def official(dataset: str, rows: dict[str, dict]) -> dict:
    """{metric: {mean, std, 30}} the board's way: std with the board's degrees of freedom, "30" the 30th percentile of
    the case values."""
    info = descriptor(dataset)
    cases = [official_case(info, rows[c]) for c in info["cases"] if c in rows and "error" not in rows[c]]
    out = {}
    for metric in ("DSC", "HD95", "TRE", "SDlogJ"):
        values = np.array([c[metric] for c in cases if metric in c], dtype=float)
        if len(values) and np.isfinite(values).any():
            out[metric] = {"mean": float(values.mean()), "std": float(values.std(ddof=info["official"]["std_ddof"])),
                           "30": float(np.quantile(values, 0.3))}
    return out


def parity(dataset: str, tolerance: float = 1e-4) -> bool:
    """The zero field against the organisers' zero-displacement submission (datasets/<name>/official_zero.json), case
    by case: the proof that the pairs, the ground truth and the scorer are theirs."""
    info, zero = descriptor(dataset), reference(dataset)
    theirs = json.loads((REPOSITORY / "datasets" / dataset / "official_zero.json").read_text())["cases"]
    passed = len(zero) == len(info["cases"])
    for metric in ("DSC", "HD95", "TRE", "SDlogJ"):  # the file holds the metrics that are the board's own measurement
        pairs = [(official_case(info, zero[c]).get(metric), theirs[c][metric]) for c in info["cases"]
                 if c in zero and metric in theirs.get(c, {})]
        if not pairs:
            continue
        gap = max(abs(a - b) if a is not None else float("inf") for a, b in pairs)
        passed &= gap < tolerance
        print(f"{dataset:20s} {metric:7s} {len(pairs):3d} cases  ours {np.mean([a for a, _ in pairs]):.5f}  "
              f"official {np.mean([b for _, b in pairs]):.5f}  max |difference| {gap:.1e}  {'PASS' if gap < tolerance else 'FAIL'}")
    return passed


def board(dataset: str) -> list[tuple[tuple[str, str], dict]]:
    """The dataset's lines, ranked. A line whose settings were chosen for the task (tier 2: the method's or the
    variant's ``tier`` in method.json) is never compared with lines run on defaults: it follows them, unranked. A
    method whose method.json sets ``"board": false`` is kept in results/ and left off the boards, and so are the rows
    of a dataset its method.json no longer applies to (run before its scope was narrowed)."""
    from .run import METHODS, applies, method_info  # not at the top: run needs the scorer's heavy imports, a table does not
    lines = {key: line(dataset, key[0], rows) for key, rows in load(dataset).items()}
    def described(method):  # not a field scored from elsewhere
        return method == "identity" or (METHODS / method.partition("@")[0] / "method.json").exists()
    lines = {key: value for key, value in lines.items()
             if not described(key[0]) or (method_info(key[0]).get("board", True) and applies(key[0], dataset))}
    tuned = {key: {**value, "tier": 2} for key, value in lines.items() if described(key[0]) and method_info(key[0]).get("tier", 1) > 1}
    return ranked({k: v for k, v in lines.items() if k not in tuned}, descriptor(dataset).get("unranked", ())) + sorted(tuned.items())


def show(dataset: str) -> None:
    info, lines = descriptor(dataset), board(dataset)
    columns = [m for m in METRICS if any(m in v for _, v in lines)]
    unit = info.get("unit", "mm")
    print(f"\n{dataset}: {info['title']} ({len(info['cases'])} test cases"
          + ("" if info["aligned"] else "; aligned by the corpus") + ")")
    print(f"{'method':34s}{'machine':28s}{'cases':>7s}{'failed':>7s}{'rank':>6s}"
          + "".join(f"{METRICS[m][0].replace('mm', unit):>10s}" for m in columns) + f"{'folds %':>9s}{'seconds':>9s}{'GPU GB':>8s}")
    for (method, machine), v in lines:
        cells = "".join(f"{v[m]:10.4f}" if m in v else f"{'':>10s}" for m in columns)
        rank = f"{v['rank']:6.1f}" if "rank" in v else f"{'':>6s}"
        folds = f"{100 * v['folds']:9.3f}" if "folds" in v else f"{'':>9s}"
        seconds = f"{v['seconds']:9.0f}" if "seconds" in v else f"{'':>9s}"
        memory = f"{v['vram_mb'] / 1024:8.1f}" if v.get("vram_mb") else f"{'':>8s}"
        print(f"{method:34s}{machine:28s}{v['cases']:>4d}/{v['of']:<2d}{v['failed']:>7d}{rank}{cells}{folds}{seconds}{memory}")
    for method in sorted({m for (m, _), _ in lines}):
        for note in notes(method, dataset):
            print(f"  note, {method}" + (f", {note['case']}" if "case" in note else "") + f": {note['note']}")


def track(name: str) -> list[tuple[str, dict]]:
    """[(method, {rank, ranks: {dataset: rank}})]: the methods ranked on every dataset of the track first, by their
    mean rank over them; then the others."""
    datasets = tracks()[name]["datasets"]
    ranks: dict[str, dict[str, float]] = {}
    for dataset in datasets:
        for (method, _), v in board(dataset):
            if "rank" in v:
                ranks.setdefault(method, {})[dataset] = v["rank"]
    lines = [(m, {"ranks": r, **({"rank": float(np.mean(list(r.values())))} if len(r) == len(datasets) else {})})
             for m, r in ranks.items()]
    return sorted(lines, key=lambda item: (item[1].get("rank", float("inf")), -len(item[1]["ranks"]), item[0]))


def show_track(name: str) -> None:
    info = tracks()[name]
    print(f"\n{name}: {info['title']} (rank on each dataset, mean rank over the {len(info['datasets'])})")
    print(f"{'method':34s}{'rank':>6s}" + "".join(f"{d[:14]:>16s}" for d in info["datasets"]))
    for method, v in track(name):
        print(f"{method:34s}" + (f"{v['rank']:6.2f}" if "rank" in v else f"{'':>6s}")
              + "".join(f"{v['ranks'][d]:16.1f}" if d in v["ranks"] else f"{'-':>16s}" for d in info["datasets"]))
