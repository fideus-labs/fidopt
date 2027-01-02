"""From the result rows to the boards.

The rows are read through published.py. A dataset's board: one line per method and machine, the mean of each metric over the dataset's test cases with its
95% interval. Two lines are tied when a paired test on their ranks case by case does not find the upper one better
(``separated``); a line could hold any of the places of the lines it is tied with. A case a
method failed on is scored as the unregistered pair (the ``identity`` row of that case), as challenges do with a
missing submission: dropping it would reward the failure; its SDlogJ is the line's worst, the zero field's being
perfect. A row of another build of its case than the one its dataset records (``built``) is stale: it is left out,
and its line shown incomplete until the case is run again. A track's board (corpus.tracks(): a chosen set of datasets) ranks
the methods that cover all its datasets by their mean rank over them.

notes.json of the scores (published.notes) flags a result or takes a metric out of it (a ground truth that is the method's own output).

For the Learn2Reg validation tasks the board is also computed the organizers' way (``challenge_measures``), so that a line can be
read beside theirs, and ``parity`` checks it: the zero field against the per-case values of the organizers' own
zero-displacement submission.
"""
import json

import numpy as np
from scipy import stats

from ..corpus import truth, admitted, restriction, builds, descriptor, dataset_file, development_cases, folder, results, settings, task, tracks, unslug, written
from . import published

#: metric: (column title, +1 when higher is better else -1)
METRICS = {"dice": ("Dice", 1), "dice_organs": ("Organs Dice", 1), "sdice": ("Surface Dice", 1),
           # a segmentation from prompts (prompted.py): the first mask, the areas over the corrections
           "dice_first": ("First Dice", 1), "dice_auc": ("Dice AUC", 1), "sdice_auc": ("SDice AUC", 1), "hd95": ("HD95 mm", -1), "tre": ("TRE mm", -1), "sdlogj": ("SDlogJ", -1),
           "mae": ("MAE", -1), "psnr": ("PSNR dB", 1), "ssim": ("SSIM", 1)}
#: Shown on the boards, never ranked: rTRE, the TRE over a length; the anatomy segmented on a synthetic image, against a
#: program's reading of the real one.
SHOWN = {"rtre": ("rTRE", -1), "seg_dice": ("Anatomy Dice", 1), "seg_hd95": ("Anatomy HD95 mm", -1)}
#: The measure a dataset is read by, as the site takes it: the first of these its board ranks
MAIN = ("dice_auc", "dice", "tre", "hd95", "mae", "psnr", "ssim")


def load(dataset: str, cases: list[str] | None = None, protocol: str | None = None) -> dict[tuple[str, str], dict[str, dict]]:
    """{(method, machine): {case: row}} for the dataset's test cases, or for ``cases``: the published rows
    (published.py), with this machine's own over them; a stale row (of another build than the recorded one) left out.
    The rows of the methods given no prompt, or of a prompted method's ``protocol`` (prompted.py)."""
    now = builds(dataset, descriptor(dataset)["cases"] if cases is None else cases)
    def fresh(rows):  # a line with rows on these cases is kept, all of them stale too: shown incomplete
        return {c: row for c, row in rows.items() if c in now and now[c] in (None, row.get("built"))}
    out = {key: fresh(rows) for key, rows in published.rows(dataset, protocol).items() if now.keys() & rows.keys()}
    for path in sorted(results().glob(f"*/*/{published.named(dataset, protocol)}.json")):
        lines: dict[str, dict] = {}  # a method run with settings of its own (--set, development rows) is a line of its own
        for row in written(path):
            lines.setdefault(settings(unslug(path.parent.name), row.get("set")), {})[row["case"]] = row
        for method, mine in lines.items():
            if now.keys() & mine.keys():
                key = (method, path.parent.parent.name)
                out[key] = {**out.get(key, {}), **fresh(mine)}
    info = descriptor(dataset)
    out = {key: {case: annotated(row, info) for case, row in rows.items()} for key, rows in out.items()}
    if truth.versions(info):  # the rows of one version of the truth: a leaderboard compares results scored against the same truth
        version = truth.ranked(info, [row for rows in out.values() for row in rows.values()])
        out = {key: kept for key, rows in out.items() if (kept := {case: row for case, row in rows.items() if truth.of(row, info) == version})}
    return dict(sorted(out.items(), key=lambda line: f"{line[0][1]}/{line[0][0]}"))


def scored(dataset: str) -> bool:
    """Does the dataset have rows, published or this machine's?"""
    return dataset in published.scored() or any(results().glob(f"*/*/{dataset}.*json"))


def reference(dataset: str, cases: list[str] | None = None) -> dict[str, dict]:
    """The zero-field row of every case, whatever machine it was scored on."""
    return next((rows for (method, _), rows in load(dataset, cases).items() if method == "identity"), {})


def notes(method: str, dataset: str) -> list[dict]:
    return [n for n in (published.notes())
            if n["dataset"] == dataset and n["method"] in (method, method.partition("#")[0])]


def left_out(method: str, dataset: str) -> set[str]:
    """The measures a note says are no result of this method on this dataset."""
    out = {metric for note in notes(method, dataset) for metric in note.get("exclude", [])}
    return out | ({"rtre"} if "tre" in out else set())


def covered(method: str, dataset: str, rows: dict[str, dict] | None = None) -> set[str] | None:
    """The dataset's structures a segmentation method writes, by its app.json's ``structures`` (names matched as in
    scoring, merges included), or, for maps computed elsewhere (fidopt score), those its ``rows`` found in one of them
    at least; None when it does not say."""
    from ..corpus.structures import match
    from ..run import described, method_info  # not at the top: run needs the scorer's heavy imports, a table does not
    if not described(method):
        scored = [r for r in (rows or {}).values() if "per_structure" in r]
        return {n for r in scored for n in (*r["per_structure"], *r.get("unannotated", ())) if n not in r["missing"]} if scored else None
    if not method_info(method).get("structures"):
        return None
    if (named := descriptor(dataset)["truth"].get("labels")) is None:  # a synthesis's truth may name no structure
        return None
    labels = {str(k): v for k, v in named.items()}
    found = match(labels, dict(enumerate(method_info(method)["structures"], 1)))
    return {labels[str(k)] for k, ids in found.items() if ids}


def over(row: dict, names: set[str]) -> dict:
    """A segmentation row's means over ``names`` of its structures."""
    kept = [v for n, v in row["per_structure"].items() if n in names]
    produced = [v[1] for v in kept if v[1] is not None]
    return {**row, "dice": float(np.mean([v[0] for v in kept])) if kept else None,
            "sdice": float(np.mean([v[2] for v in kept])) if kept and "sdice" in row else None,
            "hd95": float(np.mean(produced)) if produced else None}


def annotated(row: dict, info: dict) -> dict:
    """A segmentation row without the structures its case shows and its truth does not annotate (``truth.not_annotated``
    of the dataset's descriptor): one the method wrote there is not a false positive. ``unannotated`` names them: the
    method writes them."""
    left = set(row.get("spurious", ())) & set(info.get("truth", {}).get("not_annotated", {}).get(row["case"], ()))
    if not left:
        return row
    scored = {n: v for n, v in row["per_structure"].items() if n not in left}
    return over({**row, "per_structure": scored, "spurious": [n for n in row["spurious"] if n not in left], "unannotated": sorted(left)}, scored.keys())


def on_own(row: dict, own: set[str]) -> dict:
    """A segmentation row scored on the structures its method writes (and any it wrote where the truth has none): the
    dataset's others are left out, not counted at 0; one it writes but missed on this case still counts 0."""
    return over(row, own | set(row.get("spurious", ()))) if "per_structure" in row else row


def by_structure(rows: dict[str, dict], own: set[str], failed: int = 0) -> dict[str, list]:
    """{structure: [Dice, HD95]} of a segmentation's rows, of the structures its method writes (``own``): the mean over the
    cases that hold it (None: no distance), a ``failed`` one 0 in Dice on each, as in the line's."""
    found: dict[str, list] = {}
    for row in rows.values():
        for name, values in row.get("per_structure", {}).items():
            if name in own and name not in row.get("spurious", ()):  # drawn where the case has none: no score of that structure
                found.setdefault(name, []).append(values)
    mean = lambda values: round(sum(values) / len(values), 4) if values else None
    return {name: [mean([v[0] for v in each] + [0] * failed), mean([v[1] for v in each if v[1] is not None])] for name, each in found.items()}


def line(dataset: str, method: str, rows: dict[str, dict], cases: list[str] | None = None, protocol: str | None = None) -> dict:
    """The board line of one method: means over the test cases (or ``cases``). A failed case counts as unregistered,
    or as an empty label map; no image stands in for a failed synthesis, nor for a failed registration whose
    unregistered pair has no row, which leaves the line incomplete. A prompted method's line under its ``protocol``:
    over the cases with lesions to prompt."""
    cases = descriptor(dataset)["cases"] if cases is None else cases
    kind = task(descriptor(dataset))
    failed = [c for c in cases if c in rows and "error" in rows[c]]
    if kind == "segmentation":
        zero = {c: {"dice": 0.0, "sdice": 0.0, **({"dice_first": 0.0, "dice_auc": 0.0, "sdice_auc": 0.0} if protocol else {}), "hd95": None} for c in cases}
    else:  # a synthesis's source as given is a reference, not what a failed one scores
        zero = reference(dataset, cases) if failed and kind == "registration" else {}
    out = {"cases": sum(c in rows for c in cases) - sum(c not in zero for c in failed), "of": len(cases), "failed": len(failed)}
    if kind == "segmentation" and not protocol:
        named = set(descriptor(dataset)["truth"]["labels"].values())
        held, own = set(by_structure(rows, named)), covered(method, dataset, rows)
        out["_held"] = sorted(held)
        if own is not None:  # a method that writes part of the dataset's structures is scored on those, its coverage shown
            rows = {c: on_own(r, own) for c, r in rows.items()}
            out["coverage"], out["structures"] = [len(own & (held or named)), len(held or named)], by_structure(rows, own, len(failed))
            out["_lacks"] = sorted(named - own)
    out["date"] = max((r.get("date", "") for r in rows.values()), default="")
    counted = {c: zero.get(c, {}) if c in failed else rows[c] for c in cases if c in rows}
    scored = [r for r in counted.values() if r.keys() & set(MAIN)]
    for metric in sorted((METRICS.keys() | SHOWN) - left_out(method, dataset)):  # the same order at each call
        if metric in METRICS and any(metric not in r for r in scored):  # measured on a part of the cases: not the line's mean
            continue
        by_case = {c: r.get(metric) for c, r in counted.items()}
        if metric == "sdlogj" and failed:  # the zero field's is perfect: a failure must not improve it
            worst = max((v for c, v in by_case.items() if c not in failed and v is not None), default=None)
            by_case = {c: worst if c in failed else v for c, v in by_case.items()}
        values = [v for v in by_case.values() if v is not None]
        if values:
            out[metric] = float(np.mean(values))
            if len(values) > 1:  # the 95% t interval of the mean over the cases: its half-width
                out.setdefault("ci", {})[metric] = float(stats.t.ppf(0.975, len(values) - 1) * np.std(values, ddof=1) / np.sqrt(len(values)))
            if metric in METRICS:  # each case's value, for the ranks case by case (ranked); not published
                out.setdefault("_cases", {})[metric] = by_case
    for key in ("folds", "seconds", "ram_mb", "vram_mb"):
        values = [rows[c][key] for c in cases if c in rows and key in rows[c] and c not in failed]
        if values:  # the memory a dataset needs is its largest case's
            out[key] = float(np.max(values) if key.endswith("_mb") else np.mean(values))
    return out


def public(value: dict) -> dict:
    """A line without what is not published: its per-case values."""
    return {k: v for k, v in value.items() if not k.startswith("_")}


def ranked(lines: dict[tuple[str, str], dict], unranked=(), zero_ranked: bool = False) -> list[tuple[tuple[str, str], dict]]:
    """The lines ordered by their mean rank over the metrics every ranked line has, ``unranked`` metrics left out, the
    Dice of people's labels and the one of a program's organs (``dice_organs``) half a metric each;
    equal values share their mean rank, a missing one ranks last. One line a method is ranked: of its complete ones,
    the one that failed on the fewest cases, then the latest, when it was measured on several machines. The zero field
    is the reference, not a competitor: its perfect regularity would place it above methods that register. The source
    as given (``zero_ranked``, a synthesis) has no such edge: it is ranked, the floor a method has to beat. Not ranked
    either: a line that failed on every case, or that scores the zero field's main measure on every case (that same
    zero field under a method's name), or whose mean main measure does not beat the zero field's (``below_zero``, shown
    marked: it would rank on the smoothness of a field that barely moves); a line without the dataset's main measure
    (the first of ``MAIN`` some line has); a segmentation line that does not write the structures the board ranks: all
    those a case holds (``_held``) when a line writes them, else the largest set some line does, the one most lines write.
    A synthesis without its floor on every case ranks nothing: a method far below it would look
    like the best of the rest."""
    if zero_ranked and not floored(lines):
        return [(k, public(v)) for k, v in sorted(lines.items())]
    complete = {}
    for key, value in sorted(lines.items(), key=lambda item: (-item[1].get("failed", 0), item[1].get("date", ""))):
        if value["cases"] == value["of"] and (zero_ranked or key[0] != "identity") and value.get("failed", 0) < value["of"]:
            complete = {k: v for k, v in complete.items() if k[0] != key[0]} | {key: value}
    # a line without the dataset's main measure (a row of an older build, scored before its labels) is not ranked
    measure = next((m for m in MAIN if m not in unranked and any(m in v for v in lines.values())), None)
    # the zero field's values on a machine that has them: another's line may be all stale, shown empty
    zero = next((z for k, v in lines.items() if k[0] == "identity" and (z := v.get("_cases", {}).get(measure))), None)
    floor = None if zero_ranked else next((v[measure] for k, v in lines.items() if k[0] == "identity" and v["cases"] == v["of"]
                                           and measure in v), None)
    for key, value in complete.items():  # the zero field is the reference: a line has to beat it to be ranked
        if floor is not None and np.isfinite(floor) and key[0] != "identity" and measure in value \
                and not METRICS[measure][1] * (value[measure] - floor) > 0:  # a NaN mean beats nothing
            value["below_zero"] = True
    complete = {k: v for k, v in complete.items() if (measure is None or measure in v) and not v.get("below_zero")
                and (k[0] == "identity" or zero is None or v.get("_cases", {}).get(measure) != zero)}
    held = {n for v in lines.values() for n in v.get("_held", ())}
    lacks = {k: tuple(n for n in v.get("_lacks", ()) if n in held) for k, v in complete.items()}
    least = min(sorted(set(lacks.values())), key=lambda s: (len(s), -list(lacks.values()).count(s)), default=())
    complete = {k: v for k, v in complete.items() if lacks[k] == least}
    shared = [m for m in METRICS if m not in unranked and complete and all(m in v for v in complete.values())]
    both = {"dice", "dice_organs"}
    votes = [.5 if m in both and both <= set(shared) else 1 for m in shared]

    def mean_rank(of) -> list[float]:
        """Each complete line's mean rank over the shared metrics, ``of(line, metric)`` its value."""
        worse = [-METRICS[m][1] * np.array([of(v, m) for v in complete.values()], dtype=float) for m in shared]
        return np.average([stats.rankdata(np.nan_to_num(w, nan=np.inf)) for w in worse], axis=0, weights=votes).tolist()
    if shared:
        for value, rank in zip(complete.values(), mean_rank(lambda v, m: v[m])):
            value["rank"] = rank
        for case in next(iter(complete.values())).get("_cases", {}).get(shared[0], ()):  # the same on each case, for the test
            for value, rank in zip(complete.values(), mean_rank(lambda v, m: v["_cases"][m].get(case))):
                value.setdefault("case_ranks", {})[case] = rank
    worse = lambda v: -METRICS[measure][1] * v.get(measure, np.nan) if measure else 0.0  # of equal ranks, the best on the main measure first
    order = sorted(lines.items(), key=lambda item: (item[1].get("rank", float("inf")), item[0][0] == "identity", np.nan_to_num(worse(item[1]), nan=np.inf), item[0]))
    places = [v for _, v in order if "rank" in v]
    for above, below in zip(places, places[1:]):
        below["tied"] = not separated(above, below)
    held = [1 + sum(other["rank"] < value["rank"] - 1e-9 for other in places) for value in places]  # equal ranks share one
    for i, value in enumerate(places):  # the places a line could hold: those of every line it is not told apart from
        alike = [held[j] for j, other in enumerate(places) if j == i or not separated(*((value, other) if i < j else (other, value)))]
        value["places"] = [min(alike), max(alike)]
    return [(key, public(value)) for key, value in order]


def separated(better: dict, worse: dict, alpha: float = 0.05) -> bool:
    """Is the line above told apart from the line below: a paired Wilcoxon signed-rank test on their ranks case by case
    (``case_ranks``), two-sided at ``alpha`` (one-sided at half of it), finds the line above better. Else the two are
    tied, and their order is noise at this number of cases."""
    ours, theirs = better.get("case_ranks", {}), worse.get("case_ranks", {})
    gain = np.round([theirs[c] - ours[c] for c in ours], 9)  # a mean of ranks is no exact number: equal gains stay equal
    return bool(np.any(gain != 0) and stats.wilcoxon(gain, alternative="greater").pvalue < alpha / 2)


def challenge_case(info: dict, row: dict) -> dict:
    """A case's metrics as MDL-UzL/L2R evaluation computes them. DSC and HD95 over the task's labels: a label absent
    from the fixed or the unwarped moving map is left out, one the warp emptied counts 0 and an infinite distance;
    HD95 in voxels (the organizers' code gives the surface distances a unit spacing). TRE alone is read otherwise: the
    field at a landmark linearly, as ITK reads it, where their code takes a cubic B-spline."""
    rule = info["challenge_measures"]
    out = {"TRE": row.get("tre", np.nan), "SDlogJ": row.get("sdlogj_mask" if rule["sdlogj_in_mask"] else "sdlogj", np.nan)}
    if rule["labels"] and "per_label" in row:
        spacing = row["spacing"]
        assert max(spacing) - min(spacing) < 1e-4, "HD95 in voxels is undefined on an anisotropic grid"
        present = [k for k in rule["labels"] if k in row["labels"]]
        out["DSC"] = float(np.mean([row["per_label"].get(str(k), [0.0])[0] for k in present]))
        distances = [row["per_label"].get(str(k), [0, None])[1] for k in present]  # None: the warp emptied the label
        out["HD95"] = float(np.mean([np.inf if d is None else d / spacing[0] for d in distances]))
    return out


def challenge_measures(dataset: str, method: str, rows: dict[str, dict]) -> dict:
    """{metric: {mean, std}} the board's way: std with the board's degrees of freedom. A metric a note says is no result of this method is left out, as on its line."""
    info, without = descriptor(dataset), left_out(method, dataset)
    cases = [challenge_case(info, rows[c]) for c in info["cases"] if c in rows and "error" not in rows[c]]
    out = {}
    for metric, ours in (("DSC", "dice"), ("HD95", "hd95"), ("TRE", "tre"), ("SDlogJ", "sdlogj")):
        values = np.array([c[metric] for c in cases if metric in c and ours not in without], dtype=float)
        if len(values) and np.isfinite(values).any():
            with np.errstate(invalid="ignore"):  # an emptied label's infinite HD95 makes the std undefined, as theirs
                out[metric] = {"mean": float(values.mean()), "std": float(values.std(ddof=info["challenge_measures"]["std_ddof"]))}
    return out


def parity(dataset: str, tolerance: float = 1e-4) -> bool:
    """The zero field against the organizers' zero-displacement submission (datasets/<name>/challenge_zero.json), case
    by case: the proof that the pairs, the ground truth and the scorer are theirs."""
    info, zero = descriptor(dataset), reference(dataset)
    theirs = json.loads((folder(dataset) / "challenge_zero.json").read_text())["cases"]
    passed = len(zero) == len(info["cases"])
    for metric in ("DSC", "TRE", "SDlogJ"):  # the file's metrics computed as theirs (KonfAI's HD95 is not: PROTOCOL.md)
        pairs = [(challenge_case(info, zero[c]).get(metric), theirs[c][metric]) for c in info["cases"]
                 if c in zero and metric in theirs.get(c, {})]
        if not pairs:
            continue
        gap = max(abs(a - b) if a is not None else float("inf") for a, b in pairs)
        passed &= gap < tolerance
        print(f"{dataset:20s} {metric:7s} {len(pairs):3d} cases  ours {np.mean([a for a, _ in pairs]):.5f}  "
              f"theirs {np.mean([b for _, b in pairs]):.5f}  max |difference| {gap:.1e}  {'PASS' if gap < tolerance else 'FAIL'}")
    return passed


def marked(key: tuple[str, str], value: dict) -> dict:
    """A line with its ``restriction``, ranked or not: its method's (corpus.restriction), or that nothing says its license, its
    app.json not read. None for the zero field and for a result scored from elsewhere."""
    from ..run import described, method_info
    method = key[0].split(" ")[0]  # the app behind a line of settings (run.settings)
    if described(method):
        why = restriction(method_info(method))
    else:
        why = None if method == "identity" or key[1] == "submitted" else "its license is not known here: its app.json could not be read"
    return {**value, "restriction": why} if why else value


def board(dataset: str, protocol: str | None = None) -> list[tuple[tuple[str, str], dict]]:
    """The dataset's lines, ranked. A line whose settings were chosen for the task (``tuned`` in the app.json,
    the method's or the preset's) is never compared with lines run on defaults: it follows them, unranked. A method
    whose license, or the license of the data its weights learned from, is not an open one is ranked with the others,
    ``restriction`` saying which (corpus.restriction). The rows of a dataset a method's app.json no longer applies to (run before its scope
    was narrowed) are kept and left off the boards. A synthesis board without the source as given on every case ranks
    nothing (ranked). The board of a prompted method's ``protocol`` holds the lines of the methods given its prompts, never the others'."""
    from ..run import applies, described, method_info  # not at the top: run needs the scorer's heavy imports, a table does not
    lines = {key: line(dataset, key[0], rows, protocol=protocol) for key, rows in load(dataset, protocol=protocol).items()}
    lines = {key: value for key, value in lines.items()
             if (key[0] != "identity" and not described(key[0])) or applies(key[0], dataset)}
    tuned = {key: {**marked(key, value), "tuned": True} for key, value in lines.items() if described(key[0]) and method_info(key[0]).get("tuned")}
    rest = {k: marked(k, v) for k, v in lines.items() if k not in tuned}
    return (ranked(rest, descriptor(dataset).get("unranked", ()), task(descriptor(dataset)) == "synthesis")
            + [(k, public(v)) for k, v in sorted(tuned.items())])


def floored(lines: dict) -> bool:
    """Is the source as given, a synthesis's floor, among the lines on every case?"""
    return any(k[0] == "identity" and v["cases"] == v["of"] for k, v in lines.items())


def development_board(dataset: str, protocol: str | None = None) -> list[tuple[tuple[str, str], dict]]:
    """The dataset's lines on its development cases, ranked: the rows fidopt run --dev wrote under
    $FIDOPT_DATA/results, which $FIDOPT_RESULTS names then. No published row is on it: those are the test cases'."""
    cases = development_cases(dataset)
    if not cases:  # an empty list would mean the test cases to load() and line()
        return []
    from ..run import configured
    lines = {}
    for key, rows in load(dataset, cases, protocol).items():
        app = key[0].split(" ")[0]  # the app behind a line of settings (run.settings)
        lines[key] = marked(key, line(dataset, app, rows, cases, protocol))
        if key[1] != "submitted" and (now := configured(app).get("apps")) and any(r.get("apps") != now for r in rows.values()):  # its folder (FIDOPT_APPS) changed since
            lines[key]["changed"] = True
    return ranked(lines, descriptor(dataset).get("unranked", ()), task(descriptor(dataset)) == "synthesis")


def redone(dataset: str, cases: list[str]) -> int:
    """How many of these pairs start from an alignment redone with the ground truth (PROTOCOL.md, "Alignment")."""
    checked = dataset_file(dataset, "alignment/checked.json")
    return sum("correction" in r for case, r in (json.loads(checked.read_text()) if checked.exists() else {}).items() if case in cases)


def boards(dataset: str, dev: bool = False) -> dict[str | None, list]:
    """The dataset's board (None), then the board of each protocol prompted methods were run under on it."""
    from ..run.prompted import PROTOCOLS
    return {p: development_board(dataset, p) if dev else board(dataset, p) for p in (None, *PROTOCOLS)}


def show(dataset: str, dev: bool = False, structures: bool = False) -> None:
    """The dataset's board, a segmentation's with the Dice of its ``structures`` one by one, then the board of each
    protocol prompted methods were run under on it."""
    found = boards(dataset, dev)
    for protocol, lines in found.items():
        if lines or not (protocol or any(found.values())):
            _show(dataset, lines, dev, protocol)
        if structures and any(drawn := [v.get("structures", {}) for _, v in lines]):
            print("\n  Dice of each structure, a column a line above, in their order")
            for name in dict.fromkeys(n for each in drawn for n in each):
                print(f"  {name:28s}" + "".join(f"{each[name][0]:9.3f}" if name in each else f"{'-':>9s}" for each in drawn))


def _show(dataset: str, lines: list, dev: bool, protocol: str | None) -> None:
    info = descriptor(dataset)
    if not lines:  # a header with nothing under it says nothing
        print(f"\n{dataset}: no {'development ' if dev else ''}rows yet: fidopt run <method> {dataset}{' --dev' if dev else ''}")
        return
    shown = METRICS | SHOWN
    columns = [m for m in shown if any(m in v for _, v in lines)]
    unit = info.get("unit", "mm")
    cases = development_cases(dataset) if dev else info["cases"]
    print(f"\n{dataset}: {info['title']} ({len(cases)} {'development' if dev else 'test'} cases"
          + (f", {extra} of them added on this machine" if dev and (extra := len(development_cases(dataset)) - len(info.get("development", []))) else "")
          + ("" if info.get("alignment", "provider") == "provider" else "; aligned by the corpus" + (f", {n} from the truth" if (n := redone(dataset, cases)) else ""))
          + (f"; from prompts, {protocol}" if protocol else "") + ")")
    w, wm = (max([len(header), *(len(key[i]) for key, _ in lines)]) + 2 for i, header in enumerate(("method", "machine")))
    names = {m: shown[m][0].replace("mm", unit) for m in columns}
    width = {m: max(10, len(name) + 2) for m, name in names.items()}  # a long name keeps its space from the one before
    folding = any("folds" in v for _, v in lines)  # a registration's: a segmentation or a synthesis has none
    print(f"{'method':{w}s}{'machine':{wm}s}{'cases':>7s}{'failed':>7s}{'rank':>6s}"
          + "".join(f"{names[m]:>{width[m]}s}" for m in columns) + (f"{'folds %':>9s}" if folding else "") + f"{'seconds':>9s}{'RAM GB':>8s}{'GPU GB':>8s}")
    for (method, machine), v in lines:
        cells = "".join(f"{v[m]:{width[m]}.4f}" if m in v else f"{'':>{width[m]}s}" for m in columns)
        rank = f"{v['rank']:6.1f}" if "rank" in v else f"{'<zero' if v.get('below_zero') else '':>6s}"
        rank += "=" if v.get("tied") else " "  # not told apart from the line above
        folds = "" if not folding else f"{100 * v['folds']:9.3f}" if "folds" in v else f"{'':>9s}"
        seconds = f"{v['seconds']:9.0f}" if "seconds" in v else f"{'':>9s}"
        memory = "".join(f"{v[k] / 1024:8.1f}" if v.get(k) else f"{'':>8s}" for k in ("ram_mb", "vram_mb"))
        print(f"{method:{w}s}{machine:{wm}s}{v['cases']:>4d}/{v['of']:<2d}{v['failed']:>7d}{rank}{cells}{folds}{seconds}{memory}")
    if any(m == "identity" for (m, _), _ in lines):
        print("  identity: " + ("the source image as given, the floor a synthesis has to beat" if task(info) == "synthesis"
                                else "no registration, the zero field, the reference and not ranked"))
    if any("rank" in v for _, v in lines):
        print("  rank: the mean of a method's ranks on each measure ranked; the site shows the places it gives")
    if any(v.get("tied") for _, v in lines):
        print("  =: tied with the line above, which the test does not find better")
    for (method, _), v in lines:
        if v.get("coverage", [0, 0])[0] < v.get("coverage", [0, 0])[1]:
            print(f"  {method}: scored on the {v['coverage'][0]} of {v['coverage'][1]} structures it writes (--structures: one by one)")
        if v.get("restriction"):
            print(f"  {method}: not open to every use: {v['restriction']}")
        if v.get("changed"):
            print(f"  {method}: its app is not the one these rows are of: run it again")
    if any(v.get("below_zero") for _, v in lines):
        main = next(m for m in MAIN if m in columns and m not in info.get("unranked", ()))
        print(f"  <zero: no better than identity on {METRICS[main][0].replace('mm', unit)}: shown, not ranked")
    if any("rank" not in v and not v.get("below_zero") and m != "identity" for (m, _), v in lines):
        print("  no rank: a case missing or every case failed, another machine's run of it ranked, settings chosen for the task, or not the structures of the lines ranked")
    if any(machine == "submitted" for (_, machine), _ in lines):
        print("  submitted: results computed elsewhere, scored by fidopt score")
    if "seg_dice" in columns:
        print("  Anatomy: segmented on the synthetic and on the real image, then compared; shown, not ranked")
    if "sdlogj" in columns:
        print("  SDlogJ: the spread of the log of the field's Jacobian, lower is smoother")
    if lines and task(info) == "synthesis" and not floored(dict(lines)):
        print(f"  nothing is ranked until identity, the source as given, has run on every case: fidopt run identity {dataset}"
              + (" --dev" if dev else ""))
    for method in sorted({m for (m, _), _ in lines}):
        for note in notes(method.split(" ")[0], dataset):  # a line of settings is its app's (run.settings)
            print(f"  note, {method}" + (f", {note['case']}" if "case" in note else "") + f": {note['note']}")


def entered(name: str, research: bool = False) -> list[str]:
    """The datasets of a track its board ranks on. The official board: those whose license admits them to a public
    leaderboard, the others shown with their results; the research board: every one, whatever its license."""
    return [d for d in tracks()[name]["datasets"] if research or admitted(d)]


def track(name: str, research: bool = False) -> list[tuple[str, dict]]:
    """[(method, {rank, ranks: {dataset: place}, restriction})]: the methods ranked on every entered dataset of the track first,
    by their mean place over them (equal lines share the higher place), as the site computes it; then the others, those
    ranked on the most datasets first, then by their mean place on those."""
    datasets, restricted = entered(name, research), {}
    ranks: dict[str, dict[str, float]] = {}
    for dataset in datasets:
        lines = [(method, v) for (method, _), v in board(dataset) if "rank" in v]
        restricted |= {method: {"restriction": v["restriction"]} for method, v in lines if "restriction" in v}
        places = [(method, v["rank"]) for method, v in lines]
        for method, rank in places:
            ranks.setdefault(method, {})[dataset] = 1 + sum(other < rank - 1e-9 for _, other in places)
    lines = [(m, {"ranks": r, **restricted.get(m, {}), **({"rank": float(np.mean(list(r.values())))} if len(r) == len(datasets) else {})})
             for m, r in ranks.items()]
    return sorted(lines, key=lambda item: (item[1].get("rank", float("inf")), -len(item[1]["ranks"]), np.mean(list(item[1]["ranks"].values())), item[0]))


def show_track(name: str, research: bool = False) -> None:
    info, datasets = tracks()[name], entered(name, research)
    print(f"\n{name}: {info['title']}, {'research' if research else 'official'} board (place on each dataset, mean place over the {len(datasets)})")
    lines = track(name, research)
    w = max([len("method"), *(len(method) for method, _ in lines)]) + 2
    print(f"{'method':{w}s}{'rank':>6s}" + "".join(f"{d[:14]:>16s}" for d in datasets))
    for method, v in lines:
        print(f"{method:{w}s}" + (f"{v['rank']:6.2f}" if "rank" in v else f"{'':>6s}")
              + "".join(f"{v['ranks'][d]:16.1f}" if d in v["ranks"] else f"{'-':>16s}" for d in datasets))
    for method, v in lines:
        if "restriction" in v:
            print(f"  {method}: {v['restriction']}")
    if apart := [d for d in info["datasets"] if d not in datasets]:
        print(f"  shown, ranked on the research board only (license): {', '.join(apart)}")
    if research and (restricted := [d for d in datasets if not admitted(d)]):
        print("  on the research board only: "
              + ", ".join(f"{d} ({restriction(descriptor(d)) or 'not accepted yet'})" for d in restricted))
