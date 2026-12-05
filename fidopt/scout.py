"""KonfAI Scout on a method's outputs: a visual inspection beside the rows, never in them.

    fidopt run METHOD DATASET --scout anthropic:claude-opus-5-5 --scout-allow-cloud
    fidopt tune TRIES.json --family NAME --scout openai --scout-base-url http://localhost:11434/v1

After the rows are scored, while the outputs are still on disk, each case goes to Scout by its roles. Its truth goes
with it only for a development case: one of its dataset's development pairs (``tune.pairs_of``), or any case read from
$FIDOPT_DEV, never one of the dataset's test cases. A test case is inspected on its images and the method's output
alone. A development case hands Scout its row's scores as the prior evaluation, a test case none; Scout judges blind
(its default), the model told neither the case's name, nor the method, nor those scores. Each report lands under
``results/<machine>/<method>/<dataset>.scout/<case>/`` (report.json, report.md, the evidence) with ``counts.json``,
its export at the ``counts`` level (the verdict, and the observations counted by kind, defect and severity): of a test
case's inspection, the only part that may leave this machine. The rows and the published scores are untouched, and
``fidopt publish`` never sends a report.
"""
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from .corpus import Case, descriptor, results, root, task
from .evaluation import _landmarks
from .tune import pairs_of


def config(provider: str, allow_cloud: bool, max_calls: int = 40, base_url: str | None = None):
    """The ScoutConfig of the CLI flags, ``provider`` being NAME or NAME:MODEL; made before anything runs, so that a
    missing Scout stops the run at once."""
    try:
        from konfai_scout import Budget, ScoutConfig, export  # noqa: F401 - a Scout without its exports is too old
    except ImportError as error:
        raise SystemExit(f"--scout needs KonfAI Scout, which is not on PyPI: pip install -e '.[scout]' ({error})") from error
    name, _, model = provider.partition(":")
    return ScoutConfig(provider=name, model=model or None, base_url=base_url, allow_cloud_images=allow_cloud,
                       budget=Budget(max_tool_calls=max_calls))


def developing(case: Case) -> bool:
    """Whether Scout may see the case's truth: a development case, never one of its dataset's test cases."""
    info, dev = descriptor(case.dataset), os.environ.get("FIDOPT_DEV")
    if case.name in info.get("cases", []):
        return False
    if dev and root().resolve() == Path(dev).resolve():
        return True
    return case.name in (pairs_of(case.dataset) if dev else info.get("development", []))


def _points(path: Path, folder: Path, name: str) -> Path:
    """The corpus's ``x,y,z`` CSV as the fiducial file KonfAI reads."""
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / f"{name}.fcsv"
    _landmarks(out, np.loadtxt(path, delimiter=",", ndmin=2))
    return out


def inputs(kind: str, case: Case, output: Path, folder: Path, truth: bool) -> dict[str, Path]:
    """The case and the method's output by Scout's roles, the stores as the corpus keeps them (Scout reads them through
    KonfAI's backends): the images and the output, and with ``truth`` the masks and what the case is scored against."""
    if kind == "registration":
        given = {"fixed": case.fixed, "moving": case.moving, "field": output}
        if truth:
            given |= {"fixed_mask": case.fixed_mask, **dict(zip(("fixed_labels", "moving_labels"), case.labels or ()))}
            for role, path in zip(("fixed_landmarks", "moving_landmarks"), case.landmarks or ()):
                given[role] = _points(path, folder, role)
    elif kind == "segmentation":
        given = {"image": case.image, "prediction": output} | ({"mask": case.mask, "truth": case.truth_labels} if truth else {})
    else:
        given = {"source": case.image, "synthetic": output} | ({"mask": case.mask, "target": case.target} if truth else {})
    return {role: path for role, path in given.items() if path}


def inspect_outputs(dataset: str, outputs: dict[Case, Path], rows: dict[str, dict], method: str, machine: str, chosen) -> Path:
    """Every case of ``outputs`` inspected by Scout (``chosen``: a ScoutConfig), a development case with its row's scores
    as the prior evaluation; the reports and their counts under ``results/<machine>/<method>/<dataset>.scout/``."""
    from konfai_scout import InspectionCase, export, inspect

    info = descriptor(dataset)
    kind = task(info)
    labels = {int(k): str(v) for k, v in info.get("truth", {}).get("labels", {}).items()}
    folder = results() / machine / method / f"{dataset}.scout"
    with tempfile.TemporaryDirectory(prefix="fidopt_scout_", dir=os.environ.get("FIDOPT_WORK")) as scratch:
        for case, output in outputs.items():
            truth = developing(case)
            prior = {k: v for k, v in rows.get(case.name, {}).items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
            given = inputs(kind, case, output, Path(scratch) / case.slug, truth)
            report = inspect(InspectionCase(kind, case.name, given, labels=labels, evaluation=prior if truth and prior else None),
                             chosen, folder / case.slug)
            counts = export(report, "counts")
            (folder / case.slug / "counts.json").write_text(json.dumps(counts, indent=1) + "\n")
            print(json.dumps({"scout": case.name, "verdict": counts["verdict"], "truth": truth}), flush=True)
    return folder
