"""Hold a port to what it ports, case by case: ``fidopt compare REFERENCE CANDIDATE --on DATASET [CASE ...]``.

REFERENCE is what the candidate must reproduce: the authors' tool through its private adapter (a method whose
method.json says ``"adapter": true``), or an app that wraps it. CANDIDATE is the port
(``konfai_segmentation@MONAI_WholeBody``, run from FIDOPT_APPS while it is not published). Both run
each case through the method contract, and their outputs are compared as the methods wrote them, before the
benchmark matches or scores anything:

- a label map, voxel by voxel in the method's own ids: the share of voxels apart, the share of those on a boundary
  of the reference's map, and the Dice of every label either writes, the worst named;
- a synthetic image: the mean and the largest absolute difference, and the L2 distance relative to the reference's;
- a displacement field: the mean, the 99th percentile and the largest distance between the two vectors, in mm.

The candidate matches when the measure the verdict reads (``LIMIT``: the share apart, the relative L2, the 99th
percentile) is within ``--tolerance``, and, for a label map, when every structure over ``LARGE`` voxels keeps a Dice of
``DICE_LARGE`` at least: a share apart can be small while one structure is lost or swapped. With ``--repeat`` the reference runs twice and the limit is the larger of the
tolerance and twice the reference's distance to itself: a tool that does not repeat itself is held to its own spread.

``--streaming`` runs the candidate with KonfAI made to stream every case it can (KONFAI_STREAM_WORTH_THRESHOLD=0),
then made to hold it whole: the two must write the same values, and the log says whether the case streamed. A whole
run that does not fit on the GPU is reported, not failed: fitting where the whole volume does not is what streaming
is for.

``--candidate-args`` gives the candidate konfai-apps infer's own options, to hold it to the reference at one
setting: ``"--tta 8"`` against a reference whose authors mirror the case eight times (a variant of the method that
does), ``"--ensemble 1"`` against one fold.

``--keep DIR`` keeps every output (``DIR/<case>/<run>.npz``, compressed, a label map in the smallest integer type that
holds it) and ``--reference-from DIR`` takes the reference's from there instead of running it again, so a port is
iterated without rerunning its reference; ``--reference-only`` runs the reference alone and keeps it.

``--instances`` reads label maps as instance maps (one id per cell, in no set order): each of the candidate's
instances takes the id of the reference's instance it overlaps most before voxels are counted apart.

Two label maps that are both empty compare nothing: n/a, and a run where every case is n/a is not OK.

``--edge RUNNER`` runs the candidate once more on KonfAI Edge: RUNNER is ``konfai-edge-apps`` (or its path), given
``--backend`` when asked, and a copy of the app that carries its portable program, compiled by
``konfai.portable.compile_prediction`` in FIDOPT_PORTABLE_PYTHON (a Python whose KonfAI has it). Its output is held
to the candidate's, under the same tolerance. The program is compiled at the candidate's ``--set`` settings; a compile
the compiler refuses is reported as the Edge level's failure, and the other levels still run.

Every run's time and memory are reported. The verdict ends with OK or FAILED; ``--out`` writes every number as JSON.
"""
import contextlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import yaml

from . import store
from .corpus import Case, cases
from .run import app, method_info, register, segment, synthesize

LARGE = 1000  # voxels: a structure this large whose Dice drops is a stage that differs, not arithmetic at a boundary
DICE_LARGE = 0.98  # the least Dice a structure over LARGE voxels may keep, beside the share apart
LIMIT = {"segmentation": "apart", "synthesis": "relative_l2", "registration": "p99_mm"}
DEFAULT_TOLERANCE = {"segmentation": 1e-3, "synthesis": 1e-3, "registration": 0.1}


@contextlib.contextmanager
def _environment(more: dict[str, str]):
    """``more`` in the environment the method's run.sh inherits, for one run."""
    saved = {k: os.environ.get(k) for k in more}
    os.environ.update(more)
    try:
        yield
    finally:
        for k, v in saved.items():
            os.environ.pop(k) if v is None else os.environ.__setitem__(k, v)


def output(method: str, case: Case, work: Path, gpu: str, timeout: float, more: dict[str, str] | None = None) -> tuple[dict, np.ndarray | None, str]:
    """The method's output on the case as it wrote it (a label map in its own ids), what the run cost, and its log."""
    kind = method_info(method).get("task", "registration")
    work.mkdir(parents=True)
    with _environment(more or {}):
        if kind == "segmentation":
            cost, image = segment(method, case, work, gpu, timeout, own=True)
            if image is not None:
                image = sitk.ReadImage(str(work / "SEG_own.nii.gz"))  # the method's own ids, before the dataset's
        else:
            cost, image = (synthesize if kind == "synthesis" else register)(method, case, work, gpu, timeout)
    log = work.parent / f"{work.name}.log"
    return cost, None if image is None else sitk.GetArrayFromImage(image), log.read_text(errors="replace") if log.exists() else ""


def boundary(labels: np.ndarray) -> np.ndarray:
    """The voxels of a label map with a face neighbour of another label."""
    edge = np.zeros(labels.shape, bool)
    for axis in range(labels.ndim):
        a, e = np.swapaxes(labels, 0, axis), np.swapaxes(edge, 0, axis)  # views: e writes into edge
        step = a[1:] != a[:-1]
        e[1:] |= step
        e[:-1] |= step
    return edge


def difference(kind: str, reference: np.ndarray, candidate: np.ndarray) -> dict:
    """How far the candidate's output is from the reference's, by the measures of the task."""
    if reference.shape != candidate.shape:
        return {"error": f"shapes differ: {reference.shape} and {candidate.shape}"}
    if kind == "segmentation":
        a, b = reference.astype(np.int64).ravel(), candidate.astype(np.int64).ravel()
        if not a.any() and not b.any():
            return {"empty": "both maps are empty: nothing to compare"}
        apart = a != b
        n = int(max(a.max(), b.max())) + 1
        both = np.bincount(a[~apart], minlength=n)
        sizes = np.bincount(a, minlength=n), np.bincount(b, minlength=n)
        dice = {int(l): float(2 * both[l] / (sizes[0][l] + sizes[1][l])) for l in range(1, n) if sizes[0][l] + sizes[1][l]}
        worst = sorted(dice.items(), key=lambda x: x[1])[:5]
        large = sorted(((l, d) for l, d in dice.items() if max(sizes[0][l], sizes[1][l]) >= LARGE), key=lambda x: x[1])
        return {"apart": float(apart.mean()), "voxels_apart": int(apart.sum()),
                "on_boundary": float(boundary(reference)[apart.reshape(reference.shape)].mean()) if apart.any() else 1.0,
                "dice_min": worst[0][1] if worst else 1.0, "dice_min_large": large[0][1] if large else 1.0,
                "dice_worst": {l: {"dice": d, "reference_voxels": int(sizes[0][l]), "candidate_voxels": int(sizes[1][l])}
                               for l, d in worst + large[:3]}}
    if kind == "synthesis":
        d = (candidate.astype(np.float64) - reference.astype(np.float64)).ravel()
        return {"mae": float(np.abs(d).mean()), "max": float(np.abs(d).max()),
                "relative_l2": float(np.linalg.norm(d) / (np.linalg.norm(reference.astype(np.float64)) or 1.0))}
    d = np.linalg.norm(candidate.astype(np.float64) - reference.astype(np.float64), axis=-1).ravel()
    return {"mean_mm": float(d.mean()), "p99_mm": float(np.percentile(d, 99)), "max_mm": float(d.max())}


def smallest(values: np.ndarray) -> np.ndarray:
    """An integer map in the smallest integer type that holds its values (a label map read as int32 or int64 is mostly
    uint8); anything else as it is."""
    if values.size == 0 or values.dtype.kind not in "iub":
        return values
    return values.astype(np.result_type(np.min_scalar_type(int(values.min())), np.min_scalar_type(int(values.max()))))


def matched(reference: np.ndarray, candidate: np.ndarray) -> np.ndarray:
    """The candidate's instance map with each instance renumbered as the reference's instance it overlaps most (the
    largest overlaps first, each reference id taken once); an instance matching none takes an id past the reference's."""
    a, b = reference.astype(np.int64).ravel(), candidate.astype(np.int64).ravel()
    both = (a > 0) & (b > 0)
    pairs, counts = np.unique(np.stack([b[both], a[both]]), axis=1, return_counts=True)
    lookup, taken = {0: 0}, set()
    for i in np.argsort(-counts, kind="stable"):
        own, theirs = int(pairs[0, i]), int(pairs[1, i])
        if own not in lookup and theirs not in taken:
            lookup[own] = theirs
            taken.add(theirs)
    ids, inverse = np.unique(b, return_inverse=True)
    spare = iter(range(int(a.max(initial=0)) + 1, int(a.max(initial=0)) + 2 + len(ids)))
    return np.array([lookup[int(i)] if int(i) in lookup else next(spare) for i in ids])[inverse].reshape(candidate.shape)


# Run in FIDOPT_PORTABLE_PYTHON, whose wrapper sets its own PYTHONPATH: the caller's is appended (after KonfAI's) so that
# an app importing its own requirements shows the compiler's refusal, not an import error; a refusal lists the stages
# the compiler has no op for.
COMPILE = """
import os, sys, traceback, yaml
sys.path += [p for p in os.environ.get("FIDOPT_CALLER_PYTHONPATH", "").split(os.pathsep) if p]
from konfai import portable
try:
    extension = os.environ.get("FIDOPT_EXTENSION")  # only then: a KonfAI without extensions takes no such key
    portable.compile_prediction("Prediction.yml", models=sys.argv[1:], output="prediction.json",
                                **({"extension": extension} if extension else {}))
except Exception:
    traceback.print_exc()
    try:
        known = set(portable.OP_MAP) | set(portable.PROGRAM_TRANSFORMS)
        def stages(node):
            if isinstance(node, dict):
                for key, value in node.items():
                    if str(key).endswith("transforms") and value:
                        yield from (n for n, _ in portable.chain_items(value) if portable.base_name(n) not in known
                                    and not portable.records_only(n) and not portable.is_save(n))
                    else:
                        yield from stages(value)
            elif isinstance(node, list):
                for value in node:
                    yield from stages(value)
        outside = sorted(set(stages(yaml.safe_load(open("Prediction.yml")))))
        if outside:
            print("stages outside OP_MAP: " + ", ".join(outside), file=sys.stderr)
    except Exception:
        pass
    sys.exit(1)
"""


def compile_app(source: Path, copy: Path, images: list[Path], settings: list[str] = ()) -> subprocess.CompletedProcess:
    """A copy of the app at ``source`` that carries its portable program, prediction.json and its onnx, compiled by
    ``konfai.portable.compile_prediction`` in FIDOPT_PORTABLE_PYTHON from its Prediction.yml and the weights app.json
    names. The compiler builds the workflow, so the case's images are staged as the inputs konfai-apps stages
    (``Dataset/P000/Volume_0``...), then taken away; it writes the config's defaults back, hence the copy.
    FIDOPT_EDGE_MEMORY_BUDGET gives the program the machine's memory budget (KonfAI Edge's default is 4 GiB);
    ``settings`` are konfai-apps' ``--set`` lines, written into the copy's Prediction.yml so that the program is the
    setting the candidate runs at (a dotted path from ``Predictor``, or a bare key of the model). A WebAssembly module at
    the app's root is its extension of KonfAI Edge (``konfai-apps bundle --extension`` puts it there): the classes of the
    app's own compile to the steps it runs."""
    python = os.environ.get("FIDOPT_PORTABLE_PYTHON")
    if not python:
        raise SystemExit("compiling an app needs FIDOPT_PORTABLE_PYTHON, a Python whose KonfAI has konfai.portable")
    manifest = json.loads((source / "app.json").read_text())
    weights = {(source / m).resolve() for m in manifest.get("models", [])}  # linked, not copied: hundreds of MB each
    shutil.copytree(source, copy, ignore=shutil.ignore_patterns("__pycache__"),
                    copy_function=lambda s, d: os.symlink(Path(s).resolve(), d) if Path(s).resolve() in weights else shutil.copy2(s, d))
    staged = copy / "Dataset" / "P000"
    staged.mkdir(parents=True)
    first = sitk.ReadImage(str(images[0]))
    for i, entry in enumerate(list(manifest.get("inputs", {}).values()) or images):
        if i < len(images):
            sitk.WriteImage(sitk.ReadImage(str(images[i])), str(staged / f"Volume_{i}.mha"))
        else:  # an input the caller leaves out: what konfai-apps puts in its place (app.json's "default", ones unless zeros)
            constant = sitk.Image(first.GetSize(), sitk.sitkUInt8) + int(entry.get("default", "ones") != "zeros")
            constant.CopyInformation(first)
            sitk.WriteImage(constant, str(staged / f"Volume_{i}.mha"))
    budget = os.environ.get("FIDOPT_EDGE_MEMORY_BUDGET")  # the machine's budget ("12G"), not the method's: the copy's only
    if budget or settings:
        config = yaml.safe_load((copy / "Prediction.yml").read_text())
        if budget:
            config["Predictor"]["Dataset"]["memory_budget"] = budget
        for line in settings:
            path, value = line.split("=", 1)
            keys = path.split(".")
            if len(keys) == 1:  # a bare key is the model's, as konfai-apps reads it
                model = config["Predictor"]["Model"]
                keys = ["Predictor", "Model", next(k for k in model if k != "classpath"), path]
            node = config
            for k in keys[:-1]:
                node = node.setdefault(k, {})
            node[keys[-1]] = yaml.safe_load(value)
        (copy / "Prediction.yml").write_text(yaml.safe_dump(config, sort_keys=False))
    models = manifest.get("models", [])
    extension = next(iter(sorted(copy.resolve().glob("*.wasm"))), None)  # the compiler runs in the copy
    compiled = subprocess.run([python, "-c", COMPILE, *models], cwd=copy, capture_output=True, text=True,
                              env={**os.environ, "FIDOPT_CALLER_PYTHONPATH": os.environ.get("PYTHONPATH", ""),
                                   "FIDOPT_EXTENSION": str(extension or "")})
    shutil.rmtree(copy / "Dataset")
    # The apps this one needs (app.json "needs", konfai-apps' chaining): siblings of the source, compiled beside the copy,
    # where KonfAI Edge runs them first on as many of the inputs as each declares; one already compiled there is kept.
    for needed in manifest.get("needs", {}).values():
        if compiled.returncode or (copy.parent / needed / "prediction.json").exists():
            continue
        shutil.rmtree(copy.parent / needed, ignore_errors=True)
        declared = max(len(json.loads((source.parent / needed / "app.json").read_text()).get("inputs", {})), 1)
        compiled = compile_app(source.parent / needed, copy.parent / needed, images[:declared])
        if compiled.returncode:
            compiled.stderr += f"\n(in '{needed}', which this app needs)"
    return compiled


def refusal(stderr: str) -> str:
    """What a failed compile says: KonfAI's error and its advice, the lines after the traceback's last exception."""
    lines = [line.strip() for line in stderr.splitlines() if line.strip()]
    if not lines:
        return "compile failed"
    last = max((i for i, line in enumerate(lines) if "Error" in line.split(":")[0]), default=len(lines) - 1)
    said = " ".join([lines[last].split(":", 1)[-1].strip(), *lines[last + 1:]]).strip()[-400:] or "compile failed"
    if lines[last].startswith(("ModuleNotFoundError", "ImportError")):  # the app's own code, not KonfAI's verdict
        return f"the compiler's Python (FIDOPT_PORTABLE_PYTHON, with the caller's PYTHONPATH after its own) cannot import the app's code: {said}"
    return said


def compile_edge(candidate: str, folder: Path, case: Case, settings: list[str]) -> str | None:
    """The candidate (from FIDOPT_APPS) compiled for KonfAI Edge on the case into ``folder``, a folder of apps; None,
    or why the compiler refused it."""
    name = app(candidate)[0].split(":")[-1]
    source = Path(os.environ.get("FIDOPT_APPS", "")) / name
    if not (source / "app.json").exists():
        raise SystemExit(f"--edge compiles a local app: {source} holds no app.json (FIDOPT_APPS names the folder of apps)")
    paths = [case.fixed, case.moving] if method_info(candidate).get("task") == "registration" else [case.image]
    images = [store.nifti(path, folder / "given") for path in paths]
    compiled = compile_app(source, folder / name, images, settings)
    return f"does not compile for KonfAI Edge: {refusal(compiled.stderr)}" if compiled.returncode else None


def settings_of(arguments: str) -> list[str]:
    """The ``--set`` lines of konfai-apps arguments ("--set a=1 --set=b=2")."""
    words, out = arguments.split(), []
    for i, word in enumerate(words):
        if word == "--set" and i + 1 < len(words):
            out.append(words[i + 1])
        elif word.startswith("--set="):
            out.append(word[len("--set="):])
    return out


def compare(reference: str, candidate: str, dataset: str, names: list[str] | None, gpu: str = "0", tolerance: float | None = None,
            repeat: bool = False, streaming: bool = False, edge: str = "", backend: str = "", timeout: float = 3600,
            out: Path | None = None, candidate_args: str = "", keep: Path | None = None, reference_from: Path | None = None,
            instances: bool = False, reference_only: bool = False) -> bool:
    if reference_only and not keep:
        raise SystemExit("--reference-only keeps the reference's outputs: give --keep DIR")
    kind = method_info(candidate).get("task", "registration")
    if method_info(reference).get("task", "registration") != kind:
        raise SystemExit(f"{reference} and {candidate} are not of one task")
    tolerance, key = DEFAULT_TOLERANCE[kind] if tolerance is None else tolerance, LIMIT[kind]
    report, passed = {"reference": reference, "candidate": candidate, "dataset": dataset, "task": kind, "tolerance": tolerance,
                      "measure": key, "cases": {}}, True
    compared = False  # whether any case held the candidate to the reference (two empty maps hold nothing)
    with tempfile.TemporaryDirectory(dir=os.environ.get("FIDOPT_WORK")) as tmp:
        tmp = Path(tmp)
        selected = cases(dataset, names)
        edge_apps = tmp / "edge-apps"
        edge_refused = compile_edge(candidate, edge_apps, selected[0], settings_of(candidate_args)) if edge and not reference_only else None
        if edge_refused:
            report["edge"] = edge_refused
            print(f"Edge: {edge_refused}", flush=True)
        for case in selected:
            row, folder = {}, tmp / case.name.replace("/", "_")
            outputs = {}
            stored = (reference_from / case.name.replace("/", "_")) if reference_from else None
            runs = {}
            for label in ("reference", "reference again") if repeat else ("reference",):
                kept = next((p for p in (stored / f"{label.replace(' ', '_')}{x}" for x in (".npz", ".npy")) if p.exists()), None) if stored else None
                if kept:  # a reference kept by an earlier --keep
                    outputs[label] = np.load(kept)["values"] if kept.suffix == ".npz" else np.load(kept)
                    row[label] = {"from": str(stored)}
                else:
                    if stored:  # said, or a spread would silently mix a kept run with a new one
                        print(f"{case.name}: {stored} keeps no {label}: it runs now", flush=True)
                    runs[label] = (reference, {})
            given = {"FIDOPT_APP_RUNNER_ARGS": candidate_args}  # konfai-apps infer's own options (--tta 8, --ensemble 1)
            if not reference_only:
                runs["candidate"] = (candidate, {**given, "KONFAI_STREAM_WORTH_THRESHOLD": "0"} if streaming else given)
            if streaming and not reference_only:
                runs["candidate whole"] = (candidate, {**given, "KONFAI_STREAM_WORTH_THRESHOLD": "1e30"})
            if edge and not edge_refused and not reference_only:
                runs["candidate on edge"] = (candidate, {"FIDOPT_APPS": str(edge_apps), "FIDOPT_APP_RUNNER": edge,
                                                         "FIDOPT_APP_RUNNER_ARGS": f"{candidate_args} --backend {backend}" if backend else candidate_args})
            for label, (method, more) in runs.items():
                cost, values, log = output(method, case, folder / label.replace(" ", "_"), gpu, timeout, more)
                row[label] = {k: cost[k] for k in ("seconds", "ram_mb", "vram_mb", "error") if k in cost}
                if label == "candidate" and streaming:  # KonfAI says once why a case is held whole, or a stage materialises it
                    held = re.search(r"takes the whole-volume path: (.+?)(?: Reported once|$)|((?:\S+ )?(?:is materialized whole|cannot be read as a region).*)$", log, re.M)
                    row[label]["streamed"] = held is None
                    if held:
                        row[label]["held whole because"] = (held.group(1) or held.group(2)).strip()[:300]
                if values is not None:
                    outputs[label] = values
                    if keep:
                        (keep / case.name.replace("/", "_")).mkdir(parents=True, exist_ok=True)
                        np.savez_compressed(keep / case.name.replace("/", "_") / f"{label.replace(' ', '_')}.npz", values=smallest(values))
            limit, dice_floor = tolerance, 1.0
            if "reference again" in outputs and "reference" in outputs:
                row["reference spread"] = difference(kind, outputs["reference"], outputs["reference again"])
                limit = max(tolerance, 2 * row["reference spread"].get(key, 0.0))
                dice_floor = row["reference spread"].get("dice_min_large", 1.0) - 0.01  # a tool that moves its own structures
            checks = [] if reference_only else [("candidate", "reference", limit)]
            if streaming and not reference_only:
                checks.append(("candidate whole", "candidate", 0.0))
            if edge and not edge_refused and not reference_only:
                checks.append(("candidate on edge", "candidate", tolerance))
            for this, against, bound in checks:
                if this not in outputs or against not in outputs:
                    whole_did_not_fit = this == "candidate whole" and against in outputs
                    row[f"{this} vs {against}"] = {"error": f"no output from {this if this not in outputs else against}"}
                    passed &= whole_did_not_fit
                    continue
                given = matched(outputs[against], outputs[this]) if instances and kind == "segmentation" else outputs[this]
                d = difference(kind, outputs[against], given)
                if "empty" in d:  # n/a: neither passes nor fails
                    d["matches"] = None
                    row[f"{this} vs {against}"] = d
                    continue
                compared |= this == "candidate"
                d["matches"] = "error" not in d and d[key] <= bound and d.get("dice_min_large", 1.0) >= min(DICE_LARGE, dice_floor)
                d["limit"] = bound
                row[f"{this} vs {against}"] = d
                passed &= d["matches"]
            report["cases"][case.name] = row
            print(f"{case.name}: " + "; ".join(f"{k} {_short(v, key)}" for k, v in row.items()), flush=True)
    passed &= not edge_refused
    verdict = "OK" if passed and (compared or reference_only) else "FAILED" if not passed else "n/a: every case's maps are empty, choose cases with structures"
    report["matches"] = verdict == "OK"
    if out:
        out.write_text(json.dumps(report, indent=1))
    print(f"reference kept in {keep}" if reference_only else verdict)
    return verdict == "OK"


def _short(value: dict, key: str) -> str:
    if "empty" in value:
        return f"n/a ({value['empty']})"
    if "error" in value:
        return f"error: {str(value['error'])[-160:]}"
    if "matches" in value:
        if "dice_min" in value:
            def named(dice: float) -> str:
                label, w = next(((l, w) for l, w in value["dice_worst"].items() if w["dice"] == dice), (0, {"reference_voxels": 0, "candidate_voxels": 0}))
                return f"{dice:.4f} (label {label}: {w['reference_voxels']} and {w['candidate_voxels']} voxels)"
            large = (f"of a structure over {LARGE} voxels {named(value['dice_min_large'])}, at least {DICE_LARGE}"
                     if any(max(w["reference_voxels"], w["candidate_voxels"]) >= LARGE for w in value["dice_worst"].values())
                     else f"no structure over {LARGE} voxels")
            extra = f", {value['on_boundary']:.0%} of it on boundaries; worst Dice {named(value['dice_min'])}, {large}"
        else:
            extra = ""
        return f"{key} {value[key]:.3g} (limit {value['limit']:.3g}{extra}){'' if value['matches'] else '  <- differs'}"
    if key in value:
        return f"{key} {value[key]:.3g}"
    return ", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in value.items())
