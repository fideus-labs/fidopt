"""Whether an app is a whole KonfAI app: ``fidopt check-app CANDIDATE --on DATASET CASE``.

A method joins fidopt as a KonfAI app, and an app is more than its inference: whatever a user, Slicer, a server or a
browser asks of it must work. CANDIDATE is a method that runs as an app of the local folder FIDOPT_APPS
(``konfai_segmentation@MONAI_WholeBody_Port``); every check runs it on the case through konfai-apps, as a user would,
and reads what it wrote. Each line says ok, FAILED or n/a with why:

- **app.json**: the keys konfai-apps requires, the task, the licence, every input and output with a volume type it
  knows, the weights it names present, a segmentation's terminology;
- **configs**: Prediction.yml and Evaluation.yml present; Uncertainty.yml when the app can stack copies (several
  models or test-time copies); Config.yml when it has weights to fine-tune, unless app.json's ``"no_fine_tune"`` says
  why it cannot be (an instance method whose training needs instance labels): then Config.yml and fine-tune are n/a
  with that reason; each one accepted by ``konfai <WORKFLOW> --check`` where this KonfAI has it;
- **weights**: as safetensors, and a convert.py that fetches the published weights by their SHA-256;
- **infer**, **eval**, **uncertainty**: konfai-apps' three commands on the case, as a user chains them: one output on
  the image's grid (a label map whose labels all have a name, an image finite everywhere), its evaluation against the
  case's reference (a segmentation's truth in the app's ids; n/a when it holds none of the app's structures) with at
  least one finite score (KonfAI writes a metric with no value as null), and from the stack ``infer
  -uncertainty`` keeps, an uncertainty map finite everywhere;
- **ensemble** and **test-time copies**: one model alone (``--ensemble 1``) and the copies app.json allows (``--tta``);
- **settings**: ``konfai-apps show``, what ``--set`` tunes;
- **fine-tune**: ``konfai-apps fine-tune`` for one epoch on the case, staged as Config.yml's groups, then the new app's
  inference;
- **Edge**: the portable program compiled (``konfai.portable.compile_prediction`` in FIDOPT_PORTABLE_PYTHON), and run
  once on the case by FIDOPT_EDGE_RUNNER (konfai-edge-apps, given FIDOPT_EDGE_ARGS, ``--backend ort`` by default), or the
  stage that keeps it from compiling.

The KonfAI that runs is FIDOPT_KONFAI_PYTHON's (the konfai_app venv's by default, with the caller's PYTHONPATH): its
version is the first line. A command killed by a signal is FAILED as such ("killed (memory)" for SIGKILL, what the
out-of-memory killer sends). ``--out`` is written after every line, so a run killed itself leaves what it found, and
keeps every command's log in ``<out>-logs/``.

Its numbers are fidopt compare's business: this checks that every feature runs and writes something sound. The case
is a working copy: nothing it trains is kept. The verdict ends with OK or FAILED.
"""
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import yaml

from . import store, structures
from .compare import compile_app, refusal
from .corpus import cases, descriptor
from .run import METHODS, app, method_info

VOLUME_TYPES = {"SEGMENTATION", "VOLUME", "FIDUCIALS", "TRANSFORM"}
REQUIRED = ["display_name", "description", "short_description", "tta", "mc_dropout", "models", "inputs", "outputs", "task", "license"]


class Report:
    def __init__(self, out: Path | None = None, head: dict | None = None) -> None:
        self.lines, self.passed, self.out, self.head = [], True, out, head or {}

    def __call__(self, feature: str, ok: bool | None, detail: str = "") -> bool:
        """ok True, False (FAILED) or None (n/a)."""
        self.lines.append({"feature": feature, "status": {True: "ok", False: "FAILED", None: "n/a"}[ok], "detail": detail})
        self.passed &= ok is not False
        print(f"{feature}: {self.lines[-1]['status']}{' - ' + detail if detail else ''}", flush=True)
        self.save()
        return bool(ok)

    def save(self) -> None:
        if self.out:
            self.out.write_text(json.dumps({**self.head, "lines": self.lines, "whole": self.passed}, indent=1))


def killed(code: int) -> str:
    """Why a command ended by a signal (negative, or 128 + the signal through a shell), or "": SIGKILL is what the
    out-of-memory killer sends."""
    number = -code if code < 0 else code - 128 if 128 < code < 160 else 0
    if not number:
        return ""
    return "killed (memory)" if number == signal.SIGKILL else f"killed (signal {number})"


def stacks(manifest: dict, folder: Path) -> bool:
    """Whether the app stacks copies of its output: several models or test-time copies. Models that Prediction.yml
    combines by ``Concat`` are parts (each its own structures, merged), not copies: nothing to stack but their copies."""
    models = manifest.get("models", [])
    prediction = folder / "Prediction.yml"
    parts = prediction.exists() and re.search(r"^\s*combine:\s*Concat\s*$", prediction.read_text(), re.M) is not None
    return (len(models) > 1 and not parts) or int(manifest.get("tta", 0)) > 0


def needed(manifest: dict, folder: Path) -> dict[str, str | None]:
    """Each config an app carries, and None when it must, or why it need not."""
    models = manifest.get("models", [])
    return {"Prediction.yml": None, "Evaluation.yml": None, "Uncertainty.yml": None if stacks(manifest, folder) else "nothing to stack",
            "Config.yml": None if models and not manifest.get("no_fine_tune") else manifest.get("no_fine_tune") or "no weights to fine-tune"}


def scores(aggregates: dict) -> dict[str, float | None]:
    """Each metric's mean in an evaluation's aggregates; None for one with no value (KonfAI writes NaN as null)."""
    means = {name: stats.get("mean") if isinstance(stats, dict) else None for name, stats in aggregates.items()}
    return {name: float(m) if isinstance(m, int | float) and np.isfinite(m) else None for name, m in means.items()}


def konfai_apps(arguments: list[str], log: Path, gpu: str, timeout: float = 7200) -> tuple[int, str]:
    """konfai-apps with these arguments on the GPU given (or the CPU), its exit code and the end of its log."""
    binary = os.environ.get("FIDOPT_KONFAI_APPS") or str(METHODS / "konfai_app" / "venv" / "bin" / "konfai-apps")
    device = ["--cpu", "1"] if gpu == "cpu" else ["--gpu", "0"]
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": "" if gpu == "cpu" else gpu}
    command = [binary, *arguments, *(device if arguments[0] in ("infer", "pipeline", "eval", "uncertainty", "fine-tune") else [])]
    with open(log, "w") as stream:
        try:
            code = subprocess.run(command, env=environment, stdout=stream, stderr=subprocess.STDOUT, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            return 124, f"timed out after {timeout:.0f} s"
    tail = " | ".join(log.read_text(errors="replace").strip().splitlines()[-3:])[-400:]
    return code, f"{why}: {tail}" if (why := killed(code)) else tail


def images(folder: Path, exclude: tuple[str, ...] = ("Evaluations", "Uncertainties")) -> list[Path]:
    return sorted(p for p in folder.rglob("*.mha") if not set(exclude) & set(p.parts) and p.name != "InferenceStack.mha")


def sound(kind: str, path: Path, image: sitk.Image, terminology: dict) -> str | None:
    """Why an output is not sound, or None: on the image's grid, a label map's labels named, an image finite."""
    output = sitk.ReadImage(str(path))
    if output.GetSize() != image.GetSize() or not np.allclose(output.GetSpacing(), image.GetSpacing(), rtol=1e-4) \
            or not np.allclose(output.GetOrigin(), image.GetOrigin(), atol=1e-3):
        return f"{path.name} is not on the image's grid: {output.GetSize()} for {image.GetSize()}"
    values = sitk.GetArrayViewFromImage(output)
    if kind == "registration" and output.GetNumberOfComponentsPerPixel() != image.GetDimension():
        return f"{path.name} has {output.GetNumberOfComponentsPerPixel()} components for a {image.GetDimension()}D image"
    if kind == "segmentation":
        unnamed = sorted(set(np.unique(values).astype(int).tolist()) - {0} - {int(k) for k in terminology})
        return f"labels without a name in the terminology: {unnamed[:10]}" if unnamed else None
    return None if np.isfinite(values).all() else f"{path.name} holds non-finite values"


def reference_in_app_ids(case, manifest: dict, folder: Path) -> Path | None:
    """The case's reference as the app's evaluation reads it: a synthesis's real image, a segmentation's truth in the
    app's ids (each structure the app writes as one id; a structure it makes by merging several is left out)."""
    if case.target:
        return store.nifti(case.target, folder)
    if not case.truth_labels:
        return None
    truth = store.read(case.truth_labels)
    matches = structures.match(descriptor(case.dataset)["truth"]["labels"], {k: v["name"] for k, v in manifest.get("terminology", {}).items()})
    values = sitk.GetArrayFromImage(truth).astype(np.int64)
    lookup = np.zeros(int(values.max()) + 1, np.int32)
    for dataset_id, ids in matches.items():
        if len(ids) == 1 and dataset_id < len(lookup):
            lookup[dataset_id] = ids[0]
    if not lookup[values].any():  # none of the app's structures on this case: nothing to score
        return None
    out = sitk.GetImageFromArray(lookup[values])
    out.CopyInformation(truth)
    sitk.WriteImage(out, str(folder / "reference.mha"))
    return folder / "reference.mha"


def stage_training(config: dict, image: Path, reference: Path, folder: Path) -> Path | None:
    """The case as Config.yml's dataset reads it, twice (a training and a validation case): each input group the
    image, every other group the reference."""
    dataset = config["Trainer"]["Dataset"]
    spec = dataset["dataset_filenames"][0]
    suffix = spec.split(":")[-1] if ":" in spec else "mha"
    for copy in ("CASE_000", "CASE_001"):
        (folder / copy).mkdir(parents=True)
        for group, src in dataset["groups_src"].items():
            is_input = any((dest or {}).get("is_input") for dest in (src.get("groups_dest") or {}).values())
            sitk.WriteImage(sitk.ReadImage(str(image if is_input else reference)), str(folder / copy / f"{group}.{suffix}"))
    return folder


def check_app(candidate: str, dataset: str, name: str, gpu: str = "0", fine_tune: bool = True, out: Path | None = None) -> bool:
    report = Report(out, {"candidate": candidate, "dataset": dataset, "case": name})
    kind = method_info(candidate).get("task", "registration")
    entry = app(candidate)[0].split(":")[-1]
    folder = Path(os.environ.get("FIDOPT_APPS", "")) / entry
    if not report("app folder", (folder / "app.json").exists(), str(folder)):
        return False
    manifest = json.loads((folder / "app.json").read_text())
    models = manifest.get("models", [])

    missing = [k for k in REQUIRED if k not in manifest]
    volumes = {**manifest.get("inputs", {}), **manifest.get("outputs", {})}
    wrong = [n for n, v in volumes.items() if v.get("volume_type") not in VOLUME_TYPES]
    absent = [m for m in models if not (folder / m).exists()]
    problems = [f"missing {missing}"] * bool(missing) + [f"volume types of {wrong}"] * bool(wrong) + [f"weights not here: {absent}"] * bool(absent)
    if manifest.get("task") != kind:
        problems.append(f"task {manifest.get('task')!r}, the method's is {kind!r}")
    if kind == "segmentation" and not manifest.get("terminology"):
        problems.append("no terminology")
    report("app.json", not problems, "; ".join(problems))

    python = os.environ.get("FIDOPT_KONFAI_PYTHON") or str(METHODS / "konfai_app" / "venv" / "bin" / "python")
    probe = subprocess.run([python, "-c", "import konfai, konfai.main, konfai.utils.runtime as r; "
                            "print(getattr(konfai, '__version__', '?'), konfai.__file__); "
                            "print('--check' in open(konfai.main.__file__).read()); print(hasattr(r, 'save_weights'))"],
                           capture_output=True, text=True)
    lines = probe.stdout.split("\n")
    version, can_check, safetensors = (lines[0], lines[1] == "True", lines[2] == "True") if len(lines) > 2 else (probe.stderr.strip()[-200:], False, False)
    report("KonfAI", probe.returncode == 0 or None, f"{version} (FIDOPT_KONFAI_PYTHON={python})")

    stacked = stacks(manifest, folder)
    configs = needed(manifest, folder)
    workflow = {"Prediction.yml": "PREDICTION", "Evaluation.yml": "EVALUATION", "Uncertainty.yml": "EVALUATION", "Config.yml": "TRAIN"}
    for file, why in configs.items():
        if not (folder / file).exists():
            report(file, False if why is None else None, "missing" if why is None else why)
            continue
        if not can_check:
            report(file, True, "present; this KonfAI has no --check")
            continue
        with tempfile.TemporaryDirectory() as tmp:
            checked = subprocess.run([python, "-c", "import sys; from konfai.main import main; sys.argv[0] = 'konfai'; main()",
                                      workflow[file], "--check", "-c", str(folder / file)], cwd=tmp, capture_output=True, text=True)
        report(file, checked.returncode == 0, (checked.stdout + checked.stderr).strip().splitlines()[-1] if checked.returncode else "")

    if models:
        pickles = [m for m in models if not m.endswith(".safetensors")]
        convert = folder / "convert.py"
        hashed = convert.exists() and re.search(r"\b[0-9a-f]{64}\b", convert.read_text())
        # .pt is all a KonfAI without a safetensors writer (#282) can ship: said, not failed
        ok = False if not hashed else True if not pickles else None if not safetensors else False
        report("weights", ok, "; ".join(([f"{pickles} not safetensors" + ("" if safetensors else ": this KonfAI has no safetensors writer (#282)")] if pickles else [])
                                       + ["no convert.py checking the published weights' SHA-256"] * (not hashed)))
    else:
        report("weights", None, "a model without weights")

    case = cases(dataset, [name])[0]
    with tempfile.TemporaryDirectory(dir=os.environ.get("FIDOPT_WORK")) as tmp:
        tmp = Path(tmp)
        if kind == "registration":  # its field's convention and score are fidopt check's, its numbers fidopt compare's
            given = [store.nifti(path, tmp / "given") for path in (case.fixed, case.moving, case.fixed_mask, case.moving_mask)]
            inputs = [str(path) for path in given[:max(2, len(manifest.get("inputs", {})))] if path]
            code, tail = konfai_apps(["infer", str(folder), *[a for path in inputs for a in ("-i", path)], "-o", str(tmp / "infer"),
                                      "--tmp-dir", str(tmp / "work")], tmp / "infer.log", gpu)
            written = images(tmp / "infer")
            report("infer", code == 0 and len(written) == 1 and not (why := sound(kind, written[0], sitk.ReadImage(inputs[0]), {})),
                   tail if code or len(written) != 1 else why or "")
            report("eval", None, "a field is scored by fidopt check --on")
            report("uncertainty", None, "a registration app stacks no copies")
        else:
            image = store.nifti(case.image, tmp / "given")
            reference = reference_in_app_ids(case, manifest, tmp / "given")
            terminology = manifest.get("terminology", {})
            arguments = ["infer", str(folder), "-i", str(image), "-o", str(tmp / "infer"), "--tmp-dir", str(tmp / "work")]
            copies = ["--tta", str(manifest["tta"])] if stacked and len(models) <= 1 else []  # a stack made of test-time copies alone
            code, tail = konfai_apps(arguments + ["-uncertainty"] * stacked + copies, tmp / "infer.log", gpu)
            written = images(tmp / "infer")
            source = sitk.ReadImage(str(image))
            inferred = report("infer", code == 0 and len(written) == 1 and not (why := sound(kind, written[0], source, terminology)),
                              tail if code or len(written) != 1 else why or "")
            if not inferred or not reference or not (folder / "Evaluation.yml").exists():
                report("eval", None, "no inference" if not inferred else "no Evaluation.yml" if reference
                       else "the case's truth holds none of the app's structures: choose a case with some" if case.truth_labels else "no reference for this case")
            else:
                code, tail = konfai_apps(["eval", str(folder), "-i", str(written[0]), "--gt", str(reference), "-o", str(tmp / "eval")], tmp / "eval.log", gpu)
                found = {k: v for m in (tmp / "eval").rglob("Metric_TRAIN.json") for k, v in scores(json.loads(m.read_text()).get("aggregates", {})).items()}
                finite = [k for k, v in found.items() if v is not None]
                report("eval", code == 0 and bool(finite), tail if code else f"{len(finite)} of {len(found)} scores finite"
                       + (f"; no value: {sorted(set(found) - set(finite))[:5]}" if len(finite) < len(found) else ""))
            stack = next((tmp / "infer").rglob("InferenceStack.mha"), None)
            if not stacked or not inferred or not (folder / "Uncertainty.yml").exists():
                report("uncertainty", None, "one model, no test-time copies" if not stacked else "no inference" if not inferred else "no Uncertainty.yml")
            elif stack is None:
                report("uncertainty", False, "infer -uncertainty wrote no InferenceStack.mha")
            else:
                code, tail = konfai_apps(["uncertainty", str(folder), "-i", str(stack), "-o", str(tmp / "uncertainty")], tmp / "uncertainty.log", gpu)
                maps = images(tmp / "uncertainty", ())
                report("uncertainty", code == 0 and bool(maps) and all(np.isfinite(sitk.GetArrayFromImage(sitk.ReadImage(str(m)))).all() for m in maps),
                       tail if code else f"{len(maps)} maps" if maps else "no map written")
            if len(models) > 1:
                code, tail = konfai_apps(["infer", str(folder), "-i", str(image), "-o", str(tmp / "one"), "--ensemble", "1"], tmp / "one.log", gpu)
                report("ensemble", code == 0 and len(images(tmp / "one")) == 1, tail if code else f"1 of {len(models)} models")
            else:
                report("ensemble", None, "one model")
            if int(manifest.get("tta", 0)) > 0:
                code, tail = konfai_apps(["infer", str(folder), "-i", str(image), "-o", str(tmp / "tta"), "--tta", str(manifest["tta"])], tmp / "tta.log", gpu)
                report("test-time copies", code == 0 and len(images(tmp / "tta")) == 1, tail if code else f"{manifest['tta']} copies")
            else:
                report("test-time copies", None, "app.json allows none")
            if fine_tune and configs["Config.yml"] is None and (folder / "Config.yml").exists() and reference:
                staged = stage_training(yaml.safe_load((folder / "Config.yml").read_text()), image, reference, tmp / "train")
                code, tail = konfai_apps(["fine-tune", str(folder), "FIDOPT_CHECK", "-d", str(staged), "-o", str(tmp / "tuned"), "--epochs", "1"], tmp / "tune.log", gpu)
                tuned = next((p.parent for p in (tmp / "tuned").rglob("app.json")), None)
                if code == 0 and tuned:
                    code, tail = konfai_apps(["infer", str(tuned), "-i", str(image), "-o", str(tmp / "tuned-out")], tmp / "tuned-infer.log", gpu)
                report("fine-tune", code == 0 and tuned is not None and len(images(tmp / "tuned-out")) == 1, tail if code or not tuned else "one epoch, then its inference")
            elif not fine_tune:
                report("fine-tune", None, "skipped (--no-fine-tune)")
            elif configs["Config.yml"] is None and not (folder / "Config.yml").exists():  # as the Config.yml line
                report("fine-tune", False, "no Config.yml: write the authors' training, or say in app.json's \"no_fine_tune\" why it cannot be")
            else:  # no weights, app.json's reason, or no reference to train on
                report("fine-tune", None, configs["Config.yml"] or "no reference to train on")
        code, tail = konfai_apps(["show", str(folder)], tmp / "show.log", gpu)
        report("settings", code == 0, tail if code else "konfai-apps show")
        if os.environ.get("FIDOPT_PORTABLE_PYTHON"):
            paths = [case.fixed, case.moving] if kind == "registration" else [case.image]
            compiled = compile_app(folder, tmp / "edge" / entry, [store.nifti(path, tmp / "given") for path in paths])
            runner = os.environ.get("FIDOPT_EDGE_RUNNER")  # konfai-edge-apps: the program run once on the case
            if compiled.returncode or not runner:
                report("Edge", compiled.returncode == 0, refusal(compiled.stderr) if compiled.returncode
                       else "compiled, not run: set FIDOPT_EDGE_RUNNER to konfai-edge-apps; fidopt compare --edge holds it to KonfAI")
            else:
                given = [str(store.nifti(path, tmp / "given")) for path in paths]
                with open(tmp / "edge.log", "w") as stream:
                    code = subprocess.run([runner, "infer", str(tmp / "edge" / entry), *[a for g in given for a in ("-i", g)], "-o", str(tmp / "edge-out"),
                                           *os.environ.get("FIDOPT_EDGE_ARGS", "--backend ort").split()], stdout=stream, stderr=subprocess.STDOUT).returncode
                written = images(tmp / "edge-out")
                why = sound(kind, written[0], sitk.ReadImage(given[0]), manifest.get("terminology", {})) if code == 0 and len(written) == 1 else None
                report("Edge", code == 0 and len(written) == 1 and not why,
                       why or ("compiled and run by KonfAI Edge: fidopt compare --edge holds it to KonfAI" if code == 0 and len(written) == 1
                               else killed(code) or " | ".join((tmp / "edge.log").read_text(errors="replace").strip().splitlines()[-2:])[-300:]))
        else:
            report("Edge", False, "not checked: set FIDOPT_PORTABLE_PYTHON to a Python whose KonfAI has konfai.portable")
        if out:  # every command's log, for the lines that failed
            logs = out.with_name(out.stem + "-logs")
            logs.mkdir(parents=True, exist_ok=True)
            for log in tmp.glob("*.log"):
                shutil.copy(log, logs / log.name)
    report.save()
    print("OK" if report.passed else "FAILED")
    return report.passed
