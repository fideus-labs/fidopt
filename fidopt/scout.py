"""KonfAI Scout on a method's outputs: a visual inspection beside the rows, never in them.

    fidopt run METHOD DATASET --scout anthropic:claude-opus-5-5 --scout-allow-cloud
    fidopt run METHOD DATASET --scout scout
    fidopt tune TRIES.json --family NAME --scout openai --scout-base-url http://localhost:11434/v1

The inspection goes the way the method ran: through its KonfAI app, ``konfai-apps inspect``, by the runner the apps
are run with (fidopt/runners/konfai_app: its venv, or FIDOPT_APP_RUNNER and FIDOPT_APP_PYTHON), which holds KonfAI Scout.
A method without an app (an adapter, a method still in development, results computed elsewhere) goes to Scout's own
command line, ``konfai-scout inspect``, in the same environment. fidopt itself imports none of it.

After the rows are scored, while the outputs are still on disk, each case goes to the inspection: what the method
read, then what it wrote. Its truth goes with it (``--gt``, and its mask) only for a development case: one of its
dataset's development pairs (``tune.pairs_of``), or any case read from $FIDOPT_DEV, never one of the dataset's test
cases. A test case is inspected on its images and the method's output alone. Scout judges blind (its default), the
model told neither the case's name nor the method. Each report lands under
``results/<machine>/<method>/<dataset>.scout/<case>/`` (report.json, report.md, the evidence) with ``counts.json``,
its export at the ``counts`` level (the verdict, and the observations counted by kind, defect and severity): of a test
case's inspection, the only part that may leave this machine. Beside them, ``judge/`` holds what a person needs to
say whether Scout is right (scout_readers.py, run in the same environment as Scout): of a test case, drawn without its
truth, as Scout saw it. The site shows it in a build made with ``--inspections``. The rows and the published scores are
untouched, and ``fidopt publish`` never sends a report.
"""
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .corpus import Case, descriptor, results, root, task
from .evaluation import _landmarks
from .tune import pairs_of

#: Scout's roles as ``konfai-apps inspect`` takes them: what the app read then what it wrote (-i, in this order), what
#: its truth is read from (--gt), the region it is scored in (--mask).
FLAGS = {"-i": ("fixed", "moving", "field", "image", "prediction", "source", "synthetic"),
         "--gt": ("fixed_labels", "moving_labels", "fixed_landmarks", "moving_landmarks", "truth", "target"),
         "--mask": ("fixed_mask", "mask")}
READERS = Path(__file__).with_name("scout_readers.py")  # a script for Scout's environment, not a module of fidopt's


def _tool(variable: str, name: str) -> str:
    """konfai-apps (FIDOPT_APP_RUNNER) or the Python beside it (FIDOPT_APP_PYTHON), as the methods' apps are run with
    (runners/konfai_app/image_app.sh): the venv of the runners, unless the variable names another."""
    from .run import RUNNER  # here, not at the top: run imports this module's callers
    return os.environ.get(variable) or str(RUNNER / "konfai_app" / "venv" / "bin" / name)


def _runs(arguments: tuple[str, ...]) -> bool:
    try:
        return subprocess.run(arguments, capture_output=True).returncode == 0
    except OSError:
        return False


def config(provider: str, allow_cloud: bool, depth: str, base_url: str | None) -> list[str]:
    """The options of an inspection the CLI flags give (``konfai-apps inspect`` and ``konfai-scout inspect`` name
    them alike), ``provider`` being NAME or NAME:MODEL; made before anything runs, so that an environment without
    Scout stops the run at once."""
    if not _runs((_tool("FIDOPT_APP_PYTHON", "python"), "-c", "import konfai_scout")):
        raise SystemExit("--scout takes KonfAI Scout where the methods' apps run, and it is not there: konfai-scout in "
                         "fidopt/runners/konfai_app/venv, or in the environment FIDOPT_APP_RUNNER and FIDOPT_APP_PYTHON name")
    name, _, model = provider.partition(":")
    return ["--provider", name, "--depth", depth, *(["--model", model] if model else []),
            *(["--base-url", base_url] if base_url else []), *(["--allow-cloud-images"] if allow_cloud else [])]


def ready(method: str) -> None:
    """Refused before the method runs: an inspection through its app by a runner whose konfai-apps has no ``inspect``.
    A method without an app goes to Scout's own command line and needs none."""
    if app_of(method) and not _runs((_tool("FIDOPT_APP_RUNNER", "konfai-apps"), "inspect", "--help")):
        raise SystemExit(f"--scout inspects {method} through its KonfAI app, by `konfai-apps inspect`, which the runner of "
                         "the apps does not have: a konfai-apps that has it in fidopt/runners/konfai_app/venv, or FIDOPT_APP_RUNNER")


def app_of(method: str) -> str | None:
    """The KonfAI app the method runs as, as its runner names it: from the local folder FIDOPT_APPS when that holds
    it. None for a method without one."""
    from .run import command, described  # here, not at the top: run imports this module's callers
    found = command(method)[1].get("FIDOPT_APP") if described(method) else None
    if not found:
        return None
    entry, local = found.partition(":")[2], os.environ.get("FIDOPT_APPS")
    return f"{local}/{entry}" if local and (Path(local) / entry.partition("#")[0]).is_dir() else found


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


def inspect_outputs(dataset: str, outputs: dict[Case, Path], method: str, machine: str, chosen: list[str], gpu: str) -> Path:
    """Every case of ``outputs`` inspected by KonfAI Scout (``chosen``: the options ``config`` made), on the GPU the
    method ran on (or none); the reports and their counts under ``results/<machine>/<method>/<dataset>.scout/``.
    Through the method's app, the cases given the same files go in one run of its inspection, which pairs them by
    position: a model served on this machine starts once for them. A method without an app goes to Scout's own
    command line, a case a run."""
    info, app = descriptor(dataset), app_of(method)
    kind = task(info)
    # the output is in the dataset's label ids (run.segment): their names are the dataset's, not the app's
    names = ",".join(f"{int(k)}={str(v).replace(',', ' ').replace('=', ' ')}" for k, v in info.get("truth", {}).get("labels", {}).items())
    named = ["--labels", names] if names else []
    folder = results() / machine / method / f"{dataset}.scout"
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": "" if gpu == "cpu" else gpu}
    scout = [_tool("FIDOPT_APP_PYTHON", "python"), "-m", "konfai_scout.cli"]

    failure = f"KonfAI Scout did not inspect {method} on {dataset}: its inspection failed (above)"

    def inspected(arguments: list[str]) -> bool:
        return subprocess.run(arguments + named, env=environment).returncode == 0

    def counted(case: Case, truth: bool, given: dict[str, Path]) -> None:
        counts = folder / case.slug / "counts.json"
        subprocess.run([*scout, "export", str(counts.parent), "--level", "counts", "--out", str(counts)], check=True, stdout=subprocess.DEVNULL)
        print(json.dumps({"scout": case.name, "verdict": json.loads(counts.read_text())["verdict"], "truth": truth}), flush=True)
        # what a person judges the report with, from the files Scout was handed: a test case's without its truth
        described = Path(scratch) / f"{case.slug}.case.json"
        described.write_text(json.dumps({"task": kind, "name": case.name, "inputs": {role: str(path) for role, path in given.items()},
                                         "labels": info.get("truth", {}).get("labels", {})}))
        if subprocess.run([scout[0], str(READERS), str(described), str(folder / case.slug)], stdout=subprocess.DEVNULL).returncode:
            print(f"no reader's view for {case.name} (above): its report and counts are kept", flush=True)  # never costs the inspection

    with tempfile.TemporaryDirectory(prefix="fidopt_scout_", dir=os.environ.get("FIDOPT_WORK")) as scratch:
        cases = [(case, truth := developing(case), inputs(kind, case, output, Path(scratch) / case.slug, truth))
                 for case, output in outputs.items()]
        if not app:  # no app to say the task and what each file is: Scout is told, by its roles
            for case, truth, given in cases:
                shutil.rmtree(folder / case.slug, ignore_errors=True)
                # ponytail: a case a run, so a model served on this machine starts again for each; an app starts it once
                if not inspected([*scout, "inspect", "--task", kind, "--name", case.name, "--out", str(folder / case.slug), *chosen,
                                  *(argument for role, path in given.items() for argument in ("--input", f"{role}={path}"))]):
                    raise SystemExit(failure)
                shutil.rmtree(folder / case.slug / "work", ignore_errors=True)  # Scout's links to the case's files
                counted(case, truth, given)
            return folder
        groups: dict[tuple[str, ...], list[tuple[Case, bool, dict[str, Path]]]] = {}
        for member in cases:  # the cases given the same files, in one run of the app's inspection
            groups.setdefault(tuple(member[2]), []).append(member)
        for number, (roles, members) in enumerate(groups.items()):
            out = Path(scratch) / f"inspected{number}"
            arguments = [_tool("FIDOPT_APP_RUNNER", "konfai-apps"), "inspect", app, "-o", str(out), *chosen]
            arguments += ["--gpu", *gpu.split(",")] if gpu != "cpu" else []  # konfai-apps runs on the CPU unless told
            for flag, taken in FLAGS.items():
                for role in (role for role in taken if role in roles):
                    arguments += [flag, *(str(given[role]) for _, _, given in members)]
            done = inspected(arguments)
            for index, (case, truth, given) in enumerate(members):  # konfai-apps names the cases by their position
                report = out / f"P{index:03d}" / "report.json"
                if not done and not (report.exists() and json.loads(report.read_text()).get("conclusion")):
                    raise SystemExit(failure)  # the cases inspected before the one that failed keep their reports
                shutil.rmtree(folder / case.slug, ignore_errors=True)
                folder.mkdir(parents=True, exist_ok=True)
                shutil.move(out / f"P{index:03d}", folder / case.slug)
                counted(case, truth, given)
            if not done:
                raise SystemExit(failure)
    return folder
