"""Run a method on the cases of a dataset and score what it returns.

A method is a KonfAI app, named as konfai-apps names one: ``<repository>[@<revision>]:<App>[#<preset>]``, a folder
``<App>/`` of a Hugging Face repository whose app.json says what it is and what the benchmark must know of it
(docs/add-method.md). The benchmark's own are the apps of the repository of each task
(REPOSITORIES) and those of other repositories its ``apps.json`` names. The runner of the apps (runners/app.py) runs
it through konfai-apps, by one contract:

    app.py registration FIXED MOVING OUTDIR FIXED_MODALITY MOVING_MODALITY [FIXED_MASK MOVING_MASK]

and writes OUTDIR/DVF.mha, the benchmark's field (see fields.py). It is given the pair, its modalities
(docs/contract.md names them) and the masks the dataset allows, never the ground truth. A 2D pair
comes as the provider delivers it, a color photograph one vector a pixel: a method that needs one value a pixel makes
it itself, and one whose app.json does not name 2D in ``"dimensions"`` is not run on it.
``identity`` is the zero field, the "no registration" row.
A large dataset (large.py) is given as any other, at full resolution, and its field may be on a coarser grid that covers
the fixed image. An app the machine cannot hold, in GPU memory or in RAM, or still running after TIMEOUT, fails the case
(published.LIMITS).

Every pair of the corpus is rigidly aligned, by its provider or by the corpus itself (build.py): a method runs its
deformable stage from there, and no linear stage is put in front of it. A dataset scored as a rigid registration
(``"rigid": true``: two images of a rigid object, left where their provider put them) is the exception:
the runner is given FIDOPT_REGISTRATION=rigid and the app runs its rigid stage alone, and only a method whose app.json
says ``"rigid": true`` is run on it.
"""
import contextlib
import datetime
import fcntl
import functools
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import huggingface_hub
import numpy as np
import psutil
import SimpleITK as sitk
from konfai.utils.errors import EXIT_OUT_OF_MEMORY, KonfAIError

from .. import TIMEOUT, __version__, evaluation
from ..boards import published
from ..corpus import fields, large, store, truth, RESULTS, Case, builds, dataset_file, descriptor, development_results, label_map_flaw, present, results, settings, slug, task, written
from . import previews, prompted

#: The Hugging Face repository of each task's apps, an app a folder (<App>/app.json); its apps.json names the apps of
#: other repositories the task's benchmark runs too
REPOSITORIES = {task: f"fideus-labs/fidopt-{task}" for task in ("registration", "segmentation", "synthesis")}
#: The runners of the apps (app.py for the three tasks, serve.py for a prompted app's session), and the environment they
#: run in (runners/venv, made by fidopt setup), started in a sandbox (runners/sandbox)
RUNNER = Path(__file__).resolve().parents[1] / "runners"
#: Fence, the sandbox's program: its release and the archive's SHA-256
FENCE = "0.1.70", "a9bc952cad6d4298e05816a220560284554c3d56e8f45e996a51fde659f2807e"
#: The torch of the apps' environment, the one pyproject.toml pins for the benchmark's own
TORCH = "2.14.1"


def python() -> str:
    """The Python the apps run in, with KonfAI, konfai-apps and konfai-reg: fidopt setup's in the sandbox, or FIDOPT_APP_PYTHON."""
    return os.environ.get("FIDOPT_APP_PYTHON") or str(RUNNER / "sandbox")


def asked(*arguments: str, environment: dict[str, str] | None = None, **how) -> subprocess.CompletedProcess:
    """The apps' Python run with these arguments, outside a run: in a folder of its own, gone at the end."""
    with tempfile.TemporaryDirectory(dir=os.environ.get("FIDOPT_WORK")) as work:
        return subprocess.run([python(), *arguments], env={**os.environ, **(environment or {}), "FIDOPT_WORK": work}, **how)


@functools.cache
def starts() -> bool:
    """Whether the apps' Python starts at all: its own error is printed when it does not."""
    return not asked("-c", "").returncode


def ready(arguments: list[str]) -> None:
    """Refuse a run whose Python is not there, or is fidopt setup's from before an upgrade of KonfAI, before it starts."""
    if not shutil.which(arguments[0]):
        raise SystemExit(f"no Python of the apps at {arguments[0]}: run fidopt setup (or name one with FIDOPT_APP_PYTHON)")
    made = RUNNER / "venv" / "bin" / "python"
    if arguments[0] in (str(RUNNER / "sandbox"), str(made)):
        if not made.exists():
            raise SystemExit("the apps' environment is not installed: run fidopt setup (or name a Python with FIDOPT_APP_PYTHON)")
        from importlib.metadata import distributions, version
        there = [str(p) for p in (RUNNER / "venv").glob("lib/python*/site-packages")]
        for package, wanted in (("konfai", version("konfai")), *((p, version("konfai-apps")) for p in ("konfai-apps", "konfai-reg"))):
            found = next((d.version for d in distributions(name=package, path=there)), "none")
            if found != wanted:
                raise SystemExit(f"the apps' environment ({RUNNER / 'venv'}) holds {package} {found}, fidopt {wanted}: "
                                 "run fidopt setup again")
        if arguments[0] == str(RUNNER / "sandbox") and not starts():  # no method's failure: said before any case
            raise SystemExit("the apps' sandbox cannot start on this machine, no method runs: its error is above")


def _fetched_at(app: str) -> Path:
    """Where the commit an app was last fetched at is kept, by this Python of the apps (the sandbox has a cache of its own)
    into this Hugging Face cache: the one a run offline takes."""
    from huggingface_hub import constants
    key = hashlib.sha1(f"{constants.HF_HUB_CACHE}\n{python()}\n{app}".encode()).hexdigest()[:16]
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "fidopt" / "fetched" / key


@functools.cache
def commit(app: str) -> str:
    """The commit of a Hugging Face app's repository at the revision konfai-apps runs it at (its name's after
    @, else the tag of that konfai-apps' release where the repository has it, else main), read once a process: the
    commit its cases run and its rows name. Offline (HF_HUB_OFFLINE), the one its last fetch into this cache took."""
    from huggingface_hub import constants
    if constants.HF_HUB_OFFLINE:
        if not _fetched_at(app).exists():
            raise SystemExit(f"{app} was never fetched into this Hugging Face cache: run it once online")
        return _fetched_at(app).read_text()
    if not (found := _manifest(app)):
        raise SystemExit(f"{app} could not be read from Hugging Face (HF_HUB_OFFLINE=1 runs the commit its last fetch took)")
    return found.parent.parent.name  # the folder of the cache its app.json is in is named by its commit


def at(app: str, sha: str) -> str:
    """An app's name at this commit of its repository."""
    repository, _, entry = app.rpartition(":")
    return f"{repository.partition('@')[0]}@{sha}:{entry}"


def pinned(app: str) -> str:
    """A published app's name at the commit its cases run (commit)."""
    return at(app, commit(app))


@functools.cache
def fetch(app: str) -> str:
    """The app as its cases run it: at its commit, ``<repository>@<commit>:<App>[#<preset>]``, fetched whole into the
    cache before the first case of a process (runners/app.py fetch), so that each case runs the commit its rows name
    without asking the Hub. Offline, the commit its last fetch here took. An app of FIDOPT_APPS: its folder, its preset
    kept, as konfai-apps takes one."""
    from huggingface_hub import constants
    if local := _local(app):
        return str(local.parent) + "".join(app.partition("#")[1:])
    sha, name = commit(app), pinned(app)
    if not constants.HF_HUB_OFFLINE:
        ready([python()])
        if asked(str(RUNNER / "app.py"), "fetch", environment={"FIDOPT_APP": name}).returncode:
            raise SystemExit(f"{app} could not be fetched: what failed is said above")
        _fetched_at(app).parent.mkdir(parents=True, exist_ok=True)
        _fetched_at(app).write_text(sha)
    # the settings a run passes are read from the app.json fidopt holds, which another command may have moved on
    held, ran = _manifest(app), _fetched(name.partition("#")[0])
    if held and ran and held.read_bytes() != ran.read_bytes():
        raise SystemExit(f"the app.json fidopt reads {app}'s settings from ({held.parent.parent.name}) is not the one of the "
                         f"commit its cases would run ({sha}): the app moved since (run it online), or fidopt's konfai-apps and the "
                         "apps' differ (fidopt setup makes them one)")
    return name


def setup() -> None:
    """The environment of the apps (runners/venv), apart from fidopt's: konfai-apps installs an app's requirements
    there on its first run, so an app's pins never change fidopt's own packages. TORCH, whatever fidopt's own, from PyPI (its
    CUDA build) on a machine with an NVIDIA GPU and PyTorch's CPU index elsewhere (TORCH_INDEX names another), with the
    torchvision built for it; KonfAI and konfai-apps at fidopt's versions, konfai-reg at konfai-apps' (they are
    released together). Then the sandbox the apps run in."""
    import venv
    from importlib.metadata import version
    home = RUNNER / "venv"
    index = os.environ.get("TORCH_INDEX") or ("" if shutil.which("nvidia-smi") else "https://download.pytorch.org/whl/cpu")
    if home.is_symlink():  # a link to another environment: replaced, its target left as it is
        home.unlink()
    venv.create(home, clear=True, with_pip=True)
    pip = [str(home / "bin" / "python"), "-m", "pip", "install"]
    for said, arguments in ((f"1/2 torch {TORCH} from {index or 'PyPI'} into {home}", [f"torch=={TORCH}", "torchvision", *(["--index-url", index] if index else [])]),
                            (f"2/2 KonfAI {version('konfai')}, konfai-apps and konfai-reg {version('konfai-apps')}",
                             [f"konfai[imaging,smp]=={version('konfai')}", *(f"{p}=={version('konfai-apps')}" for p in ("konfai-apps", "konfai-reg"))])):
        print(said, flush=True)
        if subprocess.run([*pip, *arguments]).returncode:
            raise SystemExit(f"fidopt setup stopped: pip could not install {' '.join(arguments)}" + (
                "; TORCH_INDEX names another index of torch" if "torchvision" in arguments else ""))
    sandbox()
    print(f"installed: check an app with 'fidopt check <repository>:<App>'; the apps' konfai-apps is {RUNNER / 'venv' / 'bin' / 'konfai-apps'}")


def sandbox() -> None:
    """Fence at the release checked here, beside the runners (runners/fence), and one start of the apps' Python in it."""
    import io
    import tarfile
    import urllib.request
    home, (release, digest) = RUNNER / "fence", FENCE
    url = f"https://github.com/fencesandbox/fence/releases/download/v{release}/fence_{release}_Linux_x86_64.tar.gz"
    if (platform.system(), platform.machine()) == ("Linux", "x86_64"):
        print(f"the apps' sandbox, Fence {release}, into {home}", flush=True)
        with urllib.request.urlopen(url, timeout=60) as answer:  # nosec B310 - a fixed https address, its content checked below
            archive = answer.read()
        if hashlib.sha256(archive).hexdigest() != digest:
            raise SystemExit(f"{url} is not the archive fidopt knows: nothing of it is installed")
        home.mkdir(exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(archive)) as held:
            held.extract("fence", home, filter="data")
        (home / "python").unlink(missing_ok=True)
        (home / "python").symlink_to(sys.base_prefix)
    if not os.environ.get("FIDOPT_APP_PYTHON") and asked("-c", "import konfai").returncode:
        raise SystemExit("the apps' environment is installed, and they cannot run in their sandbox on this machine: no method runs until "
                         "they do. Its error is above, and docs.fidopt.io, Environment variables, says what it needs")


def split(method: str) -> tuple[str, str, str]:
    """A method's name read as konfai-apps reads an app's, ``<repository>[@<revision>]:<App>[#<preset>]``: its app
    (``<repository>:<App>``), then the revision and the preset it names, "" for none."""
    base, _, preset = method.partition("#")
    repository, colon, entry = base.rpartition(":")
    repository, _, revision = repository.partition("@")
    return f"{repository}{colon}{entry}", revision, preset


def _apps() -> dict[str, Path]:
    """Each app's app.json by the app's name (``<repository>:<App>``), the first that holds it winning: the apps of the
    folder FIDOPT_APPS names (an app being added, before its pull request: named as an app of its task's repository),
    then those of each task's repository and the ones its apps.json names, each at the commit it gives there: what was
    read before the app joined, or changed, is what runs. A repository this account cannot read, or not fetched before
    and offline, is left out, and said so, as an app named without its commit."""
    return _apps_of(os.environ.get("FIDOPT_APPS"))  # read again when FIDOPT_APPS changes


#: The apps and their repositories _apps() could not read: the lists made of them are not whole
UNREAD: set[str] = set()


@functools.cache
def _apps_of(local: str | None) -> dict[str, Path]:
    from konfai_apps.app_repository import split_repo_reference  # the revision konfai-apps runs: after @, else its release's tag
    found = {}
    for repository in REPOSITORIES.values():
        try:
            name, revision = split_repo_reference(repository)
            root = Path(huggingface_hub.snapshot_download(name, revision=revision, allow_patterns=["apps.json", "*/app.json"]))
        except (huggingface_hub.errors.GatedRepoError, huggingface_hub.errors.LocalEntryNotFoundError, huggingface_hub.errors.RepositoryNotFoundError) as error:
            print(f"fidopt: {repository} could not be read ({type(error).__name__}): its methods are left out", file=sys.stderr)
            UNREAD.add(repository)
            continue
        found |= {f"{repository}:{p.parent.name}": p for p in root.glob("*/app.json")}
        elsewhere = json.loads((root / "apps.json").read_text()) if (root / "apps.json").exists() else {}
        elsewhere = elsewhere if isinstance(elsewhere, dict) else dict.fromkeys(elsewhere)  # names alone, as before 0.1.3
        for app, sha in elsewhere.items():
            if not re.fullmatch("[0-9a-f]{40}", str(sha)):
                print(f"fidopt: the apps.json of {repository} gives no commit for {app}: it is left out", file=sys.stderr)
            elif path := _fetched(at(app, sha)):
                found[app] = path
            else:
                print(f"fidopt: {app} could not be read at its commit, {sha}: it is left out", file=sys.stderr)
                UNREAD.add(app)
    if local:
        found |= {f"{repository}:{p.parent.name}": p for p in Path(local).glob("*/app.json")
                  if (repository := REPOSITORIES.get(task(written(p))))}
    return found


@functools.cache
def _fetched(app: str) -> Path | None:
    """The app.json of an app of Hugging Face (``<repository>[@<revision>]:<App>``), at the revision konfai-apps runs
    it at; None when the name is not an app's, or the hub holds none there."""
    from konfai_apps.app_repository import split_repo_reference
    repository, colon, entry = app.rpartition(":")
    if not colon:
        return None
    repository, revision = split_repo_reference(repository)
    try:
        return Path(huggingface_hub.hf_hub_download(repository, f"{entry}/app.json", revision=revision))
    except Exception:  # no such app, no access, offline
        return None


def _local(method: str) -> Path | None:
    """The app.json of the app of the method's name in the folder FIDOPT_APPS names, if it holds one: the runner takes
    the app from there."""
    local = os.environ.get("FIDOPT_APPS")
    found = Path(local) / split(method)[0].rpartition(":")[2] / "app.json" if local else None
    return found if found and found.exists() else None


def _manifest(method: str) -> Path | None:
    """The app.json the method's facts are read from: of FIDOPT_APPS when that folder holds an app of its name, as the
    runner takes it from there; None for what is not an app (a result scored from elsewhere)."""
    app, revision, _ = split(method)
    if found := _local(method):
        return found
    return _apps().get(app) if not revision and app in _apps() else _fetched(method.partition("#")[0])


def methods() -> list[str]:
    """The benchmark's methods: each app that says what it is run on (``"device"``) and each of its presets, the app
    alone left out when it runs only through them (``"presets_only"``). An app of a repository that does not say it
    is not a method."""
    found = []
    for app, path in sorted(_apps().items()):
        said = written(path)
        if "device" in said:
            found += [*([] if said.get("presets_only") else [app]), *(f"{app}#{preset}" for preset in said.get("presets") or {})]
    return found


def described(method: str) -> bool:
    """Is the method (``<app>[#<preset>]``) an app whose app.json can be read, the preset one it holds? Not a field
    scored from elsewhere, nor a line of a preset its app no longer has."""
    if method == "identity" or not (path := _manifest(method)):
        return False
    preset = split(method)[2]
    return not preset or preset in (written(path).get("presets") or {})


# what an app.json says for a benchmark, beside what describes the app to konfai-apps (docs/add-method.md)
FACTS = ("trained_on", "license", "license_note", "training_license", "learning", "device", "source", "version", "paper", "related", "cost", "dimensions", "anatomy", "channels", "monomodal",
         "rigid", "datasets", "set", "tuned", "presets_only",
         "protocols", "corrections", "strokes", "box")  # a prompted app's (prompted.py)


def method_info(method: str) -> dict:
    """What the method is, the device it needs, what it applies to, all read in its app.json: its name, summary, what
    it says of itself at length, license and task (``display_name``, ``short_description``, ``description``, ``license``, ``task``), the
    modalities it takes, the structures it writes (``terminology``), its test-time copies (``tta``), whether it needs
    masks or takes them (its ``FixedMask``, ``MovingMask`` or ``Mask`` inputs), whether it corrects its last mask (a ``Previous`` input), and the keys of FACTS. A preset is described by its own ``description``
    and by what it says differs for it, beside the ``set`` and ``tiles`` konfai-apps runs it by: the datasets it was
    configured for, its tier."""
    if method == "identity":
        return {"title": "No registration", "device": "cpu", "summary": "The zero field.", "dimensions": [2, 3], "rigid": True}
    if not (path := _manifest(method)):
        import difflib
        app = method.rpartition(":")[2].lower()  # a bare app name (Demons) finds its repository's
        apps = {m.rpartition(":")[2].lower(): m for m in methods()}
        near = ([m for m in methods() if m.rpartition(":")[2].lower() == app] or difflib.get_close_matches(method, methods(), 5, 0.5)
                or [apps[name] for name in difflib.get_close_matches(app, apps, 5)])  # the app's name alone, whatever the repository typed
        if (path := os.environ.get("FIDOPT_APPS")) and (typed := method.rpartition(":")[0]):  # an app of that folder, under the name typed
            mine = {p.parent.name for p in Path(path).glob("*/app.json")}
            near = [f"{typed}:{entry}" if (entry := m.rpartition(":")[2]) in mine else m for m in near]
        raise SystemExit(f"no method {method}: neither a published app nor one in FIDOPT_APPS ({os.environ.get('FIDOPT_APPS') or 'not set'})"
                         + (f"; did you mean {', '.join(near)}?" if near else ""))
    said, preset = written(path), split(method)[2]
    if preset and preset not in (said.get("presets") or {}):
        raise SystemExit(f"{split(method)[0]} has no preset {preset}: {', '.join(said.get('presets') or {}) or 'it has none'}")
    entry, inputs = said["presets"][preset] if preset else {}, said.get("inputs") or {}
    own = {"title": entry.get("display_name") or said.get("display_name") or split(method)[0].rpartition(":")[2], "summary": " ".join(re.sub(r"<[^>]+>", " ", said.get("short_description") or "").split()), "about": said.get("description"),  # HTML: the page keeps what it knows of it (web/view.js, rich)
           "task": said.get("task"), "modalities": said.get("modalities"), "tta": said.get("tta"),
           "structures": [x["name"] if isinstance(x, dict) else x for x in (said.get("terminology") or {}).values()],
           "labels": {k: x["name"] if isinstance(x, dict) else x for k, x in (said.get("terminology") or {}).items()},  # by the value it writes
           "masks": "required" if (inputs.get("FixedMask") or {}).get("required") else "optional" if any(k.endswith("Mask") for k in inputs) else None,
           "previous": True if "Previous" in inputs else None}  # a prompted app that corrects its last mask
    return {**{k: v for k, v in own.items() if v}, **{k: said[k] for k in FACTS if k in said},
            **({"summary": entry.get("description", ""),
                **{k: v for k, v in entry.items() if k not in ("display_name", "description", "set", "tiles")}} if preset else {})}


def undeclared(method: str) -> bool:
    """Does the app.json not say which datasets its weights saw (``trained_on``, an empty list when none)? Such a
    method is not scored on test cases, which it may have learned from."""
    return described(method) and "trained_on" not in method_info(method)


def _has_masks(dataset: str) -> bool:
    """Do the dataset's cases come with a fixed image mask? Read from its checksums, so without the corpus."""
    sums = dataset_file(dataset, "checksums.json")
    return sums.exists() and any(key.endswith("/fixed_mask.ome.zarr") for key in json.loads(sums.read_text()))


def refusal(method: str, dataset: str) -> str | None:
    """Why the method does not apply to the dataset, by what its app.json says; None when it applies."""
    from ..boards.tables import covered  # not at the top: tables reads run's
    info, data = method_info(method), descriptor(dataset)
    if method == "identity" and task(data) == "synthesis":  # the source as given: the floor of every synthesis
        return None
    # a synthesis goes from a source to a target, in that order: a model of MR to CT makes no MR of an MR
    fits = (list(data["modalities"]) == list(info["modalities"]) if task(data) == "synthesis"
            else set(data["modalities"]) <= set(info["modalities"])) if "modalities" in info else True
    rules = (  # each test, and what a refusal says, in order: the first that fails is the reason
        (lambda: task(info) == task(data), f"it is a {task(info)} method and {dataset} a {task(data)} dataset"),
        # an app that runs only through one of its presets
        (lambda: "#" in method or not info.get("presets_only"), "it runs only through one of its presets (METHOD#PRESET)"),
        (lambda: fits, f"it takes {(' to ' if task(data) == 'synthesis' else ', ').join(info.get('modalities') or [])} and {dataset} holds {', '.join(data['modalities'])}"),
        (lambda: data.get("dimension", 3) in info.get("dimensions", [3]), f"{dataset}'s images are {data.get('dimension', 3)}D"),
        (lambda: set(data["anatomy"]) <= set(info.get("anatomy", data["anatomy"])), f"it takes {', '.join(info.get('anatomy', []))}, not {', '.join(data['anatomy'])}"),
        # a CT made in Hounsfield units, as a method makes it unless it was configured for the dataset, is nothing on another scale
        (lambda: task(data) != "synthesis" or data["modalities"][-1] != "ct" or data.get("truth", {}).get("dynamic_range") is None
         or dataset in info.get("datasets", []), f"{dataset}'s CT is not in Hounsfield units, and its app.json's datasets does not name it"),
        (lambda: dataset in info.get("datasets", [dataset]), f"it was configured for {', '.join(info.get('datasets', []))} only"),
        (lambda: dataset not in info.get("trained_on", []),  # its weights saw this dataset's cases
         f"its weights were trained on {dataset} (its app.json's trained_on): it is never run there"),
        # a method that needs masks (corrField's keypoints, the lung protocols) runs where the cases have them
        (lambda: info.get("masks") != "required" or _has_masks(dataset), f"it needs masks, which {dataset}'s cases do not have"),
        # a segmentation method that names what it writes runs where the truth holds one of those structures; a
        # prompted one segments what it is prompted to, and runs where the truth has lesions to prompt
        (lambda: prompted.lesions(data) if info.get("protocols") else
         task(data) != "segmentation" or "structures" not in info or covered(method, dataset),
         f"none of the structures it writes is in {dataset}'s truth" if not info.get("protocols") else f"{dataset}'s truth has no lesion to prompt"),
        # a multi-channel image (BraTS' four MR sequences) goes to a method that names the channels it reads, all among
        # the image's, and is given those, in its order (channels()); a single image to a method that reads one at most
        (lambda: bool(info.get("channels")) and set(info["channels"]) <= set(data["channels"]) if data.get("channels")
         else len(info.get("channels", [])) <= 1, f"the channels it reads are not {dataset}'s"),
        # a rigid registration goes to a method that can run its rigid stage alone
        (lambda: not data.get("rigid") or info.get("rigid", False), f"{dataset} is a rigid registration, and it has no rigid stage alone"),
        # a method that compares intensities takes one intensity space: one contrast, a CBCT being a CT on another
        # scale. Its deformable stage: "rigid": true says its rigid stage takes the dataset's modalities
        (lambda: not (info.get("monomodal") and not data.get("rigid") and (len({m.replace("cbct", "ct") for m in data["modalities"]}) > 1
                                                                                         or len(set(data.get("contrasts", ()))) > 1)),
         f"it compares intensities, and {dataset} pairs two modalities or contrasts"))
    return next((why for test, why in rules if not test()), None)


def applies(method: str, dataset: str) -> bool:
    return refusal(method, dataset) is None


def configured(method: str) -> dict:
    """What sets a run of an app apart from the published app's, each only when it is given: its settings (FIDOPT_SET,
    one NAME=VALUE a line) and, for an app from a folder (FIDOPT_APPS), a digest of its files. A row keeps them; what is
    not an app (the zero field, a field scored from elsewhere) has neither."""
    if not described(method):
        return {}
    settings = [line for line in os.environ.get("FIDOPT_SET", "").splitlines() if line.strip()]
    apps = stamp(local.parent) if (local := _local(method)) else None
    return {k: v for k, v in (("set", settings), ("apps", apps)) if v}


def reusable(row: dict, build: str | None, configuration: dict, method: dict) -> bool:
    """Whether a row stands for this run: no failure (it is tried again), of this build of its case (a row that does not
    say its build proves nothing), of this configuration, and of the method as it is now (``method``: its ``version``,
    its ``app``, the app's revision and KonfAI's version as far as they can be read now; a row that does not record them
    proves nothing either)."""
    return ("error" not in row and build is not None and row.get("built") == build and all(row.get(k) == configuration.get(k) for k in ("set", "apps"))
            and all(row.get(k) == v for k, v in method.items()))


def command(method: str) -> tuple[list[str], dict[str, str]]:
    """What runs the method, and its environment: the runner of its task, told the app (FIDOPT_APP: the method's name,
    as konfai-apps takes it), its settings one a line (FIDOPT_APP_SET: those its app.json gives every run of the
    benchmark, ``"set"`` of its app.json, then a tuned run's, FIDOPT_SET) and the test-time copies it states
    (FIDOPT_APP_TTA, ``"tta"``)."""
    info = method_info(method)
    environment = {"FIDOPT_APP": method, "FIDOPT_APP_SET": "\n".join([*info.get("set", []), *configured(method).get("set", [])])}
    if info.get("tta"):  # the authors' test-time copies: konfai-apps runs none unless told (--tta)
        environment["FIDOPT_APP_TTA"] = str(int(info["tta"]))
    return [python(), str(RUNNER / "serve.py")] if info.get("protocols") else [python(), str(RUNNER / "app.py"), task(info)], environment


def started(method: str, gpu: str, image: str | None = None) -> tuple[list[str], dict[str, str]]:
    """What runs the method on the GPU given (or the CPU), and its environment: command's, its app as its cases run it
    (fetch). The apps' Python is checked first, unless the run is contained in ``image``, which has its own and no
    network: this host fetches nothing for it."""
    arguments, extra = command(method)
    if not image:
        ready(arguments)
    if "FIDOPT_APP" in extra:  # a test's own script is given no app
        extra["FIDOPT_APP"] = (pinned if image and not _local(extra["FIDOPT_APP"]) else fetch)(extra["FIDOPT_APP"])
    return arguments, {**os.environ, **extra, "CUDA_VISIBLE_DEVICES": "" if gpu == "cpu" else gpu}


#: What a contained run is given of the environment: the app, its settings and test-time copies, and the case's
#: registration, nothing else
PASSED = ("FIDOPT_APP", "FIDOPT_APP_SET", "FIDOPT_APP_TTA", "FIDOPT_APPS", "FIDOPT_REGISTRATION")


def container() -> str | None:
    """The image a run is contained in: FIDOPT_CONTAINER, for an app from a folder (FIDOPT_APPS), whose code this host
    does not run itself (an agent's, say)."""
    return os.environ.get("FIDOPT_CONTAINER") if os.environ.get("FIDOPT_APPS") else None


def contained(image: str, name: str, arguments: list[str], environment: dict[str, str], work: Path) -> tuple[list[str], dict[str, str]]:
    """``arguments`` as a ``docker run`` in ``image`` (fidlab-gpu: tini its entry point, konfai-apps and its Python named
    by FIDOPT_APP_RUNNER and FIDOPT_APP_PYTHON), the runner in the image's Python, and the environment of that command:
    no network, a read-only system, no capability, the runners, the app folder and each file among the arguments mounted
    read-only at their own paths (a file or a store, never the case's folder: the truth lies beside an image), ``work``
    the one place it writes."""
    files = sorted({a for a in arguments[2:] if os.path.isabs(a) and (os.path.isfile(a) or store.stored(a))})
    apps, gpu = environment["FIDOPT_APPS"], environment["CUDA_VISIBLE_DEVICES"]
    mounts = [*(f"{p}:{p}:ro" for p in [RUNNER, apps, *files]), f"{work}:{work}"]
    fixed = {"HOME": "/tmp", "USER": "fidopt", "HF_HUB_OFFLINE": "1", "KONFAI_APPS_INSTALL_REQUIREMENTS": "0", "PYTHONDONTWRITEBYTECODE": "1",
             "CUDA_VISIBLE_DEVICES": "0" if gpu else "", "NVIDIA_VISIBLE_DEVICES": gpu or "void"}
    given = [k for k in PASSED if k in environment]  # by name, from the client's environment: a setting may hold a newline
    docker = ["docker", "run", "--rm", "--name", name, "--network", "none", "--read-only", "--tmpfs", "/tmp:rw,exec",
              "--shm-size", "8g", "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--user", f"{os.getuid()}:{os.getgid()}",
              *(["--gpus", f"device={gpu}"] if gpu else []), *(x for m in mounts for x in ("-v", m)),
              *(x for k, v in fixed.items() for x in ("-e", f"{k}={v}")), *(x for k in given for x in ("-e", k)), image,
              "sh", "-c", 'exec "$FIDOPT_APP_PYTHON" "$@"', "fidopt", *arguments[1:]]
    return docker, {**os.environ, **{k: environment[k] for k in given}}


def _gpu_apps(gpu: str = "") -> dict[int, float]:
    """The processes on the GPU ``gpu`` (every GPU when none) and the MB each holds."""
    rows = [line.split(",") for line in _nvidia_smi(*(["-i", gpu] if gpu else []), "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits")]
    return {int(r[0]): float(r[1]) for r in rows if len(r) == 2 and r[0].strip().isdigit()}


def _nvidia_smi(*arguments: str) -> list[str]:
    try:
        return subprocess.run(["nvidia-smi", *arguments], capture_output=True, text=True, timeout=5).stdout.splitlines()
    except (OSError, subprocess.SubprocessError):
        return []


def drawing(gpu: str = "") -> set[int]:
    """The processes that draw on the GPU ``gpu`` (type G or C+G; every GPU when none): a desktop's, a browser's. Many open a compute context too, and
    keep it idle: it is no sign of another run. None where the driver does not say."""
    # shortcut: a program that draws and computes (3D Slicer, Blender) is not seen, look at its use (pmon -s u) if one disturbs runs
    rows = [line.split() for line in _nvidia_smi("pmon", *(["-i", gpu] if gpu else []), "-c", "1", "-s", "m")]
    return {int(r[1]) for r in rows if len(r) > 2 and r[1].isdigit() and "G" in r[2]}


def foreign(apps: dict[int, float], roots: list[int], gpu: str = "") -> list[int]:
    """The processes of ``apps``, on the GPU ``gpu``, that descend from none of ``roots``: another's, not a run's own (a child it started
    a moment ago included) nor draws; none that matters to a run that ``shares`` its GPU."""
    if shares():
        return []
    found = []
    for pid in apps:
        try:
            lineage = {pid, *(parent.pid for parent in psutil.Process(pid).parents())}
        except psutil.Error:
            continue  # gone since nvidia-smi listed it
        if not lineage & set(roots):
            found.append(pid)
    return sorted({*found} - drawing(gpu)) if found else []


def tied(arguments: list[str]) -> list[str]:
    """The app's command, tied to this one: killed, it does not leave the app going alone. TERM, which Fence passes on to what
    it runs; KILL would end Fence and leave the app."""
    return ["setpriv", "--pdeathsig", "TERM", *arguments] if shutil.which("setpriv") else arguments


def tree(pid: int) -> list[psutil.Process]:
    """A process and every process it started; psutil.Error when it is gone."""
    root = psutil.Process(pid)
    return [root, *root.children(recursive=True)]


def launched(members: list[psutil.Process], arguments: list[str]) -> psutil.Process | None:
    """The process of the app among ``members``: the first with these arguments and no other. It is theirs all, but where
    FIDOPT_APP_PYTHON names a launcher (a sandbox, say), whose start and memory are not the app's. None before it starts;
    its callers keep it once found, for a launcher may end after it."""
    for member in sorted(members, key=lambda p: p.create_time()):
        with contextlib.suppress(psutil.Error):
            if member.cmdline()[1:] == arguments[1:]:
                return member
    return None


def sampled(members: list[psutil.Process], gpu: str, peaks: dict, app: psutil.Process | None = None) -> bool:
    """Raise ``peaks`` to the RAM and the memory of ``gpu`` these processes hold now, in MB, one gone since it was listed
    counting for nothing; the RAM of ``app`` and what it started alone, when given. Returns whether another process is
    on that GPU."""
    ram, own = 0.0, [p.pid for p in members]
    for member in [app, *app.children(recursive=True)] if app else members:
        with contextlib.suppress(psutil.Error):
            ram += member.memory_info().rss / 1e6
    apps = _gpu_apps(gpu) if gpu != "cpu" else {}
    peaks["ram_mb"] = max(peaks["ram_mb"], ram)
    peaks["vram_mb"] = max(peaks["vram_mb"], sum(mb for pid, mb in apps.items() if pid in own))
    return bool(foreign(apps, own, gpu))


def kill(members: list[psutil.Process]) -> None:
    """Kill these processes, the last listed first, one already gone left as it is."""
    for member in reversed(members):
        with contextlib.suppress(psutil.Error):
            member.kill()


class NothingRecorded(SystemExit):
    """A run with no result on any case asked for: it records nothing, and the command stops once it has said so."""


SHARED, WAIT = -16, 1800  # the code of a run stopped because another process took its GPU; how long a run waits for it
OVERTIME = 124  # the code of a run stopped at its timeout
NO_RAM = -17  # the code of a run that failed while the system killed a process for lack of memory
#: What an error says when an allocation is refused: Python's, PyTorch's, ITK's, a C++ tool's, KonfAI's host budget
#: (not PyTorch's OutOfMemoryError, a GPU's, nor a library the loader has no static TLS left for)
REFUSED = re.compile(r"(?<!OutOf)MemoryError|(can't|cannot|failed to) allocate memory(?! in static TLS)|std::bad_alloc|budget leaves it on the host|the host's memory budget", re.I)


def memory_kills() -> int:
    """How many processes Linux has killed for lack of memory since it started; 0 where it does not say."""
    counts = Path("/proc/vmstat")
    found = re.search(r"^oom_kill (\d+)", counts.read_text(), re.M) if counts.exists() else None
    return int(found[1]) if found else 0


def shares() -> bool:
    """Does what runs now share its GPU: a development run or a check, whose times are never published? With no
    FIDOPT_DATA there is no case to run on: only the check of a synthetic pair comes here."""
    return "FIDOPT_DATA" not in os.environ or results() == development_results()


def exclusive(gpu: str) -> None:
    """Wait until no other process computes on the GPU: a run has it to itself or does not start (PROTOCOL.md, time and
    memory), unless it ``shares`` it. The wait is bounded: a GPU still taken after ``WAIT`` seconds stops the command."""
    if gpu == "cpu" or shares():
        return
    end, said = time.monotonic() + WAIT, False
    while others := _gpu_apps(gpu).keys() - drawing(gpu):
        if time.monotonic() > end:
            raise SystemExit(f"GPU {gpu} is used by process {', '.join(map(str, others))}: a run needs the GPU to itself")
        if not said:
            print(f"GPU {gpu} is used by process {', '.join(map(str, others))}: waiting for it, {WAIT // 60} min at most "
                  "(--gpu cpu runs on the CPU)", flush=True)
            said = True
        time.sleep(10)


def measure(arguments: list[str], environment: dict[str, str], log: Path, timeout: float, box: str | None = None,
            gpu: str = "cpu") -> tuple[int, dict]:
    """Run the command; its wall time and the peaks of RAM and GPU memory of its whole process tree, sampled twice a
    second: a peak does not outlive its process, and the peak is what says whether a case fits a machine. The run has
    its GPU to itself: another process on it stops the run, whose code is then ``SHARED``. What a launcher takes before the
    app starts, and its memory, are left out (launched). A run in the container
    ``box`` is measured on the container's processes, and the container is stopped however the wait ends: it outlives
    its client."""
    peaks, stop, shared, inside, late = {"ram_mb": 0.0, "vram_mb": 0.0}, threading.Event(), [False], [0], [0.0]
    start, kills = time.time(), memory_kills()
    with open(log, "w") as stream:
        process = subprocess.Popen(tied(arguments), env=environment, stdout=stream, stderr=subprocess.STDOUT)

        def sample() -> None:
            app = None
            while not stop.wait(0.5):
                try:
                    if box and not inside[0]:
                        found = subprocess.run(["docker", "inspect", "-f", "{{.State.Pid}}", box], capture_output=True, text=True).stdout.strip()
                        inside[0] = int(found) if found.isdigit() else 0
                    roots = [process.pid, *([inside[0]] if inside[0] else [])]
                    members = [member for root in roots for member in tree(root)]
                    if not app and not box and (app := launched(members, arguments)):
                        late[0], peaks["ram_mb"] = app.create_time() - members[0].create_time(), 0.0  # its launcher's alone until now
                    # another process on its GPU: the run's time and memory are not its own (a container's are, once it is found)
                    if sampled(members, "cpu" if box and not inside[0] else gpu, peaks, app):
                        shared[0] = True
                        kill(members)
                        return
                except psutil.Error:
                    return

        sampler = threading.Thread(target=sample, daemon=True)
        sampler.start()
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            code = OVERTIME
        finally:
            if process.poll() is None:  # out of time, or this command stopped
                with contextlib.suppress(psutil.Error):  # gone at that moment
                    kill(tree(process.pid))
            if box:
                subprocess.run(["docker", "kill", box], capture_output=True)
            stop.set()
            sampler.join(timeout=2)
    if code not in (0, OVERTIME) and memory_kills() > kills:
        code = NO_RAM
    return (SHARED if shared[0] else code), {"seconds": round(time.time() - start - late[0], 2), **{k: round(v) for k, v in peaks.items()}}


def _launch(method: str, inputs: list[str], work: Path, gpu: str, timeout: float, more: dict | None = None) -> tuple[int, dict, Path]:
    """The method's runner with these arguments and ``more`` in its environment, on the GPU given (or none): its exit
    code, its cost and its log. It writes in ``work`` alone (FIDOPT_WORK, which the sandbox reads), and runs with the GPU
    to itself: a run another process interrupted is run again once the GPU is free, three times at most."""
    image = container()
    arguments, environment = started(method, gpu, image)
    environment.update({"FIDOPT_WORK": str(work), **(more or {})})
    log = work.parent / f"{work.name}.log"
    for _ in range(3):
        exclusive(gpu)
        if not image:
            code, cost = measure(arguments + inputs, environment, log, timeout, gpu=gpu)
        else:
            box = f"fidopt-{uuid.uuid4().hex[:12]}"
            code, cost = measure(*contained(image, box, arguments + inputs, environment, work), log, timeout, box, gpu)
        if code != SHARED:
            break
        shutil.rmtree(work)  # what the stopped run left is not read as the next one's
        work.mkdir(parents=True)
    else:
        raise SystemExit(f"another process took GPU {gpu} during each of three runs of {method}: a run needs it to itself")
    for path in [work, *work.rglob("*")]:  # a link the app left would make fidopt read what it points to, the truth say, or write there
        if path.is_symlink():
            path.unlink()
    return code, cost, log


def limited(why: str, late: bool) -> str:
    """An error, after the limit of the method it tells of (published.LIMITS), if any: its time once ``late``, the RAM or
    the GPU's memory by its words."""
    from konfai.utils.vram import device_out_of_memory  # torch with it
    for limit, passed in ((published.TOO_LONG, late), (published.NO_RAM, REFUSED.search(why)), (published.TOO_LARGE, device_out_of_memory(why))):
        if passed:
            return f"{limit}: {why}"
    return why


def _failed(cost: dict, code: int, log: Path, timeout: float, what: str, output: str) -> tuple[dict, None]:
    """The cost of a run that returned nothing usable, and why: the timeout, or its log's first exception (the cause,
    which a wrapper's own error follows) and its last line."""
    from konfai.utils.vram import device_out_of_memory  # torch with it
    lines = log.read_text(errors="replace").strip().splitlines()
    # konfai-reg's own words after the app's error, which it does not repeat: where a work folder now gone was
    lines = lines[:next((i for i, line in enumerate(lines) if i and "its own error is printed above" in line), None)]
    raised = [line.strip() for line in lines if re.match(r"\s*[\w.]*(Error|Exception)\b", line)]
    tail = " | ".join(line[:200] for line in dict.fromkeys(raised[:1] + lines[-1:] if raised else lines[-3:]))  # each said from its start
    reason = limited(f"no {what} after {timeout:.0f} s", timeout >= TIMEOUT) if code == OVERTIME else tail or f"exit {code}, no {output}"
    said = [line[line.index(published.TOO_LARGE):] for line in lines if f"{published.TOO_LARGE}: " in line]
    last = [line.strip() for line in lines[-20:]] if code not in (0, OVERTIME) else []  # its last words
    refused, full = ([line for line in last if found(line)] for found in (REFUSED.search, device_out_of_memory))
    if code == EXIT_OUT_OF_MEMORY and said:  # both are KonfAI's: another program may leave with this code for its own reason
        reason = said[-1].strip()[:300]
    elif full:  # the authors' own tool, which leaves with a code of its own
        reason = f"{published.TOO_LARGE}: {full[-1][:200]}"
    if code == NO_RAM or refused:
        held = f"its processes held {cost.get('ram_mb', 0) / 1024:.1f} GiB of the machine's {psutil.virtual_memory().total / 2**30:.0f}"
        reason = ": ".join([published.NO_RAM, held, *(line[:200] for line in refused[-1:])])
    elif code in (-9, 137):  # SIGKILL, which the system did not count as its own (a memory watchdog, a person)
        reason = f"killed, most likely for lack of memory: {reason}"
    return {**cost, "error": reason}, None


def register(method: str, case: Case, work: Path, gpu: str, timeout: float) -> tuple[dict, sitk.Image | None]:
    """What the method's field on the case cost, and its grid, the field itself staying in ``work``; the cost and an error
    when it returns none. The zero field of a large case is on its coarsest level."""
    fixed = store.geometry(case.fixed)  # its grid alone: the method holds the image, not this process
    if method == "identity":
        return {}, fields.zero(large.grid(case.fixed, -1) if case.large else fixed)
    modalities = descriptor(case.dataset)["modalities"]
    images = [str(path or "") for path in (case.fixed, case.moving, case.fixed_mask, case.moving_mask)]
    rigid = {"FIDOPT_REGISTRATION": "rigid"} if descriptor(case.dataset).get("rigid") else {}
    masks = images[2:] if any(images[2:]) and takes(method, 4) else ["", ""]
    code, cost, log = _launch(method, [*images[:2], str(work), *modalities, *masks], work, gpu, timeout, rigid)
    if code == 0 and (work / "DVF.mha").exists():
        try:
            return cost, fields.check(work / "DVF.mha", fixed, coarse=case.large)
        except (ValueError, RuntimeError, KonfAIError) as error:  # the last two: a file SimpleITK or KonfAI cannot read
            return {**cost, "error": str(error)[-300:]}, None
    return _failed(cost, code, log, timeout, "field", "DVF.mha")


def channels(path, have: list[str], want: list[str], folder: Path) -> Path:
    """What a method reads of a multi-channel image: the channels it names (``want``, of the image's ``have``), in its
    order, written as NIfTI in ``folder``, one channel as a scalar image; the image as it is when it reads them all."""
    if not have or not want or list(want) == list(have):  # a method that names no channels reads the image as it is
        return path
    image, out = store.read(path), folder / f"{'_'.join(want)}.nii.gz"
    folder.mkdir(parents=True, exist_ok=True)
    picked = [sitk.VectorIndexSelectionCast(image, have.index(name)) for name in want]
    sitk.WriteImage(picked[0] if len(picked) == 1 else sitk.Compose(picked), str(out))
    return out


def takes(method: str, count: int) -> bool:
    """Whether the method's app.json declares ``count`` inputs: konfai-apps refuses one it does not declare."""
    return len(json.loads(_manifest(method).read_text()).get("inputs", {})) >= count


def _on_image(method: str, case: Case, work: Path, gpu: str, timeout: float, modalities: list[str], what: str,
              output: str) -> tuple[dict, sitk.Image | None]:
    """The method's runner on a segmentation or synthesis case: its image (the channels the method reads), the folder,
    the modalities, and the dataset's mask when the app's app.json declares a second input. ``output``, the file it
    takes back, with what it cost; the cost and an error when it cannot be scored."""
    given = work.parent / f"{work.name}_inputs"
    image = channels(case.image, descriptor(case.dataset).get("channels", []), method_info(method).get("channels", []), given)
    mask = case.mask if case.mask and takes(method, 2) else ""
    code, cost, log = _launch(method, [str(image), str(work), *modalities, str(mask)], work, gpu, timeout)
    if code or not (work / output).exists():
        return _failed(cost, code, log, timeout, what, output)
    labels = output == "SEG.nii.gz"
    try:
        result = store.read(work / output, None if labels else sitk.sitkFloat32)
    except (ValueError, RuntimeError) as error:  # RuntimeError: a file SimpleITK cannot read
        return {**cost, "error": str(error)[-300:]}, None
    error = _unfit(result, case, output, labels)
    return ({**cost, "error": error}, None) if error else (cost, result)


def segment(method: str, case: Case, work: Path, gpu: str, timeout: float) -> tuple[dict, sitk.Image | None]:
    """The method's label map on the case, written in the dataset's label ids: the contract gives the image, the
    folder, the modality and the mask, and takes back SEG.nii.gz in the method's own ids, which its app.json names
    (``terminology``); the names are matched with the dataset's (structures.match) and the map rewritten. A structure
    the method does not produce is background, and scores 0. An app that names no terminology is not run."""
    from ..corpus import structures
    if not (terminology := method_info(method).get("labels")):  # its label ids could not be named
        return {"error": f"{method}: its app.json names no terminology, the ids and names of the structures it writes"}, None
    cost, prediction = _on_image(method, case, work, gpu, timeout, descriptor(case.dataset)["modalities"][:1], "segmentation", "SEG.nii.gz")
    if prediction is None:
        return cost, None
    values, matches = sitk.GetArrayFromImage(prediction).astype(np.int64), structures.match(descriptor(case.dataset)["truth"]["labels"], terminology)
    if unnamed := sorted({*np.unique(values).tolist()} - {0, *map(int, terminology)}):
        print(f"{method}: its map holds {', '.join(map(str, unnamed[:5]))}{' ...' * (len(unnamed) > 5)}, which its terminology does not name: not scored", file=sys.stderr)
    remapped = sitk.GetImageFromArray(structures.remap(values, matches).astype(np.int32))
    remapped.CopyInformation(prediction)
    sitk.WriteImage(remapped, str(work / "SEG.nii.gz"))  # kept in the dataset's ids
    return cost, remapped


def synthesize(method: str, case: Case, work: Path, gpu: str, timeout: float) -> tuple[dict, sitk.Image | None]:
    """The method's synthetic image on the case: the contract gives the image, the folder, the source and the target
    modalities and the mask, and takes back SYN.nii.gz on the image's grid, in the target modality's units. ``identity``
    is the source as given, in its own units; of a source of several sequences, the first the descriptor names."""
    if method == "identity":
        image = store.read(case.image)
        first = sitk.VectorIndexSelectionCast(image, 0) if image.GetNumberOfComponentsPerPixel() > 1 else image
        return {}, sitk.Cast(first, sitk.sitkFloat32)
    return _on_image(method, case, work, gpu, timeout, descriptor(case.dataset)["modalities"], "synthetic image", "SYN.nii.gz")


def _unfit(result: sitk.Image, case: Case, name: str, labels: bool = False) -> str | None:
    """Why a label map (``labels``) or a synthetic image cannot be scored: off the case image's grid; for a label map,
    a value that is not a label (label_map_flaw), for an image other channels than the target's or a value that float32
    cannot hold."""
    if error := fields.off_grid(result, store.geometry(case.image), name):
        return error
    values, channels = sitk.GetArrayViewFromImage(result), result.GetNumberOfComponentsPerPixel()
    if labels and channels != 1:
        return f"{name} has {channels} channels, a label map has one"
    if labels:
        return f"{name} is not a label map: {flaw}" if (flaw := label_map_flaw(values)) else None
    if channels != (asked := store.channels(case.target)):
        return f"{name} has {channels} channels for the target's {asked}"
    return None if np.isfinite(values).all() else f"{name} holds non-finite values"


def submitted(case: Case, folder: Path, voxels: bool) -> tuple[dict, sitk.Image | None]:
    """The result someone computed for the case, <folder>/<case>.nii.gz (a case <pair>/<side> as <pair>__<side>): a
    registration's field, or with ``voxels`` a Learn2Reg displacement (voxels along the index axes, as [i, j, k, 3],
    [i, j, 2] in 2D, or as a vector image); a segmentation's label map in the dataset's label ids (``truth.labels``) or a synthesis's
    image in the target modality, either on the case image's grid."""
    path, kind = folder / f"{case.slug}.nii.gz", task(descriptor(case.dataset))
    if not path.exists():
        return {"error": f"no {RESULTS[kind]} submitted"}, None
    try:
        if kind != "registration":
            result = store.read(path, None if kind == "segmentation" else sitk.sitkFloat32)  # a label map as it is stored
            if error := _unfit(result, case, path.name, labels=kind == "segmentation"):
                raise ValueError(error)
            return {}, sitk.Cast(result, sitk.sitkInt32) if kind == "segmentation" else result
        fixed = store.geometry(case.fixed)
        if not voxels:
            return {}, fields.read(path, fixed, coarse=case.large)
        if case.large:  # on a grid of its own: in voxels of which grid?
            raise ValueError(f"{path}: a large case takes a field in mm, not in voxels.")
        image = store.read(path)
        n, array = fixed.GetDimension(), sitk.GetArrayFromImage(image).T  # (i, j, k, 3) for a 4D file, (3, i, j, k) for a vector image
        array = array if image.GetDimension() > n else np.moveaxis(array, 0, -1)
        if array.shape != (*fixed.GetSize(), n):
            raise ValueError(f"{path}: a displacement of shape {(*fixed.GetSize(), n)} is expected, got {array.shape}.")
        return {}, fields.from_voxels(array, fixed)
    except (ValueError, RuntimeError) as error:
        return {"error": str(error)[-300:]}, None


def provenance(app: str) -> dict:
    """What a row keeps of the code an app ran as, where it can be read: the commit of the app's Hugging Face repository
    its cases run (``app_revision``, commit) and the version of KonfAI. Nothing for an app from a folder (FIDOPT_APPS),
    whose digest the row keeps (``apps``, configured)."""
    if _local(app):
        return {}
    found = {"app_revision": commit(app)}
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        found["konfai"] = asked("-c", "import konfai; print(konfai.__version__)", capture_output=True, text=True,
                                timeout=120, check=True).stdout.strip()
    return found


def stamp(folder: Path) -> str | None:
    """A digest of a folder's files, their sizes and times (Python's caches left out)."""
    files = sorted((str(p.relative_to(folder)), p.stat().st_size, p.stat().st_mtime_ns) for p in folder.rglob("*")
                   if p.is_file() and "__pycache__" not in p.parts)
    return hashlib.sha256(json.dumps(files).encode()).hexdigest()[:16] if files else None


def built(case: Case) -> str | None:
    """What the case was built as (corpus.builds); for a case the repository records nothing of (a development pair
    added on this machine), a digest of its files."""
    if recorded := builds(case.dataset, [case.name])[case.name]:
        return recorded
    return f"local-{digest}" if (digest := stamp(case.folder)) else None


def work_folder(machine: str, method: str, dataset: str, configuration: dict) -> str:
    """Where a run keeps its work until it is scored. A run interrupted before that resumes from it, so another
    configuration gets another folder. The method by its folder's name (corpus.slug): a # in a path reads as a URL
    fragment (zarr)."""
    tag = f"__{hashlib.sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest()[:12]}" if configuration else ""
    return f"{machine}__{slug(method)}__{dataset}{tag}"


@contextlib.contextmanager
def alone(kept: Path):
    """Wait until no other command runs the line whose work is kept there: two of them would each delete the other's."""
    kept.parent.mkdir(parents=True, exist_ok=True)
    with open(f"{kept}.lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"another command runs this line, with its work in {kept}: waiting for it", flush=True)
            fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def run(method: str, dataset: str, names: list[str] | None, gpu: str, machine: str, timeout: float,
        source: Path | None = None, voxels: bool = False, again: bool = False, protocol: str | None = None) -> tuple[Path, str]:
    """Append the missing cases to results/<machine>/<method>/<dataset>.json (the method by its folder's name,
    corpus.slug), and run again a case whose row comes
    from another build of it (``built``) or another configuration (``configured``). The fields are computed (or, with
    ``source``, read from that folder) case by case and kept under $FIDOPT_WORK, then the dataset is evaluated in
    one run and the rows written; a run interrupted before that resumes from the fields it kept, and a failed case is
    a row too, unless no case asked for has a result: then nothing is recorded, and the command stops.
    With ``again``, every case asked for runs again, its row and what an interrupted run kept of it dropped: the method
    may have changed since. A prompted method runs under one ``protocol`` of its own (prompted.py), its rows in
    ``<dataset>.<protocol>.json``. Returns where the rows are, and which cases asked for failed, in words ("" when none did)."""
    configuration = configured(method)
    kept = (Path(os.environ.get("FIDOPT_WORK", tempfile.gettempdir())) / "fidopt-runs"
            / work_folder(machine, method, published.named(dataset, protocol), configuration))
    with alone(kept):
        return _run(method, dataset, names, gpu, machine, timeout, source, voxels, again, protocol, configuration, kept)


def _run(method: str, dataset: str, names: list[str] | None, gpu: str, machine: str, timeout: float, source: Path | None,
         voxels: bool, again: bool, protocol: str | None, configuration: dict, kept: Path) -> tuple[Path, str]:
    """``run`` under ``configuration``, its work in ``kept``."""
    if protocol not in ([None] if source or not described(method) else prompted.protocols(method) or [None]):
        raise SystemExit(f"{method} runs under {', '.join(prompted.protocols(method)) or 'no protocol'}, not {protocol}")
    if protocol and container():
        raise SystemExit(f"{method}: a prompted session is not contained yet")
    if not source and (why := refusal(method, dataset)):
        raise SystemExit(f"{method} does not apply to {dataset}: {why}")
    path = results() / machine / slug(method) / f"{published.named(dataset, protocol)}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not os.access(path.parent, os.W_OK):  # before the first case, not once they are scored
        raise SystemExit(f"{path.parent} is closed to writing: its rows could not be kept")
    if path.exists():
        rows = written(path)
    else:  # a method and machine's rows carry on from what they published on the test cases: a published case is not run again
        held = published.rows(dataset, protocol).get((method, machine), {})
        rows = [held[case] for case in descriptor(dataset)["cases"] if case in held] if held else []
    task, wanted = prompted.task(protocol) if protocol else of(descriptor(dataset)), present(dataset, names)
    if (stray := [c.name for c in wanted if c.folder.parent.name in ("development", "train")]) and results() != development_results():
        raise SystemExit(f"{', '.join(stray[:5])}: not test cases of {dataset}, whose rows are the benchmark's; a development "
                         "case runs with --dev, its rows apart")
    now = {case.name: built(case) for case in wanted}
    known = described(method)
    version = method_info(method).get("version") if known else None
    through = command(method)[1].get("FIDOPT_APP") if known else None  # the app that produces the rows, if one does
    defined = {k: v for k, v in (("version", version), ("app", through)) if v} | (provenance(through) if through else {})
    done = set() if again else {row["case"] for row in rows if reusable(row, now.get(row["case"]), configuration, defined)}
    scratch = kept.parents[1]
    pending = [case for case in wanted if case.name not in done]
    if through and not pending:
        print(f"nothing to run: the {len(wanted)} cases asked for have their rows, of this version of {method}")
    if source and not any((source / f"{case.slug}.nii.gz").exists() for case in wanted):
        raise SystemExit(f"no file of {dataset}'s cases in {source}: one <case>.nii.gz a case, {wanted[0].slug}.nii.gz say")
    if again:  # what an interrupted run kept of a case goes: the method may have changed since
        for case in pending:
            shutil.rmtree(kept / case.slug, ignore_errors=True)
    if source:  # a file no case is named after would be left out without a word
        known_cases = {name.replace("/", "__") for split in ("cases", "development") for name in descriptor(dataset).get(split, [])}
        if stray := sorted(p.name for p in source.iterdir() if p.is_file() and p.name.removesuffix(".nii.gz") not in known_cases | {c.slug for c in wanted}):
            print(f"{source}: {', '.join(stray[:5])}{' ...' * (len(stray) > 5)}: not the name of a case of {dataset}, left out "
                  f"(one <case>.nii.gz a case, {wanted[0].slug}.nii.gz say)", file=sys.stderr)
    costs: dict[str, dict] = {}
    unknown = set()  # the values of label maps scored from elsewhere that the dataset does not name
    # an app's first run on a machine fetches its code, its weights and its environment: once, on a case, not timed
    app = None if source or container() or not known else through
    warm = scratch / "fidopt-warm" / hashlib.sha1(app.encode()).hexdigest()[:16] if app else None
    for number, case in enumerate(pending, 1):
        work = kept / case.slug
        if (work / "cost.json").exists() and (work / task.output).exists():  # computed by a run interrupted before its evaluation: of this build and method?
            cost = json.loads((work / "cost.json").read_text())
            if (cost.pop("_built", None), cost.pop("_defined", None)) == (now[case.name], defined) and "error" not in cost:  # a failure is tried again
                costs[case.name] = cost
                continue
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        if warm and not warm.exists():
            task.produce(method, case, work, gpu, timeout)
            warm.parent.mkdir(exist_ok=True)
            warm.write_text(app)
            shutil.rmtree(work)
            work.mkdir(parents=True)
        cost, field = submitted(case, source, voxels) if source else task.produce(method, case, work, gpu, timeout)
        if case.large and (case.labels or case.other_labels):  # the level its labels are scored at, the same for every method
            cost["labels_level"] = large.labels_level(case)
        if field is not None:
            if not (work / task.output).exists():  # the zero field, or a field read from elsewhere
                sitk.WriteImage(field, str(work / task.output))
            cost["spacing"] = [round(s, 6) for s in field.GetSpacing()]
            if source and task is TASKS["segmentation"]:
                unknown |= {*np.unique(sitk.GetArrayViewFromImage(field)).tolist()} - {0, *map(int, descriptor(dataset)["truth"]["labels"])}
        else:
            (work / task.output).unlink(missing_ok=True)
        log = kept / f"{case.slug}.log"
        if "error" in cost and log.exists():  # a failure is what has to be read
            (scratch / "fidopt-logs").mkdir(exist_ok=True)
            log = log.replace(scratch / "fidopt-logs" / f"{slug(method)}__{dataset}__{case.slug}.log")
        (work / "cost.json").write_text(json.dumps({**cost, "_built": now[case.name], "_defined": defined}))
        costs[case.name] = cost
        if through and not source:  # a run of an hour says where it is
            print(f"{number}/{len(pending)} {case.name}: " + (f"FAILED {cost['error']}" + (f" (its log: {log})" if log.exists() else "") if "error" in cost else f"{cost.get('seconds', 0):.0f} s"), flush=True)
        errors = [c.get("error") for c in costs.values()]
        refused = errors[0] and "--set" in errors[0]  # konfai-apps refuses a setting the app does not have: on every case
        if again and not source and (refused or (len(errors) == 3 and len(set(errors)) == 1 and published.broken(cost))):
            shutil.rmtree(kept, ignore_errors=True)
            raise NothingRecorded(f"{'stopped' if refused else 'the same failure on the first three cases, stopped'}, nothing recorded: {errors[0]}")
    if unknown:
        print(f"{source}: its maps hold {', '.join(map(str, sorted(unknown)[:5]))}{' ...' * (len(unknown) > 5)}, which {dataset} does not name: not scored. Its "
              "label ids are " + ", ".join(f"{k} {name}" for k, name in descriptor(dataset)["truth"]["labels"].items()), file=sys.stderr)
    outputs = {case: kept / case.slug / task.output for case in pending if (kept / case.slug / task.output).exists()}
    if outputs:
        print(f"scoring {method} on {len(outputs)} case{'s' * (len(outputs) > 1)}", flush=True)
    scored, record = task.evaluate(dataset, outputs, gpu) if outputs else ({}, "")
    # a segmentation's case may hold none of the structures, and score nothing; a registration's always holds its reference
    if lost := [name for name, row in scored.items() if task is TASKS["registration"] and any(np.isnan(row.get(m) or 0) for m in ("dice", "tre"))]:
        raise SystemExit(f"{dataset}/{lost[0]} gives no score, nothing recorded: its reference is empty, or a file of the case is missing or "
                         f"damaged. fidopt verify {dataset}{' --dev' * (results() == development_results())} says which, fidopt get brings it back")
    truth_version = truth.current(descriptor(dataset))  # the truth these rows are scored against (truth.py)
    from ..boards.tables import annotated, covered, on_own  # not at the top: tables reads run's
    own = covered(method, dataset, scored) if task is TASKS["segmentation"] else None  # not a protocol's
    if source and own is not None and not own:  # scored on no structure, the line would stand beside the others with a Dice of 0
        shutil.rmtree(kept, ignore_errors=True)
        raise NothingRecorded(f"no map in {source} holds a structure of {dataset}, nothing recorded: its label ids are "
                              + ", ".join(f"{k} {name}" for k, name in descriptor(dataset)["truth"]["labels"].items()))
    for case in pending:
        row = {"case": case.name, **costs[case.name], **scored.get(case.name, {}), **({"built": now[case.name]} if now[case.name] else {}), **configuration}
        row.update(**defined, **({"truth": truth_version} if truth_version else {}),
                   fidopt=__version__, date=datetime.date.today().isoformat())
        # scored on the structures the method writes, as its board line; the file keeps what the truth does not annotate, a list that may be corrected
        whole, row = (on_own(r, own) if own is not None else r for r in (row, annotated(row, descriptor(dataset))))
        rows = [r for r in rows if (r["case"], r.get("set")) != (case.name, row.get("set"))] + [whole]  # other settings' rows kept
        shown = [f"{k} {100 * row[k]:.4g}%" if k.startswith("folds") else f"{k} {row[k]:.4g}" for k in published.NUMBERS
                 if isinstance(row.get(k), (int, float))]  # the numbers a row holds, as the board shows them; the whole row is in its file
        print(f"{settings(method, row.get('set'))} on {dataset}/{case.name}{f' ({protocol})' * bool(protocol)}: " + (f"FAILED {row['error']}" if "error" in row else ", ".join(shown))
              + (f"; {row['step_errors']} (its log: {scratch / 'fidopt-logs' / f'{slug(method)}__{dataset}.session.log'})" if "step_errors" in row else ""), flush=True)
        try:  # the site's result image, where FIDOPT_RESULT_IMAGES names a folder, a protocol's under its board's name
            previews.result(row, case, method, published.named(dataset, protocol), machine, kept / case.slug / task.output)
        except Exception as error:  # an image for the site never costs the row
            print(f"no result image for {case.name}: {error}", flush=True)
    ours = lambda r, cases=now: r["case"] in cases and r.get("set") == configuration.get("set")
    if path.exists():  # another run of the line may have ended since this one started: its rows are kept
        fresh = {case.name for case in pending}
        rows = [r for r in json.loads(path.read_text()) if not ours(r, fresh)] + [r for r in rows if ours(r, fresh)]
    # a row of a case not rebuilt since holds for the current truth too (a new version rebuilds the cases it changes)
    carried = [r for r in rows if truth_version and r.get("truth") != truth_version and r.get("built") and r["built"] == now.get(r["case"])]
    for row in carried:
        row["truth"] = truth_version
    # no result on any case asked for, with these settings: nothing is recorded, the rows it had are kept
    mine = [r for r in rows if ours(r)]
    failed = bool(pending) and all(published.broken(r) for r in mine)
    if (pending or carried) and not failed:
        (part := path.with_suffix(".part")).write_text(json.dumps(rows, indent=1) + "\n")
        part.replace(path)  # whole, for another run that reads it now
    if record and not failed:  # how the rows were scored: KonfAI's resolved Evaluation.yml of the latest run, beside them
        path.with_name(f"{path.stem}.evaluation.yml").write_text(record)
    shutil.rmtree(kept, ignore_errors=True)
    if failed:
        raise NothingRecorded(f"failed on every case, nothing recorded: {mine[-1]['error']}")  # this run's, the last merged
    lost = [r["case"] for r in mine if "error" in r or "step_errors" in r]
    return path, f"{len(lost)} of {len(mine)} cases failed: {', '.join(lost[:5])}{' ...' * (len(lost) > 5)}" if lost else ""


@dataclass(frozen=True)
class Task:
    """A task: what a method returns on a case, how it is produced and how it is scored."""
    output: str  #: the file a method's result is kept under, on the case's grid
    produce: Callable[[str, Case, Path, str, float], tuple[dict, sitk.Image | None]]  #: the result on a case, its cost
    evaluate: Callable[[str, dict[Case, Path], str], tuple[dict[str, dict], str]]  #: the rows of a dataset's results


TASKS = {
    "registration": Task("DVF.mha", register, evaluation.evaluate_registration),
    "segmentation": Task("SEG.nii.gz", segment, evaluation.evaluate_segmentation),
    "synthesis": Task("SYN.nii.gz", synthesize, evaluation.evaluate_synthesis),
}


def of(info: dict) -> Task:
    """The task a descriptor names."""
    return TASKS[task(info)]
