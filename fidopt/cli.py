"""fidopt: build and verify the corpus, run or score a method, check its convention, print or publish the boards."""
import argparse
import difflib
import json
import os
import shutil
import signal
import socket
import sys
from pathlib import Path

from . import __version__
from .corpus import datasets, results

# a shell that hid every GPU (CUDA_VISIBLE_DEVICES set and empty) keeps them hidden: --gpu then defaults to the CPU
GPU = "cpu" if os.environ.get("CUDA_VISIBLE_DEVICES") == "" else "0"


def on_development(dataset: str, wanted: list[str] | None = None) -> list[str]:
    """Point the corpus and the results at the dataset's development cases and return them, or those of them
    ``wanted``: scored apart from the benchmark's rows, as tune does, no result image sent to the site, and a
    registration's zero field scored again first, the reference its lines are ranked against."""
    from .corpus import descriptor, task
    from .run import run
    from .tune import development, pairs_of
    os.environ["FIDOPT_DATA"], os.environ["FIDOPT_RESULTS"] = str(development()), str(development() / "results")
    os.environ.pop("FIDOPT_RESULT_IMAGES", None)
    if not (cases := pairs_of(dataset)):  # an empty list would mean the test cases to run()
        raise SystemExit(f"{dataset} has no development cases")
    if outside := sorted(set(wanted or []) - set(cases)):
        raise SystemExit(f"not development cases of {dataset}: {', '.join(outside)}")
    cases = wanted or cases
    if task(descriptor(dataset)) == "registration":
        run("identity", dataset, cases, "cpu", "none", 0, again=True)  # the zero field launches nothing: no timeout
    return cases


def build_whole(dataset: str, source: Path, names: list[str], layout: dict | None, dev: bool, nifti: bool) -> None:
    """Build the cases one by one; a case whose build stops is removed, so that a case folder there is a whole case."""
    from .build import build
    from .corpus import root
    for name in names:
        try:
            build(dataset, source, [name], False, layout, dev, nifti)
        except BaseException:
            shutil.rmtree(root() / dataset / name, ignore_errors=True)
            raise


def get(dataset: str, count: int | None = None, train: bool = False, avoid: Path | None = None,
        skip_shared: bool = False) -> None:
    """Download, prepare and build the dataset's development cases into $FIDOPT_DEV, by its own prepare.py, where the
    descriptor says the script fetches what it prepares (``source.fetch``: ``prepare.py RAW OUT [CASE ...]``, OUT the
    folder it writes one folder a case into, RAW one it keeps what it downloads in). Never a test case: their truth
    stays hidden. With ``count``, the development cases are first brought up on this machine
    (tune.grow); with ``train``, the cases a method may train on are built instead, into $FIDOPT_TRAIN
    (tune.trainable, ``avoid`` naming the cases that share a subject with a test or development case). Both choose
    from the provider's cases, which prepare.py --pool lists. A case already built is kept."""
    import subprocess  # nosec B404
    import tempfile

    from .corpus import REPOSITORY, descriptor, labels_step, root, shared, standard_prepare
    from .tune import development, grow, keep, pairs_of, trainable, training, warn_shared
    info = descriptor(dataset)
    if "from" in info:  # its cases are another dataset's
        return get(info["from"]["dataset"], count, train, avoid, skip_shared)
    script = REPOSITORY / "datasets" / dataset / info["source"].get("prepare", "prepare.py")
    if not info["source"].get("fetch") or info.get("access", "open") != "open":
        raise SystemExit(f"{dataset} is not fetched by a command yet. Its data: {', '.join(info.get('origin', [])[:2])} "
                         f"(access: {info.get('access', 'open')}). {script} says how to prepare it; then fidopt build "
                         f"{dataset} --from OUT --dev.")
    if train and avoid is None:
        raise SystemExit("--train goes with --avoid FILE: the cases that share a subject with a test or development case, "
                         "one a line (an empty file when none does)")
    print(f"{dataset}: {info.get('licence', info.get('spdx'))}. You download it from its provider, under that licence.", flush=True)
    # absolute: prepare.py runs in its own folder, and reads OUT and RAW from there
    work = Path(os.environ.get("FIDOPT_WORK", tempfile.gettempdir())).resolve() / "fidopt-prepared" / dataset
    out, raw, pool = work / "out", work / "raw", work / "pool"
    for folder in (out, pool):  # what a stopped run prepared goes; what it downloaded (RAW) stays, to be read again
        shutil.rmtree(folder, ignore_errors=True)

    def prepare(*last: str) -> None:
        raw.mkdir(parents=True, exist_ok=True)
        done = subprocess.run([sys.executable, str(script), *last], cwd=script.parent, stderr=subprocess.PIPE,  # nosec B603
                              text=True)
        sys.stderr.write(done.stderr)
        if done.returncode:
            optional = "ModuleNotFoundError" in done.stderr  # a module of the extra
            raise SystemExit(f"{dataset}: {script.name} stopped" + (", pip install 'fidopt[prepare]'" if optional else ""))

    if count or train:
        if not standard_prepare(script):  # --pool OUT lists every case the provider holds only in the one interface
            raise SystemExit(f"{dataset}: its prepare.py does not have the one interface yet (CONTRIBUTING.md, \"Build\"): "
                             "it cannot list the provider's cases for --count or --train")
        prepare("--pool", str(pool))
    os.environ["FIDOPT_DATA"] = str(training() if train else development())
    listed = [p.name for p in pool.iterdir() if p.is_dir()] if count or train else []
    avoided = (avoid.read_text().split() if avoid else []) + (list(shared(dataset, listed)) if skip_shared else [])
    if train:
        names = trainable(dataset, listed, avoided)
    else:
        names = grow(dataset, pool, count, avoided) if count else pairs_of(dataset)
    if not skip_shared:
        warn_shared(dataset, names)
    todo = [c for c in names if not (root() / dataset / c).exists()]
    if todo:
        prepare(str(raw), str(out), *todo)
        if labels_step(script):
            prepare("--labels", str(out), *todo)
        # development and training cases are laid out as the development split is, when it comes from elsewhere
        build_whole(dataset, out, todo, info.get("development_source", {}).get("layout"), not train, False)
    if count and not train:
        keep(dataset, names)  # listed once built
    shutil.rmtree(work, ignore_errors=True)
    print(f"{dataset}: {len(todo)} cases built in {root() / dataset}, {len(names) - len(todo)} already there")


def dataset_name(name: str) -> str:
    """A dataset of the corpus. A name that is none is refused with the closest ones, not with the list of all."""
    known = datasets()
    if name in known:
        return name
    close = difflib.get_close_matches(name, known, n=3)
    raise argparse.ArgumentTypeError(f"no dataset {name!r}: " + (f"did you mean {', '.join(close)}?" if close else
                                                                 "fidopt datasets lists them"))


def main() -> None:
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # a stop runs the finally blocks: a container is not left running
    parser = argparse.ArgumentParser(prog="fidopt", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    host = socket.gethostname()  # a machine's folder of results/ names the hosts it is in its machine.json
    machine = os.environ.get("FIDOPT_MACHINE") or next((p.parent.name for p in sorted(results().glob("*/machine.json"))
                                                         if host in json.loads(p.read_text()).get("hostnames", [])), host)

    p = commands.add_parser("datasets", help="List the datasets: task, test and development cases, licence, title.")
    p.add_argument("--task", choices=("registration", "segmentation", "synthesis"), help="only the datasets of this task")
    p.add_argument("--json", action="store_true", help="every field of the list as JSON, for an agent to read")

    p = commands.add_parser("get", help="Download, prepare and build a dataset's development cases into $FIDOPT_DEV, "
                                        "or with --train the cases a method may train on; never a test case.")
    p.add_argument("dataset", type=dataset_name, metavar="DATASET")
    p.add_argument("--count", type=int, metavar="N",
                   help="bring the development cases up to N on this machine first (fidopt build --dev --count)")
    p.add_argument("--train", action="store_true",
                   help="the cases a method may train on instead, into $FIDOPT_TRAIN: neither test, development, held out "
                        "nor in --avoid (fidopt build --train)")
    p.add_argument("--avoid", type=Path, metavar="FILE",
                   help="the cases that share a subject with a test or development case, one a line: required by --train")
    p.add_argument("--skip-shared", action="store_true",
                   help="with --count or --train: leave out the cases that share a subject with a test case, which are "
                        "otherwise given with a warning (the descriptor's shared_subjects)")

    p = commands.add_parser("build", help="Build a dataset's cases of the corpus from a prepared folder.")
    p.add_argument("dataset", type=dataset_name, metavar="DATASET")
    p.add_argument("--from", dest="source", type=Path, required=True, help="the folder that holds one folder per case")
    p.add_argument("--case", action="append", help="these cases instead of the dataset's test cases (repeatable)")
    p.add_argument("--record", action="store_true", help="write the dataset's checksums into the repository")
    p.add_argument("--dev", action="store_true", help="the dataset's development pairs instead, into $FIDOPT_DEV")
    p.add_argument("--count", type=int, metavar="N",
                   help="with --dev: bring the development pairs up to N from the cases of --from, the test cases left as they are")
    p.add_argument("--avoid", type=Path, metavar="FILE",
                   help="with --count or --train: cases that may not become development or training, one a line (a test patient's other scans)")
    p.add_argument("--train", action="store_true",
                   help="the cases of --from a method may train on instead, into $FIDOPT_TRAIN: neither test, development, held out nor in --avoid")
    p.add_argument("--skip-shared", action="store_true",
                   help="with --count or --train: leave out the cases that share a subject with a test case, which are "
                        "otherwise given with a warning (the descriptor's shared_subjects)")
    p.add_argument("--nifti", action="store_true", help="leave the images as NIfTI instead of writing their OME-Zarr stores")

    p = commands.add_parser("convert", help="Rewrite a dataset built as NIfTI as OME-Zarr, in place, each image checked.")
    p.add_argument("dataset", nargs="+", type=dataset_name, metavar="DATASET")
    p.add_argument("--record", action="store_true", help="write the dataset's checksums into the repository")
    p.add_argument("--dev", action="store_true", help="the dataset's development pairs instead, in $FIDOPT_DEV")

    p = commands.add_parser("check-start", help="Hold the start of a dataset's built pairs against their truth, in place: each "
                                                 "pair checked once, its start redone from the truth's translation where it is far from it.")
    p.add_argument("dataset", nargs="+", type=dataset_name, metavar="DATASET")
    p.add_argument("--record", action="store_true", help="write the dataset's checksums into the repository")
    p.add_argument("--dev", action="store_true", help="the dataset's development pairs instead, in $FIDOPT_DEV")

    p = commands.add_parser("draw", help="Draw a dataset's test cases with its descriptor's seed, and write them into it.")
    p.add_argument("dataset", type=dataset_name, metavar="DATASET")
    p.add_argument("--from", dest="source", type=Path, required=True, help="the folder that holds one folder per case")
    p.add_argument("--development", type=int, metavar="N",
                   help="bring the development cases up to N instead, leaving the test cases as they are")
    p.add_argument("--avoid", type=Path, metavar="FILE",
                   help="with --development: cases that may not become development, one a line (a test patient's other scans)")

    p = commands.add_parser("verify", help="Check the corpus against the repository's checksums.")
    p.add_argument("dataset", nargs="*", type=dataset_name, metavar="DATASET", help="default: every dataset")
    p.add_argument("--dev", action="store_true", help="the development pairs in $FIDOPT_DEV instead")

    scouting = argparse.ArgumentParser(add_help=False)  # KonfAI Scout on the scored outputs (scout.py), for run and tune
    scouting.add_argument("--scout", metavar="PROVIDER[:MODEL]",
                          help="also inspect each scored output with KonfAI Scout (anthropic, openai, claude-code, codex or mock, "
                               "the model after a colon); the reports go beside the rows, a test case's without its truth")
    scouting.add_argument("--scout-allow-cloud", action="store_true", help="let Scout send images of the cases to a cloud API (refused otherwise)")
    scouting.add_argument("--scout-max-calls", type=int, default=40, help="the calls an inspection may make to explore (default: 40)")
    scouting.add_argument("--scout-base-url", help="an OpenAI-compatible server for --scout openai (a local vision model)")

    p = commands.add_parser("run", help="Run a method on a dataset's cases and score it.", parents=[scouting])
    p.add_argument("method", help="methods/<name>, <name>@<variant>, or identity")
    p.add_argument("dataset", type=dataset_name, metavar="DATASET")
    p.add_argument("--case", action="append", help="these cases instead of the dataset's test cases (repeatable)")
    p.add_argument("--gpu", default=GPU, help="the GPU the method may use, or 'cpu' (default: 0, or cpu when CUDA_VISIBLE_DEVICES is empty)")
    p.add_argument("--machine", default=machine, help=f"results/<machine>/ (default: $FIDOPT_MACHINE, else the folder whose machine.json lists this host, else {machine})")
    p.add_argument("--timeout", type=float, default=3600, help="seconds a case may take (default: 3600)")
    p.add_argument("--images", action="store_true",
                   help="also run again the cases whose preview image is missing in $FIDOPT_PREVIEWS, and replace their row")
    p.add_argument("--app", action="store_true",
                   help='run its KonfAI app even while its method.json says "adapter": true, to hold the app to the '
                        "adapter's rows (with a $FIDOPT_RESULTS of its own)")
    p.add_argument("--dev", action="store_true",
                   help="the development cases in $FIDOPT_DEV instead, as often as needed: the rows go to "
                        "$FIDOPT_DEV/results/, never among the benchmark's, and the development board is printed")

    p = commands.add_parser("submit", help="Send results to a scoring server for a test line (submit.py).")
    p.add_argument("method", help="the name of the method on the boards")
    p.add_argument("dataset", type=dataset_name, metavar="DATASET")
    p.add_argument("--outputs", "--fields", dest="fields", type=Path, required=True,
                   help="the folder that holds one <case>.nii.gz a test case: a field in mm, a label map in the dataset's "
                        "label ids, or a synthetic image")
    p.add_argument("--server", default="http://127.0.0.1:8000", help="the scoring server (default: %(default)s)")
    p.add_argument("--resume", metavar="ID", help="send the files of this submission that the server does not hold yet")

    p = commands.add_parser("server", help="Serve test lines for results computed elsewhere (server.py).")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--gpu", default="cpu", help="the GPU the evaluation may use, or 'cpu' (default)")

    p = commands.add_parser("score", help="Score results computed elsewhere, one file a case: accuracy only, results/submitted/.")
    p.add_argument("name", help="the name of the method on the boards")
    p.add_argument("dataset", type=dataset_name, metavar="DATASET")
    p.add_argument("--outputs", "--fields", dest="fields", type=Path, required=True,
                   help="the folder that holds one <case>.nii.gz a case: a field in mm, a label map in the dataset's "
                        "label ids, or a synthetic image; every case is scored again")
    p.add_argument("--voxels", action="store_true",
                   help="registration: the files are Learn2Reg displacements, in voxels along the index axes")
    p.add_argument("--dev", action="store_true",
                   help="the development cases in $FIDOPT_DEV instead, scored apart from the benchmark's rows, then their board")


    p = commands.add_parser("check", help="Check a method: its licence, its field convention on a synthetic pair, or its result on a case.")
    p.add_argument("method")
    p.add_argument("--on", nargs=2, metavar=("DATASET", "CASE"),
                   help="on this case of the corpus instead: the real scorer under wrong readings of the field")
    p.add_argument("--gpu", default="", help="the GPU the method may use (default: none)")

    p = commands.add_parser("compare", help="Hold a port to what it ports, output by output, on cases of the corpus (compare.py).")
    p.add_argument("reference", help="what the candidate must reproduce: the adapter of the authors' tool, or the app that wraps it")
    p.add_argument("candidate", help="the port, a KonfAI app (FIDOPT_APPS names a local folder of apps)")
    p.add_argument("--on", nargs="+", required=True, metavar=("DATASET", "CASE"), help="a dataset, and cases of it (default: its test cases)")
    p.add_argument("--gpu", default=GPU, help="the GPU both may use, or 'cpu' (default: 0, or cpu when CUDA_VISIBLE_DEVICES is empty)")
    p.add_argument("--tolerance", type=float, help="the share of voxels apart, the relative L2, or the 99th percentile in mm the candidate may reach")
    p.add_argument("--repeat", action="store_true", help="run the reference twice: a tool that does not repeat itself is held to its own spread")
    p.add_argument("--streaming", action="store_true", help="run the candidate streamed and whole: both must write the same values")
    p.add_argument("--candidate-args", default="", metavar="ARGS", help="konfai-apps infer options for the candidate ('--tta 8', '--ensemble 1')")
    p.add_argument("--edge", default="", metavar="RUNNER", help="run the candidate's portable program with RUNNER (konfai-edge-apps) too")
    p.add_argument("--backend", default="", help="the backend --edge's runner uses (ort, burn-wgpu, burn-cuda...)")
    p.add_argument("--timeout", type=float, default=3600, help="seconds a run may take (default: 3600)")
    p.add_argument("--out", type=Path, help="write every number as JSON")
    p.add_argument("--keep", type=Path, help="keep every output as DIR/<case>/<run>.npy")
    p.add_argument("--reference-from", type=Path, help="take the reference's outputs from a folder --keep wrote")
    p.add_argument("--reference-only", action="store_true", help="run the reference alone and keep its outputs (with --keep)")
    p.add_argument("--instances", action="store_true", help="instance maps: match the candidate's instances to the reference's by overlap first")

    p = commands.add_parser("check-app", help="Check that an app is a whole KonfAI app: every konfai-apps command on a case (appcheck.py).")
    p.add_argument("candidate", help="a method run as an app of FIDOPT_APPS (konfai_segmentation@<App>)")
    p.add_argument("--on", nargs=2, required=True, metavar=("DATASET", "CASE"))
    p.add_argument("--gpu", default=GPU, help="the GPU it may use, or 'cpu' (default: 0, or cpu when CUDA_VISIBLE_DEVICES is empty)")
    p.add_argument("--no-fine-tune", action="store_true", help="leave out the fine-tuning check")
    p.add_argument("--out", type=Path, help="write the report as JSON")

    p = commands.add_parser("tune", help="Compare configurations on a family's development pairs.", parents=[scouting])
    p.add_argument("tries", type=Path, help='a JSON file: {"label": {"method": ..., "set": ["NAME=VALUE"], "apps": ...}}')
    p.add_argument("--family", required=True, help="a family of datasets/families.json")
    p.add_argument("--gpu", default=GPU, help="the GPU the method may use, or 'cpu' (default: 0, or cpu when CUDA_VISIBLE_DEVICES is empty)")
    p.add_argument("--timeout", type=float, default=1800, help="seconds a pair may take (default: 1800)")

    p = commands.add_parser("table", help="Print the boards of these datasets from the results.")
    p.add_argument("dataset", nargs="*", type=dataset_name, metavar="DATASET", help="default: every dataset that has results")
    p.add_argument("--track", help="the board of this track of datasets/tracks.json instead")
    p.add_argument("--research", action="store_true",
                   help="with --track: the research board, every dataset whatever its licence (default: the official one)")
    p.add_argument("--parity", action="store_true",
                   help="Learn2Reg tasks: check the zero field against the organisers' zero-displacement submission")
    p.add_argument("--json", action="store_true", help="the boards as JSON, for an agent to read")
    p.add_argument("--dev", action="store_true", help="the boards of the development cases (fidopt run --dev) instead")

    p = commands.add_parser("publish", help="Send this machine's rows to the results' one copy on Hugging Face (published.py).")
    p.add_argument("--drop", action="store_true", help="remove the local files of the rows once the hub holds them")

    p = commands.add_parser("site", help="Write the boards as a static site.")
    p.add_argument("out", type=Path, help="the folder to write index.html into")
    p.add_argument("--serve", type=int, metavar="PORT", help="then serve it on http://127.0.0.1:PORT until interrupted")
    p.add_argument("--assist", metavar="METHOD", help="with --serve and --inspections: a prompted method that draws from a reader's clicks on the workbench (assist.py)")
    p.add_argument("--inspections", action="store_true",
                   help="with KonfAI Scout's reports kept beside the rows and the pages that judge them: a local reading, not a site to publish")

    p = commands.add_parser("proposals", help="What readers proposed for a reference on a served site (proposals.py).")
    p.add_argument("out", type=Path, help="the folder the site was written into and served from")
    p.add_argument("--settle", nargs=2, metavar=("ID", "STATUS"), help="a proposal's status: proposed, accepted or rejected")
    p.add_argument("--write", nargs=2, metavar=("ID", "FILE"), help="a retouch or a mask as an image on its case's grid")
    p.add_argument("--truth", type=Path, help="with --write: the reference a retouch goes into, when its report names none")

    a = parser.parse_args()
    scout = None
    if getattr(a, "scout", None):
        from .scout import config
        scout = config(a.scout, a.scout_allow_cloud, a.scout_max_calls, a.scout_base_url)
    if a.command == "datasets":
        from .corpus import descriptor, task
        listed = [{"name": name, "task": task(info), "title": info.get("title"), "anatomy": info.get("anatomy"),
                   "modalities": info.get("modalities"), "dimension": info.get("dimension", 3),
                   "cases": len(info.get("cases", [])), "development": len(info.get("development", [])),
                   "spdx": info.get("spdx"), "use": info.get("use")}
                  for name in datasets() if a.task in (None, task(info := descriptor(name)))]
        if a.json:
            print(json.dumps(listed))
        for d in [] if a.json else listed:
            print(f"{d['name']:34s}{d['task']:14s}{d['cases']:>5d} test{d['development']:>4d} dev  {d['spdx'] or '':20s}{d['title'] or ''}")
    elif a.command == "get":
        get(a.dataset, a.count, a.train, a.avoid, a.skip_shared)
    elif a.command == "build":
        from .build import build
        from .corpus import descriptor, shared
        if a.dev:
            from .tune import development
            os.environ["FIDOPT_DATA"] = str(development())
        info = descriptor(a.dataset)
        layout = info.get("development_source", {}).get("layout") if a.dev else None
        names = a.case or (info["development"] if a.dev else None)
        if a.count and not a.dev:
            raise SystemExit("--count brings the development pairs up: it goes with --dev")
        if a.train:
            from .tune import trainable, training, warn_shared
            if a.dev or a.case or a.record or a.avoid is None:
                raise SystemExit("--train goes alone with --avoid FILE: the cases that share a subject with a test or development case, one a line (an empty file when none does)")
            os.environ["FIDOPT_DATA"] = str(training())
            listed = [p.name for p in a.source.iterdir() if p.is_dir()]
            names = trainable(a.dataset, listed, a.avoid.read_text().split() + (list(shared(a.dataset, listed)) if a.skip_shared else []))
            if not a.skip_shared:
                warn_shared(a.dataset, names)
            build(a.dataset, a.source, names, False, info.get("development_source", {}).get("layout"), False, a.nifti)
            for case in (training() / a.dataset).glob("*"):  # a case built before that may no longer be trained on goes
                if case.is_dir() and not case.name.startswith(".") and case.name not in names:
                    shutil.rmtree(case)
        elif a.count:
            from .tune import development, grow, keep, pairs_of, warn_shared
            listed = [p.name for p in a.source.iterdir() if p.is_dir()]
            avoided = (a.avoid.read_text().split() if a.avoid else []) + (list(shared(a.dataset, listed)) if a.skip_shared else [])
            names, built = grow(a.dataset, a.source, a.count, avoided), set(pairs_of(a.dataset))
            if not a.skip_shared:
                warn_shared(a.dataset, names)
            # listed only once built, so a case an interrupted build left half made is built again
            build(a.dataset, a.source, [n for n in names if n not in built or not (development() / a.dataset / n).exists()], a.record, layout, a.dev, a.nifti)
            keep(a.dataset, names)
        else:
            build(a.dataset, a.source, names, a.record, layout, a.dev, a.nifti)
    elif a.command == "convert":
        from .build import convert, record_checksums
        if a.dev:
            from .tune import development
            os.environ["FIDOPT_DATA"] = str(development())
        for dataset in a.dataset:
            convert(dataset, a.dev)
            if a.record:
                record_checksums(dataset, a.dev)
    elif a.command == "check-start":
        from .build import check, record_checksums
        from .corpus import descriptor, root, task
        from .tune import development, pairs_of
        if a.dev:
            os.environ["FIDOPT_DATA"] = str(development())
        for dataset in a.dataset:
            info = descriptor(dataset)
            if task(info) != "registration" or info.get("aligned", True) or "from" in info:
                print(f"{dataset}: no start of the corpus to check")
                continue
            absent = []
            for name in pairs_of(dataset) if a.dev else info["cases"]:
                if not (root() / dataset / name / "truth").exists():  # not built here: nothing to check, nothing recorded
                    print(f"{dataset}/{name}: not built", flush=True)
                    absent.append(name)
                    continue
                print(f"{dataset}/{name}: {json.dumps(check(dataset, name, root() / dataset / name, fresh=False))}", flush=True)
            if a.record and (missing := [n for n in absent if n in info["development" if a.dev else "cases"]]):
                print(f"{dataset}: checksums not recorded, {len(missing)} of its cases are not built here")
            elif a.record:
                record_checksums(dataset, a.dev)
    elif a.command == "compare":
        from .compare import compare
        sys.exit(0 if compare(a.reference, a.candidate, a.on[0], a.on[1:] or None, a.gpu, a.tolerance, a.repeat, a.streaming,
                              a.edge, a.backend, a.timeout, a.out, a.candidate_args, a.keep, a.reference_from,
                              a.instances, a.reference_only) else 1)
    elif a.command == "check-app":
        from .appcheck import check_app
        sys.exit(0 if check_app(a.candidate, *a.on, a.gpu, not a.no_fine_tune, a.out) else 1)
    elif a.command == "tune":
        from .tune import tune
        tune(json.loads(a.tries.read_text()), a.family, a.gpu, a.timeout, scout)
    elif a.command == "draw":
        from .corpus import REPOSITORY, descriptor, development, draw
        info, pool = descriptor(a.dataset), [p.name for p in a.source.iterdir() if p.is_dir()]
        key = "development" if a.development else "cases"
        avoid = a.avoid.read_text().split() if a.avoid else []
        info[key] = development(a.dataset, pool, a.development, avoid) if a.development else draw(a.dataset, pool)
        (REPOSITORY / "datasets" / a.dataset / "dataset.json").write_text(json.dumps(info, indent=1, ensure_ascii=False) + "\n")
        print(*info[key], sep="\n")
    elif a.command == "verify":
        from .build import verify
        if a.dev:
            from .tune import development
            os.environ["FIDOPT_DATA"] = str(development())
        sys.exit(0 if all([verify(d, a.dev) for d in a.dataset or datasets()]) else 1)
    elif a.command == "run":
        from .run import run
        if a.app:
            os.environ["FIDOPT_RUN_APP"] = "1"
        cases = on_development(a.dataset, a.case) if a.dev else a.case
        if not a.dev:
            from .tune import warn_exposed
            warn_exposed(a.dataset)
        run(a.method, a.dataset, cases, a.gpu, "none" if a.method == "identity" else a.machine, a.timeout, images=a.images,
            scout=scout, again=a.dev)  # a development run scores the method as it is now
        if a.dev:
            from . import tables
            tables.show(a.dataset, dev=True)
    elif a.command == "score":
        from .corpus import descriptor, task
        from .run import run
        if a.voxels and task(descriptor(a.dataset)) != "registration":
            parser.error("--voxels reads displacements: a registration dataset's")
        if not a.dev:
            from .tune import warn_exposed
            warn_exposed(a.dataset)
        run(a.name, a.dataset, on_development(a.dataset) if a.dev else None, "cpu", "submitted", 0, a.fields, a.voxels,
            again=True)  # the files may have changed since they were last scored
        if a.dev:
            from . import tables
            tables.show(a.dataset, dev=True)
    elif a.command == "submit":
        from .submit import submit
        from .tune import warn_exposed
        warn_exposed(a.dataset)
        print(json.dumps(submit(a.method, a.dataset, a.fields, a.server, a.resume), indent=1))
    elif a.command == "server":
        from .server import serve
        serve(a.host, a.port, a.gpu)
    elif a.command == "table":
        from . import tables
        from .corpus import descriptor
        if a.dev:
            from .site import finite
            from .tune import development
            os.environ["FIDOPT_RESULTS"] = str(development() / "results")
            names = a.dataset or [d for d in datasets() if any(results().glob(f"*/*/{d}.json"))]
            if a.json:
                print(json.dumps(finite({name: [{"method": method, "machine": machine, **line}
                                                for (method, machine), line in tables.development_board(name)]
                                         for name in names})))
            for name in [] if a.json else names:
                tables.show(name, dev=True)
            return
        names = a.dataset or [d for d in datasets() if tables.scored(d)]
        if a.parity:
            sys.exit(0 if all([tables.parity(d) for d in names if "official" in descriptor(d)]) else 1)
        if a.json:
            from .site import finite
            boards = {name: [{"method": method, **line} for method, line in tables.track(name, a.research)]
                      for name in [a.track] if a.track} or \
                     {name: [{"method": method, "machine": machine, **line} for (method, machine), line in tables.board(name)]
                      for name in names}
            print(json.dumps(finite(boards)))
            return
        if a.track:
            tables.show_track(a.track, a.research)
        for name in [] if a.track else names:
            tables.show(name)
    elif a.command == "publish":
        from .published import publish
        print(publish(drop=a.drop), flush=True)
    elif a.command == "site":
        from .site import build
        print(build(a.out, a.inspections, a.assist if a.serve else None), flush=True)
        if a.serve:
            import functools
            import http.server
            import datetime
            import re
            import tempfile
            import urllib.parse

            assistant = None
            if a.assist:
                from .assist import Assistant
                assistant = Assistant(a.assist, GPU)

            from . import proposals

            class Local(http.server.SimpleHTTPRequestHandler):
                """The site, and what a reader sends it (web/scout.js): a vote on a remark of Scout, one line of
                OUT/votes.jsonl; a correction proposed to a case's reference, its file under OUT/proposals/ and one
                line of OUT/proposals/index.jsonl. A record: proposals.py reads it, settles a proposal and puts a retouch in place."""

                def do_POST(self):
                    address = urllib.parse.urlparse(self.path)

                    def refused(status: int) -> None:  # said to the page, nothing read further and nothing kept
                        self.send_response(status)
                        self.end_headers()

                    length = self.headers.get("Content-Length") or "0"
                    if not length.isdecimal():  # no length to read by (a negative one would read to the end)
                        return refused(400)
                    size = int(length)
                    if address.path.endswith("/vote"):
                        if size > 2000:
                            return refused(413)
                        try:  # a vote is one JSON object, kept whole on one line or not at all
                            vote = json.loads(self.rfile.read(size))
                        except ValueError:
                            return refused(400)
                        with (a.out / "votes.jsonl").open("a") as record:
                            record.write(json.dumps(vote) + "\n")
                    elif address.path.endswith("/assist"):  # a reader's prompts on a region: the method's mask back
                        said = {k: v[0] for k, v in urllib.parse.parse_qs(address.query).items()}
                        name = lambda text: re.sub(r"[^\w]+", "_", text or "")  # a key and a remark's id, no path
                        region = a.out / "scout" / f"{name(said.get('key'))}-{name(said.get('remark'))}.region"
                        body = self.rfile.read(min(size, 2 ** 26))
                        head = int.from_bytes(body[:4], "little")
                        try:
                            if not assistant or not region.exists():
                                raise FileNotFoundError("no assistant on this host" if not assistant else "no such region")
                            answer, status = assistant.step(region, json.loads(body[4:4 + head]), body[4 + head:]), 200
                        except Exception as error:  # said to the reader, who goes on by hand
                            answer, status = str(error)[:300].encode(), 404 if isinstance(error, FileNotFoundError) else 500
                        self.send_response(status)
                        self.send_header("Content-Type", "application/octet-stream")
                        self.send_header("Content-Length", str(len(answer)))
                        self.end_headers()
                        return self.wfile.write(answer)
                    elif address.path.endswith("/proposal") and size > 2 ** 30:
                        self.send_response(413)  # too large: said as such, so that the page can say it
                        return self.end_headers()
                    elif address.path.endswith("/proposal"):
                        said = {k: v[0] for k, v in urllib.parse.parse_qs(address.query).items()}
                        safe = lambda text: re.sub(r"[^\w.-]+", "_", text or "").strip(".")[:120] or "_"  # never ".."
                        stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S")
                        name = safe(said.get("file")) if said.get("file") and size else None
                        folder = a.out / "proposals" / safe(said.get("dataset")) / safe(said.get("case"))
                        folder.mkdir(parents=True, exist_ok=True)
                        folder = Path(tempfile.mkdtemp(prefix=f"{stamp}-", dir=folder))  # its own, whatever else arrives this second
                        if name:  # kept as file.bin whatever it was called: this folder is served, and no upload is a page
                            left = size
                            with (folder / "file.bin").open("wb") as kept:
                                while left > 0 and (part := self.rfile.read(min(left, 1 << 20))):
                                    kept.write(part)
                                    left -= len(part)
                            if left:  # the upload stopped short: nothing of it is kept, nothing is recorded
                                shutil.rmtree(folder)
                                self.send_response(400)
                                return self.end_headers()
                        line = {"id": folder.name, "dataset": said.get("dataset"), "case": said.get("case"), "kind": said.get("kind"),
                                "note": (said.get("note") or "")[:2000], "by": (said.get("by") or "")[:120],
                                "file": name, "bytes": size if name else 0, "at": stamp, "status": "proposed"}
                        proposals.record(a.out, line)
                    else:
                        self.send_response(400)
                        return self.end_headers()
                    self.send_response(204)
                    self.end_headers()

            handler = functools.partial(Local, directory=str(a.out))
            with http.server.ThreadingHTTPServer(("127.0.0.1", a.serve), handler) as server:
                print(f"http://127.0.0.1:{a.serve}", flush=True)
                server.serve_forever()
    elif a.command == "proposals":
        from . import proposals
        if a.settle and a.settle[1] not in proposals.STATUS:
            sys.exit(f"a proposal is {', '.join(proposals.STATUS)}: not {a.settle[1]}")
        if a.settle:
            print(json.dumps(proposals.settle(a.out, *a.settle)))
        if a.write:
            print(proposals.write(a.out, a.write[0], Path(a.write[1]), a.truth))
        for line in [] if a.settle or a.write else proposals.listed(a.out):
            print(json.dumps(line))
    elif a.command == "check":
        from .check import check, check_on
        sys.exit(0 if (check_on(a.method, *a.on, a.gpu) if a.on else check(a.method, a.gpu)) else 1)
