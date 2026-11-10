"""fidopt: build and verify the corpus, run or score a method, check its convention, print or publish the boards."""
import argparse
import difflib
import json
import os
import re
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
    from .corpus import descriptor, development_cases, task
    from .run import run
    from .tune import development
    os.environ["FIDOPT_DATA"], os.environ["FIDOPT_RESULTS"] = str(development()), str(development() / "results")
    os.environ.pop("FIDOPT_RESULT_IMAGES", None)
    if not (cases := development_cases(dataset)):  # an empty list would mean the test cases to run()
        raise SystemExit(f"{dataset} has no development cases")
    if outside := sorted(set(wanted or []) - set(cases)):
        raise SystemExit(f"not development cases of {dataset}: {', '.join(outside)}")
    cases = wanted or cases
    if task(descriptor(dataset)) == "registration":
        run("identity", dataset, cases, "cpu", "none", 0, again=True)  # the zero field launches nothing: no timeout
    return cases


def more_development(dataset: str, pool: list[str], count: int) -> None:
    """Bring the dataset's development cases up to ``count`` on this machine, drawn from ``pool`` as fidopt draw draws
    them, never a test case: listed in $FIDOPT_DEV/development.json, the repository's descriptor untouched."""
    from .corpus import descriptor, development as drawn, development_cases
    from .tune import development
    if count <= len(development_cases(dataset)):  # brought up to a number, never down
        return print(f"{dataset}: {len(development_cases(dataset))} development cases already")
    listed = development() / "development.json"
    added = json.loads(listed.read_text()) if listed.exists() else {}
    kept = drawn(dataset, pool, count, have=development_cases(dataset))  # those already added stay, whatever the pool now holds
    added[dataset] = [c for c in kept if c not in descriptor(dataset).get("development", [])]
    development().mkdir(parents=True, exist_ok=True)
    listed.write_text(json.dumps(added, indent=1) + "\n")
    print(f"{dataset}: {len(development_cases(dataset))} development cases, {len(added[dataset])} of them added on this machine")


def build_whole(dataset: str, source: Path, names: list[str], layout: dict | None, dev: bool, nifti: bool) -> None:
    """Build the cases one by one; a case whose build stops is removed, so that a case folder there is a whole case."""
    import shutil

    from .build import build
    from .corpus import root
    for name in names:
        try:
            build(dataset, source, [name], False, layout, dev, nifti)
        except BaseException:
            shutil.rmtree(root() / dataset / name, ignore_errors=True)
            raise


def get(dataset: str, dev: bool, count: int | None) -> None:
    """Download, prepare and build the dataset's test cases, or its development cases, by its own prepare.py, where
    the descriptor says the script fetches what it prepares (``source.fetch``, its arguments before the cases: OUT
    the folder it writes one folder a case into, RAW one it keeps what it downloads in, an archive's URL as it is).
    A case already built is kept."""
    import shutil
    import subprocess  # nosec B404
    import tempfile

    from .corpus import REPOSITORY, descriptor, development_cases, root
    info = descriptor(dataset)
    if "from" in info:  # its cases are another dataset's
        return get(info["from"]["dataset"], dev, count)
    script = REPOSITORY / "datasets" / dataset / info["source"].get("prepare", "prepare.py")
    if not info["source"].get("fetch") or info.get("access", "open") != "open" or (dev and "development_source" in info):
        raise SystemExit(f"{dataset} is not fetched by a command yet. Its data: {', '.join(info.get('origin', [])[:2])} "
                         f"(access: {info.get('access', 'open')}). {script} says how to prepare it; then fidopt build "
                         f"{dataset} --from OUT{' --dev' if dev else ''}.")
    print(f"{dataset}: {info.get('licence', info.get('spdx'))}. You download it from its provider, under that licence.", flush=True)
    work = Path(os.environ.get("FIDOPT_WORK", tempfile.gettempdir())) / "fidopt-prepared" / dataset
    out, raw = work / "out", work / "raw"
    arguments = [str({"OUT": out, "RAW": raw}.get(word, word)) for word in info["source"]["fetch"].split()]

    def prepare(*last: str) -> None:
        raw.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, str(script), *last], check=True, cwd=script.parent)  # nosec B603

    if dev:
        from .tune import development
        os.environ["FIDOPT_DATA"] = str(development())
        if count:
            if not re.search(r"^\s+python prepare\.py --pool OUT\b", script.read_text(), re.M):
                raise SystemExit(f"{dataset}: its prepare.py does not list the provider's cases yet (--pool OUT): no more "
                                 "development cases by a command")
            prepare("--pool", str(work / "pool"))
            more_development(dataset, [p.name for p in (work / "pool").iterdir() if p.is_dir()], count)
    names = [c for c in (development_cases(dataset) if dev else info["cases"]) if not (root() / dataset / c).exists()]
    if names:
        prepare(*arguments, *names)
        build_whole(dataset, out, names, None, dev, False)
    shutil.rmtree(work, ignore_errors=True)
    print(f"{dataset}: {len(names)} cases built in {root() / dataset}, the others already there")


def dataset_name(name: str) -> str:
    """A dataset of the corpus. A name that is none is refused with the closest ones, not with the list of all."""
    known = datasets()
    if name in known:
        return name
    close = difflib.get_close_matches(name, known, n=3)
    raise argparse.ArgumentTypeError(f"no dataset {name!r}: " + (f"did you mean {', '.join(close)}?" if close else
                                                                 "fidopt datasets lists them"))


def scout_flags(p: argparse.ArgumentParser) -> None:
    """KonfAI Scout on the scored outputs (scout.py): off unless --scout names a provider."""
    p.add_argument("--scout", metavar="PROVIDER[:MODEL]",
                   help="also inspect each scored output with KonfAI Scout: anthropic, openai (or an OpenAI-compatible "
                        "server with --scout-base-url) or mock, the model after a colon; the reports go beside the rows")
    p.add_argument("--scout-mode", choices=("active", "fixed"), default="active",
                   help="active exploration (default) or a fixed set of views")
    p.add_argument("--scout-allow-cloud", action="store_true",
                   help="authorise sending images of the cases to a cloud API (refused otherwise)")
    p.add_argument("--scout-max-calls", type=int, default=40, help="tool calls an inspection may make (default: 40)")
    p.add_argument("--scout-base-url", help="an OpenAI-compatible server for the openai provider (a local VLM)")


def main() -> None:
    parser = argparse.ArgumentParser(prog="fidopt", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    host = socket.gethostname()  # a machine's folder of results/ names the hosts it is in its machine.json
    machine = os.environ.get("FIDOPT_MACHINE") or next((p.parent.name for p in sorted(results().glob("*/machine.json"))
                                                         if host in json.loads(p.read_text()).get("hostnames", [])), host)

    p = commands.add_parser("datasets", help="List the datasets: task, test and development cases, licence, title.")
    p.add_argument("--task", choices=("registration", "segmentation", "synthesis"), help="only the datasets of this task")
    p.add_argument("--json", action="store_true", help="every field of the list as JSON, for an agent to read")

    p = commands.add_parser("get", help="Download, prepare and build a dataset's cases, where its prepare.py fetches them.")
    p.add_argument("dataset", type=dataset_name, metavar="DATASET")
    p.add_argument("--dev", action="store_true", help="its development cases, into $FIDOPT_DEV (default: its test cases, into $FIDOPT_DATA)")
    p.add_argument("--development", type=int, metavar="N",
                   help="with --dev: bring the development cases up to N on this machine first (fidopt build --development)")

    p = commands.add_parser("build", help="Build a dataset's cases of the corpus from a prepared folder.")
    p.add_argument("dataset", type=dataset_name, metavar="DATASET")
    p.add_argument("--from", dest="source", type=Path, required=True, help="the folder that holds one folder per case")
    p.add_argument("--case", action="append", help="these cases instead of the dataset's test cases (repeatable)")
    p.add_argument("--record", action="store_true", help="write the dataset's checksums into the repository")
    p.add_argument("--dev", action="store_true", help="the dataset's development pairs instead, into $FIDOPT_DEV")
    p.add_argument("--development", type=int, metavar="N",
                   help="with --dev: bring the development cases up to N on this machine, drawn from the folder's cases as "
                        "fidopt draw draws them, never a test case; listed in $FIDOPT_DEV/development.json, not in the repository")
    p.add_argument("--nifti", action="store_true", help="leave the images as NIfTI instead of writing their OME-Zarr stores")

    p = commands.add_parser("convert", help="Rewrite a dataset built as NIfTI as OME-Zarr, in place, each image checked.")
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

    p = commands.add_parser("run", help="Run a method on a dataset's cases and score it.")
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
    scout_flags(p)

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

    p = commands.add_parser("tune", help="Compare settings of a method on a family's development pairs.")
    p.add_argument("method")
    p.add_argument("--family", required=True, help="a family of datasets/families.json")
    p.add_argument("--try", dest="tries", action="append", required=True, metavar="LABEL=SETTINGS",
                   help="a setting to compare (repeatable): an app takes NAME=VALUE pairs separated by spaces, as --set; "
                        "an adapter reads FIDOPT_SETTINGS")
    p.add_argument("--gpu", default=GPU, help="the GPU the method may use, or 'cpu' (default: 0, or cpu when CUDA_VISIBLE_DEVICES is empty)")
    p.add_argument("--timeout", type=float, default=1800, help="seconds a pair may take (default: 1800)")
    scout_flags(p)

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

    a = parser.parse_args()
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
        if a.development and not a.dev:
            parser.error("--development goes with --dev")
        get(a.dataset, a.dev, a.development)
    elif a.command == "build":
        from .build import build
        from .corpus import descriptor
        if a.dev:
            from .tune import development
            os.environ["FIDOPT_DATA"] = str(development())
        info = descriptor(a.dataset)
        layout = info.get("development_source", {}).get("layout") if a.dev else None
        names = a.case or (info["development"] if a.dev else None)
        if a.development:
            from .corpus import development_cases
            from .tune import development
            if not a.dev or a.case or a.record or "from" in info:
                parser.error("--development goes with --dev alone, on a dataset that holds its own cases")
            # a test patient's other scans are not known here: leave them out of the folder
            more_development(a.dataset, [p.name for p in a.source.iterdir() if p.is_dir()], a.development)
            names = [c for c in development_cases(a.dataset) if not (development() / a.dataset / c).exists()]  # a built case is kept
            return build_whole(a.dataset, a.source, names, layout, True, a.nifti)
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
    elif a.command == "compare":
        from .compare import compare
        sys.exit(0 if compare(a.reference, a.candidate, a.on[0], a.on[1:] or None, a.gpu, a.tolerance, a.repeat, a.streaming,
                              a.edge, a.backend, a.timeout, a.out, a.candidate_args, a.keep, a.reference_from,
                              a.instances, a.reference_only) else 1)
    elif a.command == "check-app":
        from .appcheck import check_app
        sys.exit(0 if check_app(a.candidate, *a.on, a.gpu, not a.no_fine_tune, a.out) else 1)
    elif a.command == "tune":
        from .scout import options
        from .tune import tune
        tune(a.method, a.family, dict(t.split("=", 1) for t in a.tries), a.gpu, a.timeout,
             options(a.scout, a.scout_mode, a.scout_allow_cloud, a.scout_max_calls, a.scout_base_url))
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
        from .scout import options
        if a.app:
            os.environ["FIDOPT_RUN_APP"] = "1"
        cases = on_development(a.dataset, a.case) if a.dev else a.case
        run(a.method, a.dataset, cases, a.gpu, "none" if a.method == "identity" else a.machine, a.timeout, images=a.images,
            scout=options(a.scout, a.scout_mode, a.scout_allow_cloud, a.scout_max_calls, a.scout_base_url),
            again=a.dev)  # a development run scores the method as it is now
        if a.dev:
            from . import tables
            tables.show(a.dataset, dev=True)
    elif a.command == "score":
        from .corpus import descriptor, task
        from .run import run
        if a.voxels and task(descriptor(a.dataset)) != "registration":
            parser.error("--voxels reads displacements: a registration dataset's")
        run(a.name, a.dataset, on_development(a.dataset) if a.dev else None, "cpu", "submitted", 0, a.fields, a.voxels,
            again=True)  # the files may have changed since they were last scored
        if a.dev:
            from . import tables
            tables.show(a.dataset, dev=True)
    elif a.command == "submit":
        from .submit import submit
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
        print(build(a.out), flush=True)
        if a.serve:
            import functools
            import http.server
            handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(a.out))
            with http.server.ThreadingHTTPServer(("127.0.0.1", a.serve), handler) as server:
                print(f"http://127.0.0.1:{a.serve}", flush=True)
                server.serve_forever()
    elif a.command == "check":
        from .check import check, check_on
        sys.exit(0 if (check_on(a.method, *a.on, a.gpu) if a.on else check(a.method, a.gpu)) else 1)
