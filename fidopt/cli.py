"""fidopt: build and verify the corpus, run or score a method, check its convention, print or publish the boards."""
import argparse
import contextlib
import difflib
import errno
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
from pathlib import Path

from . import TIMEOUT, __version__, corpus

# --gpu defaults to the first GPU of CUDA_VISIBLE_DEVICES (a scheduler's), and to the CPU on a machine without an NVIDIA GPU
# or in a shell that hid them (the variable set and empty, or -1)
FIRST = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
GPU = FIRST if FIRST not in ("", "-1") and shutil.which("nvidia-smi") else "cpu"


def positive(text: str) -> int:
    if text.isdigit() and int(text):
        return int(text)
    raise argparse.ArgumentTypeError(f"{text!r}: a whole number, 1 or more")


def seconds(text: str) -> float:
    with contextlib.suppress(ValueError):
        if 0 < float(text) < float("inf"):
            return float(text)
    raise argparse.ArgumentTypeError(f"{text!r}: a number of seconds, more than 0")


def gpu_name(text: str) -> str:
    """A GPU's index, or cpu: refused here, not by the runner on every case. A scheduler may name it by its UUID, and KonfAI
    takes the index alone."""
    index = subprocess.run(["nvidia-smi", "-i", text, "--query-gpu=index", "--format=csv,noheader"], capture_output=True,
                           text=True).stdout.strip() if text.startswith("GPU-") and shutil.which("nvidia-smi") else text
    if index == "cpu" or index.isdigit():
        return index
    raise argparse.ArgumentTypeError(f"{text!r}: a GPU's index (0, 1, ...; nvidia-smi -L numbers them) or cpu")


def on_development(dataset: str, wanted: list[str] | None = None, gpu: str = "cpu", zero: bool = True) -> list[str]:
    """Point the corpus and the results at the dataset's development cases and return them, or those of them
    ``wanted``: scored apart from the benchmark's rows, no result image sent to the site, and
    ``identity``, the reference a registration's or a synthesis's lines are ranked against, scored first (on ``gpu``)
    where this version of fidopt has not (unless ``zero`` is false: it is what is about to run)."""
    from .run import run
    os.environ["FIDOPT_RESULTS"] = str(corpus.development_results())
    os.environ.pop("FIDOPT_RESULT_IMAGES", None)
    if not (cases := corpus.development_cases(dataset)):  # an empty list would mean the test cases to run()
        raise SystemExit(f"{dataset} has no development cases: fidopt get {dataset} --count N builds some from its "
                         "provider's data where its prepare.py lists them; else choose on another dataset of its task")
    if outside := sorted(set(wanted or []) - set(cases)):
        raise SystemExit(f"not development cases of {dataset}: {', '.join(outside)}; its own are {', '.join(cases[:3])}{' ...' * (len(cases) > 3)}")
    cases = wanted or cases
    if zero and corpus.task(corpus.descriptor(dataset)) != "segmentation":  # scored again by another version of fidopt only, a case at a time
        kept = corpus.results() / "none" / "identity" / f"{dataset}.json"
        fresh = kept.exists() and all(r.get("fidopt") == __version__ for r in corpus.written(kept) if r["case"] in cases)
        run("identity", dataset, cases, gpu, "none", 0, again=not fresh)  # it launches nothing: no timeout
    return cases


def chosen(dataset: str, pool: Path, count: int | None, train: bool, avoid: Path | None, skip_shared: bool) -> list[str]:
    """The cases to build, of the provider's (folders of ``pool``): those a method may train on, else the
    development cases brought up to ``count``, else the descriptor's; a case that shares a subject with a test case is
    left out (``skip_shared``) or warned of."""
    listed = [p.name for p in pool.iterdir() if p.is_dir()] if count or train else []
    avoided = avoid.read_text().split() if avoid else []
    if unknown := sorted(set(avoided) - set(listed)):  # a slip would let the case be trained on
        raise SystemExit(f"{avoid}: no case in {pool} is named {', '.join(unknown)}")
    avoided += corpus.shared(dataset, listed) if skip_shared else []
    names = corpus.trainable(dataset, listed, avoided) if train else corpus.grow(dataset, pool, count, avoided) if count else corpus.development_cases(dataset)
    if skip_shared:  # the descriptor's own development cases too
        return [n for n in names if n not in corpus.shared(dataset, names)]
    corpus.warn_shared(dataset, names)
    return names


def untrain(dataset: str, names: list[str]) -> None:
    """A case built to train on before, and no longer one of ``names``, goes."""
    for case in (corpus.root() / dataset / "train").glob("*"):
        if case.is_dir() and not case.name.startswith(".") and case.name not in names:
            shutil.rmtree(case)


def get(dataset: str, count: int | None = None, train: bool = False, avoid: Path | None = None,
        skip_shared: bool = False, test: bool = False) -> None:
    """Bring the dataset's cases into $FIDOPT_DATA/<dataset>/<split>/. Its development cases, or its test cases
    (``test``), as its corpus repository keeps them built: downloaded. A test case is never built here: its truth stays
    as the corpus holds it. Development cases the repository does not hold yet, more of them (``count``, brought up on
    this machine, corpus.grow) or the cases a method may train on (``train``, corpus.trainable, ``avoid`` naming the
    cases that share a subject with a test or development case) are built from the provider's data, by the dataset's
    prepare.py where the descriptor says it fetches what it prepares (``source.fetch``: ``prepare.py RAW OUT [CASE ...]``,
    OUT the folder it writes one folder a case into, RAW one it keeps what it downloads in; ``--pool`` lists the
    provider's cases). A case already there is kept."""
    import subprocess  # nosec B404
    import tempfile

    from .corpus.build import build
    info, local = corpus.descriptor(dataset), corpus.folder(dataset).parent not in corpus._FETCHED  # a local copy (FIDOPT_DATASETS)
    if "from" in info:  # its cases are another dataset's
        return get(info["from"]["dataset"], count, train, avoid, skip_shared, test)
    if test or not (count or train):
        split, wanted = ("test", info["cases"]) if test else ("development", info.get("development", []))
        if not wanted:
            raise SystemExit(f"{dataset} has no {split} case")
        held = corpus.download(dataset, split)
        if set(wanted) <= set(held):
            print(f"{dataset}: {len(wanted)} {split} cases in {corpus.root() / dataset / split}, {'built here' if local else 'as the corpus repository keeps them'}, under "
                  f"{corpus.license_name(info['license'])}")
            return
        closed = corpus.use(info["license"]) == "ask"
        if test and (closed or local):  # cases no repository sends
            raise SystemExit(f"{dataset}: " + ("its terms keep its cases off the corpus repository" if closed
                             else f"a local copy ({corpus.folder(dataset).parent})") + f": its test cases are built here, "
                             f"fidopt build {dataset} --from OUT, OUT the folder its prepare.py writes")
        if test:
            raise SystemExit(f"{dataset}: {len(set(wanted) & set(held))} of its {len(wanted)} test cases are here; the others could not be brought: "
                             "no network, said above, or the corpus repository does not hold them yet")
    script = corpus.folder(dataset) / "prepare.py"
    if not info["source"].get("fetch"):
        raise SystemExit(f"{dataset} is not fetched by a command yet. Its data: {', '.join(info.get('origin', [])[:2])} "
                         f". {script} says how to prepare it; then fidopt build "
                         f"{dataset} --from OUT {'--train' if train else '--dev'}" + f" --count {count}" * bool(count)
                         + f" --avoid {avoid}" * bool(avoid) + " --skip-shared" * skip_shared + ".")
    if not script.exists():  # its folder fetched without it: offline, the hub's copy unread
        raise SystemExit(f"{dataset}: its {script.name} is not on this machine and the corpus repository could not be read "
                         f"(offline?): fidopt get {dataset} brings it once online")
    print(f"{dataset}: {corpus.license_name(info['license'])}. You download it from its provider, under that license.", flush=True)
    # absolute: prepare.py runs in its own folder, and reads OUT and RAW from there
    work = Path(os.environ.get("FIDOPT_WORK", tempfile.gettempdir())).resolve() / "fidopt-prepared" / dataset
    out, raw, pool, here = work / "out", work / "raw", work / "pool", work / "script" / dataset
    for stale in (out, pool, here):  # what a stopped run prepared goes; what it downloaded (RAW) stays, to be read again
        shutil.rmtree(stale, ignore_errors=True)
    # the dataset's folder in real files: the cache holds links, and a script that resolves its own finds nothing beside it
    shutil.copytree(script.parent, here, ignore=shutil.ignore_patterns(*corpus.CASES))

    def prepare(*last: str) -> None:
        raw.mkdir(parents=True, exist_ok=True)
        done = subprocess.run([sys.executable, str(here / script.name), *last], cwd=here, stderr=subprocess.PIPE,  # nosec B603
                              text=True)
        sys.stderr.write(done.stderr)
        if done.returncode:
            optional = "ModuleNotFoundError" in done.stderr  # a module of the extra
            raise SystemExit(f"{dataset}: {script.name} stopped" + (", pip install 'fidopt[prepare]'" if optional else ""))

    if count or train:
        if not corpus.standard_prepare(script):  # --pool OUT lists every case the provider holds only in the one interface
            raise SystemExit(f"{dataset}: its prepare.py does not have the one interface yet (docs/add-dataset.md, \"The prepare.py interface\"): "
                             "it cannot list the provider's cases for --count or --train")
        prepare("--pool", str(pool))
    split = "train" if train else "development"
    names = chosen(dataset, pool, count, train, avoid, skip_shared)
    todo = [c for c in names if not (corpus.root() / dataset / split / c).exists()]
    if todo:
        prepare(str(raw), str(out), *todo)
        if corpus.labels_step(script):
            prepare("--labels", str(out), *todo)
        # development and training cases are laid out as the development split is, when it comes from elsewhere
        build(dataset, out, todo, False, info.get("development_source", {}).get("layout"), split)
    if train:
        untrain(dataset, names)
    elif count:
        corpus.keep(dataset, names)  # listed once built
    shutil.rmtree(work, ignore_errors=True)
    print(f"{dataset}: {len(todo)} cases built in {corpus.root() / dataset / split}, {len(names) - len(todo)} already there")


def dataset_name(name: str) -> str:
    """A dataset of the corpus. A name that is none is refused with the closest ones, not with the list of all."""
    known = corpus.datasets()
    if name in known:
        return name
    if corpus.UNREAD:  # offline, or a repository this account cannot read: the name may be right
        raise argparse.ArgumentTypeError(f"no dataset {name!r} here: {' and '.join(sorted(corpus.UNREAD))} could not be read (offline, "
                                         "or no access), and the datasets there are unknown until then")
    lower = {k.lower(): k for k in known}  # a slip of case too: fives for FIVES
    close = [lower[c] for c in difflib.get_close_matches(name.lower(), lower, n=3)]
    raise argparse.ArgumentTypeError(f"no dataset {name!r}: " + (f"did you mean {', '.join(close)}?" if close else
                                                                 "fidopt datasets lists them; one of your own is read where FIDOPT_DATASETS says"))


def listing(task: str | None = None, structure: str | None = None) -> list[dict]:
    """The datasets, of one task and whose labels hold one structure when these are named, each by what its descriptor
    says to choose it."""
    from .corpus.structures import match, synonyms, vocabulary
    held = corpus.sizes()
    labels = lambda info: found if isinstance(found := info.get("truth", {}).get("labels"), dict) else {}
    table = vocabulary() if structure else {}
    asked = synonyms(structure, table) if structure else ()
    sided = {i: f"{structure} {side}" for i, side in enumerate(("", "left", "right"))}  # hippocampus finds the left one too

    def holds(info: dict) -> bool:  # the structure, what it is a part of, its parts and what its name is in (hippocampus_head, liver_tumour)
        return (any(match(labels(info), sided).values()) or any(match(sided, labels(info)).values())
                or any(f"_{name}_" in f"_{other}_" for label in labels(info).values() for other in synonyms(label, table) for name in asked))
    return [{"name": name, "task": corpus.task(info), "title": info.get("title"), "anatomy": info.get("anatomy"),
             "modalities": info.get("modalities"), "dimension": info.get("dimension", 3),
             "cases": len(info.get("cases", [])), "development": len(info.get("development", [])), "bytes": held.get(name),
             "license": info.get("license"), "tracks": info.get("tracks", []),
             "structures": list(labels(info).values())}
            for name in corpus.datasets() if task in (None, corpus.task(info := corpus.descriptor(name)))
            and (not structure or holds(info))]


def arguments() -> argparse.ArgumentParser:
    """Every command and its options: what ``--help`` prints, and what the documentation's commands page is written from."""
    parser = argparse.ArgumentParser(prog="fidopt", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name: str, help: str, **given) -> argparse.ArgumentParser:
        """A command, which says what it does in its own --help too."""
        return commands.add_parser(name, help=help, description=help, **given)

    DATASET = {"type": dataset_name, "metavar": "DATASET", "help": "a dataset, by its name (fidopt datasets lists them)"}
    ON_GPU = {"default": GPU, "type": gpu_name, "help": "the GPU the method may use, or cpu (default: the first of "
              "CUDA_VISIBLE_DEVICES, else 0; cpu without an NVIDIA GPU or when that variable is empty); an app whose app.json says \"device\": \"cpu\" runs on the CPU"}

    p = add("datasets", help="List the datasets: task, region and modalities, test and development cases, size of both, license, title.")
    p.add_argument("--task", choices=("registration", "segmentation", "synthesis"), help="only the datasets of this task")
    p.add_argument("--structure", metavar="NAME", help="only the datasets whose labels hold this structure: spleen, left kidney")
    p.add_argument("--json", action="store_true", help="every field of the list as JSON, for an agent to read")

    p = add("catalog", help="Print what there is to choose from as JSON, for an agent to read: the datasets as fidopt datasets --json "
                            "lists them, the methods (name, task, title, summary, license, version, device, modalities) and the "
                            "datasets that have a case under $FIDOPT_DATA.")
    p.add_argument("dataset", nargs="?", type=dataset_name, metavar="DATASET",
                   help="this dataset's whole descriptor, and the names of its task's methods, in place of the lists")
    p.add_argument("--task", choices=("registration", "segmentation", "synthesis"), help="only the datasets and the methods of this task")

    sampling = argparse.ArgumentParser(add_help=False)  # more development cases, or the cases to train on: get and build
    sampling.add_argument("--count", type=positive, metavar="N",
                          help="bring the development cases up to N on this machine, the test cases left as they are")
    sampling.add_argument("--train", action="store_true",
                          help="the cases a method may train on instead, into DATASET/train: neither test, development, held out nor in --avoid")
    sampling.add_argument("--avoid", type=existing, metavar="FILE",
                          help="the cases that share a subject with a test or development case, one a line: required by --train")
    sampling.add_argument("--skip-shared", action="store_true",
                          help="with --count or --train: leave out the cases that share a subject with a test case, which are "
                               "otherwise given with a warning (the descriptor's shared_subjects)")

    p = add("get", help="Bring a dataset's development cases into $FIDOPT_DATA/DATASET/development, as the corpus "
                                        "repository keeps them built (or built here from the provider's data); with --test its test "
                                        "cases, downloaded, never built; with --count or --train, cases built here.", parents=[sampling])
    p.add_argument("dataset", **DATASET)
    p.add_argument("--test", action="store_true", help="the test cases instead, as the corpus repository keeps them built")

    p = add("build", help="Build a dataset's cases of the corpus from a prepared folder.", parents=[sampling])
    p.add_argument("dataset", **DATASET)
    p.add_argument("--from", dest="source", type=existing, required=True, help="the folder that holds one folder per case")
    p.add_argument("--case", action="append", help="these cases instead of the dataset's test cases (repeatable)")
    p.add_argument("--record", action="store_true", help="write the dataset's checksums beside its descriptor, in the copy FIDOPT_DATASETS names")
    p.add_argument("--dev", action="store_true", help="the dataset's development cases instead, into DATASET/development")

    p = add("draw", help="Draw a dataset's test cases with its descriptor's seed, and write them into it.")
    p.add_argument("dataset", **DATASET)
    p.add_argument("--from", dest="source", type=existing, required=True, help="the folder that holds one folder per case")
    p.add_argument("--development", type=positive, metavar="N",
                   help="bring the development cases up to N instead, leaving the test cases as they are")
    p.add_argument("--avoid", type=existing, metavar="FILE",
                   help="with --development: cases that may not become development, one a line (a test patient's other scans)")

    p = add("truth", help="Add a version to a dataset's truth, as the corpus publishes a new state of it (a UUIDv7).")
    p.add_argument("dataset", **DATASET)
    p.add_argument("--what", required=True, help="what changed: the provider's release, a seed, the corrections it takes")
    p.add_argument("--correction", action="append", default=[], metavar="URL", help="a correction pull request it takes (repeatable)")
    p = add("lint", help="Check what each dataset's folder must hold and, with no name, the methods, the notes, the machines and the licenses too.")
    p.add_argument("dataset", nargs="*", type=dataset_name, metavar="DATASET", help="default: every dataset, then every method and note")
    p.add_argument("--fix", action="store_true", help="write the named datasets' LICENSE.md from their descriptors first")

    p = add("verify", help="Check the corpus against the repository's checksums.")
    p.add_argument("dataset", nargs="*", type=dataset_name, metavar="DATASET", help="default: every dataset")
    p.add_argument("--dev", action="store_true", help="the development cases instead")

    p = add("run", help="Run a method on a dataset's cases and score it.")
    p.add_argument("method", help="a KonfAI app, <repository>[@<revision>]:<App>[#<preset>], or identity")
    p.add_argument("dataset", **DATASET)
    p.add_argument("--case", action="append", help="these cases instead of the dataset's test cases (repeatable)")
    p.add_argument("--gpu", **ON_GPU)
    p.add_argument("--machine", default=os.environ.get("FIDOPT_MACHINE") or socket.gethostname(),  # a reference machine sets its card's name
                   help="results/<machine>/ (default: $FIDOPT_MACHINE, else this computer's hostname)")
    p.add_argument("--timeout", type=seconds, default=TIMEOUT, help=f"seconds a case may take (default: {TIMEOUT}, the protocol's)")
    p.add_argument("--dev", action="store_true",
                   help="the development cases instead, as often as needed: the rows go to $FIDOPT_DATA/results/, "
                        "never among the benchmark's, and the development board is printed")
    p.add_argument("--set", action="append", metavar="NAME=VALUE",
                   help="with --dev: a setting of the app, after those its app.json gives (repeatable); each set of "
                        "settings is a line of its own on the development board")

    p = add("score", help="Score results computed elsewhere, one file a case: accuracy only, results/submitted/.")
    p.add_argument("name", help="the name of the method on the boards")
    p.add_argument("dataset", **DATASET)
    p.add_argument("--outputs", dest="fields", type=existing, required=True,
                   help="the folder that holds one <case>.nii.gz a case: a field in the dataset's unit (mm, unless it "
                        "names another), a label map in its label ids, or a synthetic image; every case is scored again")
    p.add_argument("--voxels", action="store_true",
                   help="registration: the files are Learn2Reg displacements, in voxels along the index axes")
    p.add_argument("--dev", action="store_true",
                   help="the development cases instead, scored apart from the benchmark's rows, then their board")

    setup = ("Make the environment the methods run in, apart from fidopt's (fidopt/runners/venv): torch, KonfAI and konfai-apps, "
             "each method's own packages installed there on its first run. pip uninstall leaves it: about 6 GB, in fidopt/runners. torch is the CPU build on a machine without an NVIDIA GPU. "
             "Run it again after upgrading fidopt.")
    add("setup", help=setup)

    p = add("check", help="Check a method: its license, the training data it declares, its field convention on a synthetic pair, or its result on a case.")
    p.add_argument("method", help="a KonfAI app, <repository>[@<revision>]:<App>[#<preset>]")
    p.add_argument("--on", nargs=2, metavar=("DATASET", "CASE"),
                   help="on this case of the corpus: the real scorer under wrong readings of the field; a segmentation or "
                        "synthesis method is checked this way only")
    p.add_argument("--gpu", **ON_GPU)

    p = add("table", help="Print the boards of these datasets from the results.")
    p.add_argument("dataset", nargs="*", type=dataset_name, metavar="DATASET", help="default: every dataset that has results")
    p.add_argument("--track", nargs="?", const="", help="the board of this track instead; with no name, the tracks")
    p.add_argument("--research", action="store_true",
                   help="with --track: the research board, every dataset whatever its license (default: the official one)")
    p.add_argument("--parity", action="store_true",
                   help="Learn2Reg tasks: check the zero field against the organizers' zero-displacement submission")
    p.add_argument("--json", action="store_true", help="the boards as JSON, for an agent to read")
    p.add_argument("--dev", action="store_true", help="the boards of the development cases (fidopt run --dev) instead")
    p.add_argument("--structures", action="store_true", help="a segmentation's Dice on each structure too, under its board")

    p = add("publish", help="A maintainer: send this machine's rows to the results repositories on Hugging Face.")
    p.add_argument("--drop", action="store_true", help="remove the local files of the rows once the hub holds them")

    site = ("Write the boards as a static site, from a clone of the repository (KonfAI Edge is not in the wheel): "
            "python -m fidopt site OUT there, then python -m http.server -d OUT; needs Node.js.")
    p = add("site", help=site)
    p.add_argument("out", type=Path, help="the folder to write index.html into")

    p = add("corrections", help="The corrections readers proposed to a reference: pull requests on the corpus repository of each license.")
    p.add_argument("pull_request", nargs="?", help="the address of one: what its label maps change of the reference, structure by structure")
    p.add_argument("--accept", action="store_true", help="put its files in the cases on this machine, and their checksums beside the local descriptor (docs/review.md)")

    add("scout", help="How often readers of the site found KonfAI Scout right, by kind of defect and by how sure it was, then the remarks "
                      "they found wrong: what its instructions and its thresholds are improved from.")

    parser.commands = commands
    return parser


def existing(text: str) -> Path:
    """A file or folder the command reads: one that is not there is refused with the arguments, not by a traceback."""
    if not (path := Path(text)).exists():
        raise argparse.ArgumentTypeError(f"{path}: no such file or folder")
    return path


def leave(code: int) -> None:
    """End the command: its finally blocks first (a container is not left running), and whatever they wait for after 5 s: a
    download that Hugging Face makes wait sleeps for minutes in a thread no exception reaches."""
    last = threading.Timer(5, os._exit, [code])
    last.daemon = True
    last.start()
    sys.exit(code)


def stopped(kind, error, trace) -> None:
    """What ends a command: a disk full or closed to writing, a file where a folder is expected, the network and a damaged image
    are said in a line, an output closed by what reads it (``| head``) not at all, anything else with its trace."""
    try:
        sys.stdout.flush()
    except BrokenPipeError:
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return
    made_by = {k.__module__.partition(".")[0] for k in kind.__mro__}
    said = str(error).strip().partition("\n")[0][:200]
    if getattr(error, "errno", None) in (errno.ENOSPC, errno.EDQUOT, errno.EROFS, errno.EACCES, errno.EEXIST, errno.ENOTDIR, errno.EISDIR):
        print(f"fidopt stopped: {error}", file=sys.stderr)
    elif made_by & {"huggingface_hub", "requests", "httpx", "httpx2", "httpcore"} or "CAS Client Error" in said:
        print(f"fidopt stopped: Hugging Face, or the network, gave an error ({kind.__name__}: {said}). Run the same command again: "
              "what is already here is kept", file=sys.stderr)
    elif made_by & {"zarr", "zarrista"}:
        print(f"fidopt stopped: an image of the corpus is damaged ({said}). fidopt verify DATASET says which, fidopt get DATASET brings it back", file=sys.stderr)
    else:
        sys.__excepthook__(kind, error, trace)


def main() -> None:
    sys.excepthook = stopped
    signal.signal(signal.SIGTERM, lambda *_: leave(143))
    signal.signal(signal.SIGINT, lambda *_: leave(130))
    parser = arguments()
    a, extra = parser.parse_known_args()
    parser = parser.commands.choices[a.command]  # a command's error shows that command's usage
    if extra:
        parser.error(f"unrecognized arguments: {' '.join(extra)}")
    if a.command == "get" and (a.avoid or a.skip_shared) and not (a.train or a.count):
        raise SystemExit("--avoid and --skip-shared say which cases --train or --count leaves out: they go with one of them")
    if getattr(a, "train", False) and a.avoid is None:  # get and build
        parser.error("--train goes with --avoid FILE: the cases that share a subject with a test or development case, one a line "
                     "(an empty file when none does)")
    if getattr(a, "gpu", "cpu") != "cpu":  # an app that says it runs on the CPU neither waits for a GPU nor sees one
        from .run import described, method_info
        if described(a.method) and method_info(a.method).get("device") == "cpu":
            a.gpu = "cpu"
    for name in ("FIDOPT_APPS", "FIDOPT_DATA", "FIDOPT_WORK"):  # an app runs in a folder of its own
        if os.environ.get(name):
            os.environ[name] = os.path.abspath(os.environ[name])
    if os.environ.get("FIDOPT_WORK"):  # the folder every command's scratch goes under
        Path(os.environ["FIDOPT_WORK"]).mkdir(parents=True, exist_ok=True)
    if a.command == "datasets":
        listed = listing(a.task, a.structure)
        if a.json:
            print(json.dumps(listed))
        if not listed:
            sys.exit(f"no {f'{a.task} ' * bool(a.task)}dataset names {a.structure} among its labels" if a.structure else 1)  # which repository could not be read is said above
        kind = lambda d: f"{', '.join(d['anatomy'] or ())}, {' + '.join(dict.fromkeys(d['modalities'] or ()))}"
        w, wk, ws = (max([0, *(len(said(d) or "") for d in listed)]) + 2 for said in (lambda d: d["name"], kind, lambda d: d["license"]))
        for d in [] if a.json else listed:
            print(f"{d['name']:{w}s}{d['task']:14s}{kind(d):{wk}s}{d['cases']:>5d} test{d['development']:>4d} dev  "
                  f"{corpus.weight(d['bytes']) if d['bytes'] else '':>8s}  {d['license'] or '':{ws}s}{d['title'] or ''}")
        if corpus.UNREAD:  # said above: a list without them must not pass for whole
            sys.exit(1)
    elif a.command == "catalog":
        from .run import UNREAD, method_info, methods
        one = corpus.descriptor(a.dataset) if a.dataset else None
        task = corpus.task(one) if one else a.task
        found = [{"name": method, "task": corpus.task(info), "restriction": corpus.restriction(info),
                  **{k: info.get(k) for k in ("title", "summary", "license", "training_license", "version", "device", "modalities")}}
                 for method in methods() if task in (None, corpus.task(info := method_info(method)))]
        data = os.environ.get("FIDOPT_DATA")  # not corpus.root(): the descriptors and the apps are read without the corpus
        here = [d for d in corpus.datasets() if data and any(p.is_dir() for s in corpus.SPLITS for p in (Path(data) / d / s).glob("*"))]
        print(json.dumps({**({"dataset": {**one, "task": task}, "methods": [m["name"] for m in found]} if one
                             else {"datasets": listing(a.task), "methods": found}),
                          "corpus": {"path": data, "datasets_present": here}}))
        if UNREAD or corpus.UNREAD:
            sys.exit(1)
    elif a.command == "get":
        if a.test and (a.count or a.train):
            raise SystemExit("--test downloads the test cases as they are: it goes alone")
        get(a.dataset, a.count, a.train, a.avoid, a.skip_shared, a.test)
    elif a.command == "build":
        from .corpus.build import build
        info = corpus.descriptor(a.dataset)
        layout = info.get("development_source", {}).get("layout") if a.dev else None
        names = a.case or (info["development"] if a.dev else None)
        if a.count and not a.dev:
            raise SystemExit("--count brings the development pairs up: it goes with --dev")
        if a.train:
            if a.dev or a.case or a.record:
                raise SystemExit("--train goes alone with --avoid FILE")
            names = chosen(a.dataset, a.source, None, True, a.avoid, a.skip_shared)
            build(a.dataset, a.source, names, False, info.get("development_source", {}).get("layout"), "train")
            untrain(a.dataset, names)
        elif a.count:
            built = set(corpus.development_cases(a.dataset))
            names = chosen(a.dataset, a.source, a.count, False, a.avoid, a.skip_shared)
            build(a.dataset, a.source, [n for n in names if n not in built or not (corpus.root() / a.dataset / "development" / n).exists()],
                  a.record, layout, "development")
            corpus.keep(a.dataset, names)
        else:
            split = "development" if a.dev else "test"
            if a.case and (stray := sorted(set(a.case) - set(corpus.development_cases(a.dataset) if a.dev else info["cases"]))):
                raise SystemExit(f"{', '.join(stray[:5])}: not {split} cases of {a.dataset}" + ("" if a.dev else " (--dev builds a development case)"))
            build(a.dataset, a.source, names, a.record, layout, split)
            if "from" not in info:  # another dataset's cases: build said nothing was built
                print(f"{a.dataset}: {len(info['cases'] if names is None else names)} {split} cases built in {corpus.root() / a.dataset / split}")
    elif a.command == "draw":
        if a.avoid and not a.development:
            parser.error("--avoid goes with --development")
        path, pool = corpus.writable(a.dataset) / "dataset.json", [p.name for p in a.source.iterdir() if p.is_dir()]
        info = corpus.written(path)  # as it is written, without what corpus.descriptor fills in
        key = "development" if a.development else "cases"
        if a.development and not info.get("cases"):
            raise SystemExit(f"{a.dataset} has no test case yet: they are drawn first, fidopt draw {a.dataset} --from {a.source}")
        avoid = a.avoid.read_text().split() if a.avoid else []
        info[key] = corpus.development(a.dataset, pool, a.development, avoid) if a.development else corpus.draw(a.dataset, pool)
        if a.development and len(info[key]) < a.development:
            print(f"{a.dataset}: {len(info[key])} development cases, all the pool gives besides the test cases", file=sys.stderr)
        path.write_text(json.dumps(info, indent=1, ensure_ascii=False) + "\n")
        print(*info[key], sep="\n")
    elif a.command == "truth":
        from .corpus.truth import add
        print(json.dumps(add(a.dataset, a.what, a.correction)))
    elif a.command == "lint":
        from .corpus.lint import lint
        sys.exit(lint(a.dataset, a.fix))
    elif a.command == "verify":
        from .corpus.build import verify
        split = "development" if a.dev else "test"
        if not (named := a.dataset or [d for d in corpus.datasets() if (corpus.root() / d / split).is_dir()]):
            raise SystemExit(f"no {split} case under {corpus.root()}")
        sys.exit(0 if all([verify(d, a.dev) for d in named]) else 1)
    elif a.command == "run":
        from .run import command, container, described, method_info, ready, refusal, run, undeclared
        method_info(a.method)  # an unknown app is said before anything runs, the zero field of --dev included
        if a.set:
            if not a.dev:
                parser.error("--set tries settings of your own: on the development cases (--dev); the boards run an app as its app.json says")
            if not described(a.method):
                parser.error(f"{a.method} is no app to take settings")
            os.environ["FIDOPT_SET"] = "\n".join(a.set)
        if not a.dev and undeclared(a.method):
            raise SystemExit(f'{a.method} does not say what its weights saw: "trained_on" in its app.json names the datasets '
                             "(an empty list when none). Until it does, it runs on development cases only (--dev)")
        if why := refusal(a.method, a.dataset):  # before the cases are asked for, and no registration scored on them
            raise SystemExit(f"{a.method} does not apply to {a.dataset}: {why}")
        if a.dev and a.method != "identity" and not container():  # before the zero field is scored
            ready(command(a.method)[0])
        cases = on_development(a.dataset, a.case, a.gpu, a.method != "identity") if a.dev else a.case
        if not a.dev:
            corpus.warn_exposed(a.dataset)
        from .run import NothingRecorded
        from .run.prompted import protocols
        stops, rows = [], None
        for protocol in protocols(a.method) or [None]:  # a prompted method's, one after the other (prompted.py)
            under = f"{protocol}: " if protocol else ""
            try:  # a development run scores the method as it is now
                rows, lost = run(a.method, a.dataset, cases, a.gpu, "none" if a.method == "identity" else a.machine, a.timeout,
                                 again=a.dev, protocol=protocol)
                if lost:
                    stops.append(under + lost)
                if not a.dev:
                    print(f"its rows: {rows.resolve()}; fidopt table {a.dataset}, from this folder, shows them")
            except NothingRecorded as stop:  # one that failed everywhere does not keep the next protocol from running
                stops.append(f"{under}{stop}")
        if a.dev and rows:
            from .boards import tables
            tables.show(a.dataset, dev=True)
        if stops:  # the rows are written and shown: a script still has to know that a case has no result
            raise SystemExit("\n".join(stops))
    elif a.command == "score":
        from .run import run
        if a.name.strip() in ("", "identity"):
            parser.error("name the method: a name of its own, identity being no registration")
        if a.voxels and corpus.task(corpus.descriptor(a.dataset)) != "registration":
            parser.error("--voxels reads displacements: a registration dataset's")
        if not any(a.fields.glob("*.nii.gz")):  # before the zero field is scored
            raise SystemExit(f"no <case>.nii.gz in {a.fields}: one a case, a case <pair>/<side> as <pair>__<side>.nii.gz")
        if not a.dev:
            corpus.warn_exposed(a.dataset)
        cases = on_development(a.dataset) if a.dev else None
        rows, lost = run(a.name, a.dataset, cases, "cpu", "submitted", 0, a.fields, a.voxels, again=True)  # the files may have changed
        if a.dev:
            from .boards import tables
            tables.show(a.dataset, dev=True)
        else:
            print(f"its rows: {rows.resolve()}; fidopt table {a.dataset}, from this folder, shows them")
        if lost:
            raise SystemExit(lost)
    elif a.command == "table":
        from .boards import tables
        listed = lambda names: {name: [{"method": method, "machine": machine, **({"protocol": p} if p else {}), **line}
                                       for p, lines in tables.boards(name, a.dev).items() for (method, machine), line in lines] for name in names}
        if a.dev:
            if a.track is not None or a.research or a.parity:
                parser.error("--track, --research and --parity read the benchmark's own rows: not with --dev")
            from .site import finite
            os.environ["FIDOPT_RESULTS"] = str(corpus.development_results())
            names = a.dataset or [d for d in corpus.datasets() if tables.scored(d)]
            if a.json:
                print(json.dumps(finite(listed(names))))
            for name in [] if a.json else names:
                tables.show(name, dev=True, structures=a.structures)
            return
        from .boards.published import kept_apart
        if kept_apart():  # said, or a board without its published lines passes for the benchmark's
            print(f"FIDOPT_RESULTS is set: only the rows under {corpus.results()} are read, not the published ones", file=sys.stderr)
        if a.track == "":  # each with its task, its datasets and its title: enough to choose one
            every = corpus.tracks()
            print(json.dumps(sorted(every)) if a.json else "\n".join(
                f"{name}  {spec.get('task', 'registration')}, {len(spec['datasets'])} dataset{'s' * (len(spec['datasets']) > 1)}: {spec.get('title', '')}"
                for name, spec in sorted(every.items())))
            sys.exit(1 if corpus.UNREAD else 0)
        if a.research and not a.track:  # a dataset's board is one: only a track's has a research form
            parser.error("--research goes with --track")
        names = a.dataset or [d for d in corpus.datasets() if tables.scored(d)]
        if a.parity and a.json:
            parser.error("--parity prints a comparison, not JSON")
        if a.parity:
            if not (measured := [d for d in names if "challenge_measures" in corpus.descriptor(d)]):
                parser.error("--parity checks a Learn2Reg task's zero field against the organizers': none among these datasets")
            sys.exit(0 if all([tables.parity(d) for d in measured]) else 1)
        if a.track and a.track not in corpus.tracks():
            close = difflib.get_close_matches(a.track, corpus.tracks(), n=3)
            parser.error(f"no track {a.track}: " + (f"did you mean {', '.join(close)}?" if close else "fidopt table --track lists them"))
        if a.json:
            from .site import finite
            print(json.dumps(finite({a.track: [{"method": method, **line} for method, line in tables.track(a.track, a.research)]}
                                    if a.track else listed(names))))
        elif a.track:
            tables.show_track(a.track, a.research)
        for name in [] if a.track or a.json else names:
            tables.show(name, structures=a.structures)
        from . import run
        from .boards.published import UNREAD
        sys.exit(1 if UNREAD or run.UNREAD or corpus.UNREAD and not a.dataset else 0)  # a board without all its lines must not pass for whole
    elif a.command == "publish":
        from .boards.published import publish
        sent = publish(drop=a.drop)
        for repository, at in sent.items():
            print(repository, at, flush=True)
    elif a.command == "site":
        from .site import build
        print(build(a.out), flush=True)
    elif a.command == "scout":
        from .boards import published
        found = published.answers()
        if not found:
            return print("no answer yet")
        print(f"{'':<26}{'right':>7}{'wrong':>7}{'other':>7}")
        for kind in (lambda r: "every remark", lambda r: r["defect"], lambda r: f"{int(10 * r['confidence']) * 10}% sure"):
            for what in sorted({kind(r) for r in found}):
                said = [r["said"] for r in found if kind(r) == what]
                print(f"{what:<26}" + "".join(f"{said.count(s):>7}" for s in ("right", "wrong", "other")) + f"{said.count('right') / len(said):>7.0%}")
        print("\n".join(["", *(f"{r['said']}: {r['defect']}, https://huggingface.co/datasets/{r['report']}/report.json {r['id']} ({r['date']})" for r in found if r["said"] != "right")]))
    elif a.command == "corrections":
        from .corpus import corrections
        if a.accept and not a.pull_request:
            parser.error("--accept takes the address of one")
        if a.pull_request:
            return print("\n".join((corrections.accept if a.accept else corrections.compare)(a.pull_request)))
        found = corrections.listed()
        for line in found:
            print(f"{line['url']}  {line['at'][:10]}  {line['by']}: {line['title']}")
        if corrections.UNREAD:
            sys.exit(1)
        if not found:
            print("no correction open: a dataset's page on fidopt.io shows those already answered", file=sys.stderr)
    elif a.command == "setup":
        from .run import setup
        setup()
    elif a.command == "check":
        from .run.check import check, check_on, declared
        if a.method == "identity":
            parser.error("identity is no app: there is nothing to check")
        if a.on:
            try:
                dataset_name(a.on[0])
            except argparse.ArgumentTypeError as error:
                parser.error(f"argument --on: {error}")
        if a.on or "FIDOPT_DATA" in os.environ:  # as a development run: its times are never published, so it shares the GPU
            os.environ["FIDOPT_RESULTS"] = str(corpus.development_results())
        sys.exit(0 if declared(a.method) and (check_on(a.method, *a.on, a.gpu) if a.on else check(a.method, a.gpu)) else 1)
