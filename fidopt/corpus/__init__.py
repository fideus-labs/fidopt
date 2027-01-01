"""The corpus: one folder per dataset, its cases by split as the corpus repositories hold them, the same file names
everywhere. A split is ``test`` (the descriptor's ``cases``), ``development`` (its ``development``, and those brought
up on this machine, listed in ``$FIDOPT_DATA/<dataset>/development.json``) or ``train`` (any other case).

    $FIDOPT_DATA/<dataset>/<split>/<case>/
        fixed.ome.zarr, moving.ome.zarr              the pair (CT in Hounsfield units)
        fixed_mask.ome.zarr, moving_mask.ome.zarr    optional: the masks a method may use, each on its image's grid
        truth/fixed_labels.ome.zarr, truth/moving_labels.ome.zarr        optional
        truth/fixed_labels_<set>.ome.zarr, truth/moving_labels_<set>.ome.zarr   optional, never ranked but for the set "organs"
        truth/fixed_landmarks.csv, truth/moving_landmarks.csv            optional: x,y,z in mm (LPS), one point a row

A segmentation dataset (``"task": "segmentation"``) has one image a case:
    $FIDOPT_DATA/<dataset>/<split>/<case>/
        image.ome.zarr                           the image
        mask.ome.zarr                            optional: the mask a method may use
        truth/labels.ome.zarr                    the label map, its labels named in the descriptor (``truth.labels``)
        truth/ignore.ome.zarr                    optional: a region taken out of both maps before scoring (a protocol's)
A synthesis dataset (``"task": "synthesis"``) has the same files, the image in the source modality, and
        truth/target.ome.zarr                    the real image of the target modality, on the image's grid
Every image, mask and label map is one OME-Zarr store (large.py says what it holds; store.py reads one as the image
it was written from, voxel for voxel, and gives a method the NIfTI it expects).
A dataset may take its cases from another's pairs without a file copied (``"from"`` in its descriptor): each image
of a pair is a segmentation case, ``<pair>/<side>``, with that side's mask and label map; a pair is a synthesis case,
its ``source`` image and its ``target``. What it inherits, its cases, its development cases, its label names, its
license, ``descriptor`` resolves; and the partition follows the image: a test pair's images are test cases.
A large dataset (``"large": true``: whole slides, light-sheet volumes) has images that do not fit in memory: its
stores are built block by block and read a level at a time (large.py).

What a method may read sits beside the pair; what it is scored against sits in truth/, which a method is never given.
A 2D dataset (``"dimension": 2`` in its descriptor) has the same files in 2D: images as delivered, a color or
multiband one a vector a pixel, and landmarks x,y. Its ``"unit"`` names the unit of its spacing and of every distance
measured on it: the unit of the provider's pixel size (µm for a slide, m for a satellite image), or ``"px"`` with a
spacing of 1 when none is given. Everywhere else the unit is the mm.
A dataset is described by <name>/dataset.json in the corpus repository of its license on Hugging Face (CORPORA): its
modalities, its cases, where it comes from. Nothing else about a dataset lives in the code.

Where a dataset has an official split, its test cases are that split. Where it has none, they are drawn: the
descriptor's ``draw`` states the seed, the count and, when the dataset mixes sources, the strata, and its
``development`` cases, public for tuning, never enter the draw.
"""
import contextlib
import functools
import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import huggingface_hub

#: The corpus on Hugging Face, one repository a license, never mixed: the datasets that may be used for any purpose
#: (an open license), then the others (restricted, and those not redistributed: a descriptor without its cases). Each holds one folder
#: a dataset: its descriptor, license, prepare.py, checksums, alignment, thumbnail, transforms, and its development and
#: test cases; the first also the maintainers' surveys (screening.json, truth_tools.json) and the tools the prepare scripts
#: share (tools/), which no dataset changes.
CORPORA = {"open": "fideus-labs/fidopt", "restricted": "fideus-labs/fidopt-restrictive"}


def corpus_of(license: str) -> str:
    """The corpus repository of a dataset of this license: those open to any use have their own."""
    return CORPORA["open" if use(license) == "open" else "restricted"]
#: The folders of a corpus repository that are not read to know its datasets: the cases themselves
CASES = {"development", "test"}
#: The folder of a corpus repository that holds the tools the prepare scripts share
TOOLS = "tools"
#: The file of a dataset's folder that holds its challenge's own leaderboards, as the challenge shows them
#: (skills/add-dataset/scripts/leaderboard.py)
LEADERBOARDS = "leaderboards.json"


#: The repository and revision of each fetched copy, to fetch a dataset's own files when it is first used
_FETCHED: dict[Path, str] = {}
#: The dataset folders whose fetch failed in this process (offline): not tried again
_UNREACHED: set[Path] = set()


def _download(repo: str, revision: str, files: list[str]) -> None:
    """These files of the repository, fetched by eight at a time."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda path: huggingface_hub.hf_hub_download(repo, path, repo_type="dataset", revision=revision), files))


def _fetch(repo: str) -> Path:
    """The repository at its last revision, as far as knowing its datasets takes: its root's files, its tools/ and each
    dataset's descriptor, each downloaded once a revision; the rest of a dataset's folder comes when it is first used
    (``folder``). A revision is fetched once (``.fetched`` in its folder), and the hub is asked for the revision only. One that
    cannot be fetched whole leaves the last that was; without any, the repository is in UNREAD."""
    from concurrent.futures import ThreadPoolExecutor
    first = Path(huggingface_hub.hf_hub_download(repo, ".gitattributes", repo_type="dataset"))  # the revision, or the cached one offline
    _FETCHED[first.parent] = repo
    whole = first.parent / ".fetched"
    if whole.exists():
        return first.parent
    api, revision = huggingface_hub.HfApi(), first.parent.name

    def descriptor_of(name: str) -> None:
        try:
            huggingface_hub.hf_hub_download(repo, f"{name}/dataset.json", repo_type="dataset", revision=revision)
        except huggingface_hub.errors.LocalEntryNotFoundError:  # the network, not the hub: the handler below, and no .fetched
            raise
        except huggingface_hub.errors.EntryNotFoundError:  # a folder that is no dataset
            pass

    try:
        top = list(api.list_repo_tree(repo, repo_type="dataset", revision=revision))
        files = [e.path for e in top if not isinstance(e, huggingface_hub.RepoFolder)]
        files += [e.path for e in api.list_repo_tree(repo, TOOLS, repo_type="dataset", revision=revision, recursive=True)
                  if not isinstance(e, huggingface_hub.RepoFolder)] if any(e.path == TOOLS for e in top) else []
        _download(repo, revision, files)
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(descriptor_of, [e.path for e in top if isinstance(e, huggingface_hub.RepoFolder) and e.path != TOOLS]))
        whole.touch()
    except Exception as error:  # offline (huggingface_hub 2 raises httpx2 errors, not OSError): what was fetched before
        if last := max(first.parent.parent.glob("*/.fetched"), key=lambda p: p.stat().st_mtime, default=None):
            print(f"fidopt: {repo} not updated ({type(error).__name__}): its last copy is read", file=sys.stderr)
            _FETCHED[last.parent] = repo
            return last.parent
        print(f"fidopt: {repo} could be read in part only ({type(error).__name__})", file=sys.stderr)
        UNREAD.add(repo)
    return first.parent


def _fetch_dataset(here: Path) -> None:
    """The dataset's folder of a fetched copy, all but its cases: its license, prepare.py, checksums, alignment,
    thumbnail, transforms; once a revision (``.fetched`` in the folder)."""
    repo, revision, done = _FETCHED[here.parent], here.parent.name, here / ".fetched"
    if done.exists() or here in _UNREACHED:
        return
    api, files, todo = huggingface_hub.HfApi(), [], [here.name]
    try:
        while todo:
            found = [e for path in todo for e in api.list_repo_tree(repo, path, repo_type="dataset", revision=revision)]
            files += [e.path for e in found if not isinstance(e, huggingface_hub.RepoFolder)]
            todo = [e.path for e in found if isinstance(e, huggingface_hub.RepoFolder) and Path(e.path).name not in CASES]
        _download(repo, revision, files)
        done.touch()
    except Exception as error:  # offline: what was fetched before, the hub not asked again by this process
        _UNREACHED.add(here)
        print(f"fidopt: {here.name} not updated ({type(error).__name__}): its last copy is read", file=sys.stderr)


#: The corpus repositories folders() could not read (offline, no access): their datasets are unknown to this process
UNREAD: set[str] = set()


@functools.cache
def folders() -> list[Path]:
    """Where datasets are described, the first that holds one winning: the folders of FIDOPT_DATASETS (a local copy of
    a corpus repository: a dataset being added or changed, before its pull request), then the corpus repositories,
    fetched without their cases. A repository this account cannot read, or not fetched before and offline, is left
    out, and said so."""
    found = [Path(p) for p in os.environ.get("FIDOPT_DATASETS", "").split(os.pathsep) if p]
    for repo in CORPORA.values():
        try:
            found.append(_fetch(repo))
        except (huggingface_hub.errors.GatedRepoError, huggingface_hub.errors.LocalEntryNotFoundError, huggingface_hub.errors.RepositoryNotFoundError) as error:
            print(f"fidopt: {repo} could not be read ({type(error).__name__}): its datasets are left out", file=sys.stderr)
            UNREAD.add(repo)
    return found


@functools.cache
def _index() -> dict[str, Path]:
    return {p.parent.name: p.parent for f in reversed(folders()) for p in f.glob("*/dataset.json")}


def held_by(dataset: str) -> str:
    """The corpus repository that holds the dataset; of a local copy (FIDOPT_DATASETS), the one its folder is named after."""
    here = _index()[dataset].parent
    return _FETCHED.get(here) or next((repo for repo in CORPORA.values() if repo.endswith(f"/{here.name}")), here.name)


def folder(dataset: str) -> Path:
    """The folder that describes the dataset."""
    if dataset not in _index():
        raise SystemExit(f"no dataset {dataset} in {', '.join(map(str, folders()))}")
    if (here := _index()[dataset]).parent in _FETCHED:  # not a local copy (FIDOPT_DATASETS)
        _fetch_dataset(here)
    return here


@functools.cache
def dataset_file(dataset: str, relative: str) -> Path:
    """One file of the dataset's folder, fetched alone where the folder was not (a board reads its checksums, not its
    thumbnail and prepare.py); its path, whether the dataset has it or not."""
    here = _index().get(dataset) or folder(dataset)
    if here.parent in _FETCHED and not (here / ".fetched").exists():
        with contextlib.suppress(huggingface_hub.errors.EntryNotFoundError, OSError):  # none, or offline: what the cache holds
            huggingface_hub.hf_hub_download(_FETCHED[here.parent], f"{dataset}/{relative}", repo_type="dataset", revision=here.parent.name)
    return here / relative


def writable(dataset: str) -> Path:
    """The folder of the dataset to change: a local copy (FIDOPT_DATASETS) only. The hub's copy is the cache's, whose
    files a write would change for every later command, unseen: it is refused."""
    if (here := folder(dataset)).parent in _FETCHED:
        raise SystemExit(f"{dataset} is read from the hub here: copy it with its files, not the cache's links "
                         f"(cp -rL {here} <folder>/ && rm -f <folder>/{dataset}/.fetched), name that folder in FIDOPT_DATASETS to change it (docs/add-dataset.md), "
                         "then open its pull request")
    return here


@functools.cache
def _module(path: Path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(f"{path.parent.name}_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tool(name: str):
    """A module the prepare scripts share, the maintainers' (tools/<name>.py at the root of a corpus repository)."""
    return _module(common(f"{TOOLS}/{name}.py"))


def sibling(dataset: str):
    """The prepare.py of ``dataset``, whose functions another dataset's reuses."""
    return _module(folder(dataset) / "prepare.py")


def common(name: str) -> Path:
    """A survey of the maintainers (screening.json, truth_tools.json, licenses.json): the first folder's that holds it."""
    if not folders():
        raise SystemExit("no corpus repository could be read: offline, and none fetched before")
    return next((f / name for f in folders() if (f / name).exists()), folders()[0] / name)

#: The file at the root of the corpus that lists every license a dataset or a method names: its name, its text, its use
LICENSES = "licenses.json"


@functools.cache
def licenses() -> dict[str, dict]:
    """{SPDX identifier: {name, url, use}}. The use it leaves: ``open``, any purpose, commercial included; ``restricted``,
    non-commercial, research only or terms of its own; ``ask``, data that is not redistributed."""
    return json.loads(common(LICENSES).read_text())["licenses"]


@functools.cache
def archives() -> list[dict]:
    """The archives that set terms on all they give, whatever its license: {name, doi, page, terms}, ``doi`` and ``page``
    the patterns of one dataset of theirs."""
    return json.loads(common(LICENSES).read_text())["archives"]


def archived(info: dict) -> list[dict]:
    """The archives a dataset's images come from, as its origin and its credit name them."""
    named = " ".join([info.get("credit", ""), *info.get("origin", [])])
    return [a for a in archives() if re.search(f"{a['doi']}|{a['page']}", named, re.I)]


def use(license: str | None) -> str:
    """The use an SPDX expression leaves, its narrowest part's; one that names no license, or one not listed, is restricted."""
    return max((licenses().get(part, {}).get("use", "restricted") for part in (license or "").split(" AND ")), key=("open", "restricted", "ask").index)


def license_name(license: str | None, closed: bool = False) -> str:
    """An SPDX expression in words, or its parts that are not open alone."""
    parts = [part for part in (license or "").split(" AND ") if part and not (closed and use(part) == "open")]
    return " and ".join(licenses().get(part, {}).get("name", part) for part in parts) or "no license declared"


def restriction(info: dict) -> str | None:
    """What is marked beside a dataset or a method that is not open: the parts of its license (``license``) that are not,
    or the license of the data its weights learned from (``training_license``). None when both are. Terms nobody could
    establish (``NOASSERTION``, a part of the training data) mark nothing: the method's page says them."""
    if use(info.get("license")) != "open":
        return license_name(info.get("license"), closed=True)
    data = " AND ".join(part for part in info.get("training_license", "NONE").split(" AND ") if part not in ("NONE", "NOASSERTION"))
    return f"trained on data under {license_name(data, closed=True)}" if data and use(data) != "open" else None


def root() -> Path:
    if "FIDOPT_DATA" not in os.environ:
        raise SystemExit("FIDOPT_DATA is not set: the folder that holds the corpus, one folder per dataset.")
    return Path(os.environ["FIDOPT_DATA"])


#: A dataset's cases by split, as the corpus repositories hold them: $FIDOPT_DATA/<dataset>/<split>/<case>
SPLITS = ("test", "development", "train")
PARTIAL = ".downloading"  # in a split's folder while its download runs, and after one that was stopped


def development_results() -> Path:
    """Where the rows of development runs go: $FIDOPT_DATA/results, never among the benchmark's (results())."""
    return root() / "results"


def download(dataset: str, split: str) -> list[str]:
    """The dataset's cases of the split as its corpus repository keeps them built, downloaded into
    $FIDOPT_DATA/<dataset>/<split>/ at the revision read; the names of the cases there."""
    from tqdm.contrib.concurrent import thread_map
    here = folder(dataset).parent
    if here in _FETCHED:  # a local copy (FIDOPT_DATASETS) has its cases built, not downloaded
        repo, revision = _FETCHED[here], here.name  # the split's folder listed alone: the whole repository is 100 000 files
        try:
            files = {e.path: e.size for e in huggingface_hub.HfApi().list_repo_tree(repo, f"{dataset}/{split}", repo_type="dataset", revision=revision,
                                                                                    recursive=True) if not isinstance(e, huggingface_hub.RepoFolder)}
        except huggingface_hub.errors.EntryNotFoundError:  # no case of that split on the hub
            files = {}
        except Exception as error:  # the network (huggingface_hub 2 raises httpx2 errors, not OSError), offline mode
            print(f"{repo} could not be listed ({type(error).__name__}): {dataset}/{split} as it is here", file=sys.stderr)
            files = {}
        kept = root() / dataset / split
        if files and kept.exists() and not os.access(kept, os.W_OK):  # someone else keeps them
            from . import build
            if (kept / PARTIAL).exists() or not build.verify(dataset, split == "development"):
                raise SystemExit(f"{kept} is not what the corpus holds now, and you may not write there: whoever keeps it runs "
                                 f"fidopt get {dataset}{' --test' if split == 'test' else ''}")
        elif files:
            kept.mkdir(parents=True, exist_ok=True)
            (part := kept / PARTIAL).touch()  # present() refuses its cases until the end
            thread_map(lambda path: huggingface_hub.hf_hub_download(repo, path, repo_type="dataset", revision=revision, local_dir=root()), files,
                       max_workers=8, desc=f"{dataset}/{split}: {len(files)} files, {weight(sum(files.values()))}")
            part.unlink(missing_ok=True)  # another get of the split may have ended first
    got = root() / dataset / split
    return sorted(p.name for p in got.iterdir() if p.is_dir() and not p.name.startswith(".")) if got.is_dir() else []


def development_cases(dataset: str) -> list[str]:
    """The dataset's development cases: those brought up on this machine (``grow``), else the descriptor's."""
    grown = root() / dataset / "development.json"
    return written(grown) if grown.exists() else descriptor(dataset).get("development", [])


def case_folder(dataset: str, name: str) -> Path:
    """Where a case is: $FIDOPT_DATA/<dataset>/<split>/<case>, its split test, development, or train for any other."""
    split = "test" if name in descriptor(dataset)["cases"] else "development" if name in development_cases(dataset) else "train"
    return root() / dataset / split / name


def results() -> Path:
    """Where rows are written and read before they are published: results/ of the current folder, unless
    FIDOPT_RESULTS names another folder (tuning writes its rows apart, never among the benchmark's)."""
    return Path(os.environ.get("FIDOPT_RESULTS", "results"))


def datasets() -> list[str]:
    return sorted(_index())


def weight(size: int) -> str:
    return f"{size / 1e9:.1f} GB" if size >= 1e9 else f"{size / 1e6:.0f} MB"


def sizes() -> dict[str, int]:
    """The bytes ``fidopt get`` downloads of each dataset, its test and development cases together, as the partitions.json
    of its corpus repository says (hf_card.py): nothing for a dataset whose cases no repository holds."""
    return {name: d["bytes"] for f in reversed(folders()) if (path := f / "partitions.json").exists()
            for name, d in json.loads(path.read_text())["datasets"].items() if d.get("bytes")}


def written(path: Path) -> dict:
    """What a JSON file written by hand says, a descriptor or an app.json: one that is not JSON is refused by its name."""
    try:
        return json.loads(path.read_text())
    except ValueError as error:
        raise SystemExit(f"{path} is not JSON: {error}") from None


#: What each file people write says, one name a fact: docs/files.md shows it
CONTRACT = Path(__file__).parents[1] / "contract.json"


def flaws(kind: str, info: dict) -> list[str]:
    """What is wrong with what a file of this kind says (contract.json), its licenses among those licenses.json lists."""
    from jsonschema import Draft202012Validator  # here: few commands need it
    contract = Draft202012Validator({**json.loads(CONTRACT.read_text()), "$ref": f"#/$defs/{kind}"})
    presets = info.get("presets") if isinstance(info, dict) else None
    said = [info, *(presets.values() if isinstance(presets, dict) else [])]  # a preset names its own as its app does
    parts = {part for facts in said if isinstance(facts, dict) for key in ("license", "training_license")
             if isinstance(facts.get(key), str) and (key, facts[key]) != ("training_license", "NONE")  # NONE: it learned from no data, and stands alone
             for part in facts[key].split(" AND ")}
    return ([f"{'.'.join(map(str, e.absolute_path)) or 'the file'}: {e.message}"[:300] for e in contract.iter_errors(info)]
            + [f"{part} is not in {LICENSES}, with its name and the use it leaves" for part in sorted(parts - {*licenses()})])


def descriptor(dataset: str) -> dict:
    """The dataset's descriptor; one derived from another (``from``) with what it takes from it filled in."""
    here = _index().get(dataset) or folder(dataset)  # the descriptor alone: the rest of its folder is not needed
    info = written(here / "dataset.json")
    if "from" in info:
        spec, source = info["from"], descriptor(info["from"]["dataset"])
        sides = spec.get("images", [None])  # one case an image, or one a pair
        for key in ("cases", "development"):
            if key in source:
                info.setdefault(key, [f"{pair}/{side}" if side else pair for pair in source[key] for side in sides])
        for key in ("license", "license_note", "credit", "origin", "anatomy", "dimension", "unit"):
            if key in source:
                info.setdefault(key, source[key])
        if "images" in spec and "labels" not in spec:  # its main labels; a synthesis segments both images itself
            info.setdefault("truth", {}).setdefault("labels", source.get("truth", {}).get("labels", {}))
    if task(info) == "segmentation":  # a structure not produced has no distance: ranked, HD95 would reward leaving it out
        info["unranked"] = sorted({*info.get("unranked", ()), "hd95"})
    return info


def admitted(dataset: str) -> bool:
    """Is the dataset on the official leaderboards? Its license must be open (``license``, every part of it). And the maintainers must have accepted it: a dataset brought to the benchmark carries ``"unofficial": true``
    until then, and is ranked on the research board only."""
    info = descriptor(dataset)
    return not info.get("unofficial") and use(info.get("license")) == "open"


def task(info: dict) -> str:
    """The task a dataset's descriptor or a method's app.json names: ``registration`` unless it says otherwise."""
    return info.get("task", "registration")


def slug(method: str) -> str:
    """A method's name as a folder's or an address's: its ``/``, ``:`` and ``#`` written ``--``, which the name of a
    Hugging Face repository never holds (fideus-labs--fidopt-registration--CorrField--l2r). A name that holds -- itself
    (in a revision, an app's folder, a preset) would read back as another method's: it is refused."""
    if "--" in method:
        raise SystemExit(f"{method}: a method's name holds no --, which separates its parts in the name of a folder")
    return re.sub("[/:#]", "--", method)


def settings(method: str, given: list[str] | None) -> str:
    """The name of a method run with settings of its own (--set): a line of its own on the development board."""
    return " ".join([method, *(given or [])])


def unslug(name: str) -> str:
    """The method a folder is named after (``slug``); a name that is not an app's is the method's own."""
    parts = name.split("--")
    return f"{parts[0]}/{parts[1]}:{parts[2]}" + "".join(f"#{preset}" for preset in parts[3:]) if len(parts) > 2 else name


#: The two usage lines every prepare.py's docstring holds (docs/add-dataset.md, "The prepare.py interface"), a description after them at most
PREPARE_USAGE = (r"^ {4}python prepare\.py RAW OUT \[CASE \.\.\.\](?: +\S.*)?$",
                 r"^ {4}python prepare\.py --pool OUT(?: {2,}\S.*)?$")
#: The third, where a prepare.py makes its labels in a further step, on the cases already prepared in OUT
LABELS_USAGE = r"^ {4}python prepare\.py --labels OUT \[CASE \.\.\.\](?: +\S.*)?$"


def _usage(script: Path) -> str:
    text = script.read_text()
    return text.split('"""')[1] if '"""' in text else ""


def standard_prepare(script: Path) -> bool:
    """Whether a prepare.py has the one interface: the two usage lines in its docstring, as they are."""
    return all(re.search(line, _usage(script), re.M) for line in PREPARE_USAGE)


def labels_step(script: Path) -> bool:
    """Whether a prepare.py makes its labels in a further step, ``python prepare.py --labels OUT [CASE ...]``."""
    return re.search(LABELS_USAGE, _usage(script), re.M) is not None


#: What a method returns on a case of each task, as a message names it.
RESULTS = {"registration": "field", "segmentation": "label map", "synthesis": "synthetic image"}


def label_map_flaw(values) -> str | None:
    """Why an array is no label map, or None: a label map holds whole numbers, 0 or more, within int32's range."""
    import numpy as np

    if np.issubdtype(values.dtype, np.floating) and not (np.isfinite(values).all() and np.array_equal(values, np.round(values))):
        return "it holds values that are not whole numbers"
    if values.size and values.min() < 0:
        return "it holds negative values"
    if values.size and values.max() > np.iinfo(np.int32).max:
        return "it holds values out of int32's range"
    return None


@functools.cache
def tracks() -> dict:
    """The boards. A track is defined in the descriptors of the datasets it ranks, the same in each (``tracks``: its
    name, its ``title``, and ``apart`` why it is shown apart, ``truth``, ``note`` when it says them); its task is theirs."""
    found = {}
    for name in datasets():
        info = descriptor(name)
        for track, spec in info.get("tracks", {}).items():
            found.setdefault(track, {**spec, "task": task(info), "datasets": []})["datasets"].append(name)
    return found


def shuffled(names, salt: str) -> list[str]:
    """The names in the order of sha256("<salt>:<name>"): a shuffle anyone can redo, whatever the language."""
    return sorted(names, key=lambda name: hashlib.sha256(f"{salt}:{name}".encode()).hexdigest())


def _strata(spec: dict, pool) -> list[set[str]]:
    """The names of ``pool`` in each stratum of a draw: those it lists, or that begin as one of its ``"site_a_*"`` says."""
    listed = [(set(names), tuple(n[:-1] for n in names if n.endswith("*"))) for names in spec["strata"].values()]
    return [{n for n in pool if n in names or n.startswith(starts)} for names, starts in listed]


def draw(dataset: str, pool: list[str], development: list[str] | None = None) -> list[str]:
    """The dataset's test cases out of the pool (its cases that have a ground truth): the development cases (the
    descriptor's, or these) and the draw's ``held_out`` (cases left out when it was made, such as development cases
    since taken from another split) never enter, and each stratum gives in proportion to its share of what is left
    (largest remainders first)."""
    info = descriptor(dataset)
    if not (spec := info.get("draw")):
        raise SystemExit(f"{dataset} has no draw: its test cases are its provider's split, as its descriptor lists them")
    pool = set(pool) - set(info.get("development", []) if development is None else development) - set(spec.get("held_out", []))
    strata = _strata(spec, pool) if "strata" in spec else [pool]
    if wrong := [name for name in sorted(pool) if sum(name in s for s in strata) != 1]:
        raise SystemExit(f"{dataset}: not in one stratum exactly: {', '.join(wrong[:5])}")
    if len(pool) < spec["count"]:
        raise SystemExit(f"{dataset}: {len(pool)} eligible cases (with a ground truth, neither development nor held out), "
                         f"and the draw takes {spec['count']}: --from names the folder prepare.py --pool writes")
    share = [spec["count"] * len(s) / len(pool) for s in strata]
    take = [int(x) for x in share]
    for i in sorted(range(len(strata)), key=lambda i: take[i] - share[i])[:spec["count"] - sum(take)]:
        take[i] += 1
    salt = f"{spec['seed']}:{spec.get('name', dataset)}"  # ``name``: a draw made under another name keeps that name's order
    return sorted(name for s, k in zip(strata, take) for name in shuffled(s, salt)[:k])


def test_split(dataset: str, pool: list[str]) -> list[str]:
    """The cases of ``pool`` the test cases were drawn from: those of the draw's strata, or, for a draw that takes every
    case it is given (a provider's test split taken whole), the test and held-out cases. The rest of a pool, which
    prepare.py --pool lists whole, is another split of the provider (its training set, say): the draw owes it nothing."""
    info = descriptor(dataset)
    spec = info.get("draw") or {}
    if "strata" in spec:
        inside = set().union(*_strata(spec, pool))
    elif spec.get("count") == len(info["cases"]):
        inside = {*info["cases"], *spec.get("held_out", [])}
    else:
        return list(pool)
    return [name for name in pool if name in inside]


def shared(dataset: str, names) -> dict[str, str]:
    """The cases of ``names`` that share a subject with a test case, each with that test case, <dataset>/<case>: a test
    case of a dataset that holds the same subjects under the same names (the descriptor's ``shared_subjects.datasets``),
    or a case the descriptor names (``shared_subjects.cases``: another scan of a test subject, a subject named otherwise)."""
    spec, names = descriptor(dataset).get("shared_subjects", {}), set(names)
    found = {case: test for case, test in spec.get("cases", {}).items() if case in names}
    for other in spec.get("datasets", []):
        found.update({case: f"{other}/{case}" for case in names & set(descriptor(other)["cases"]) if case not in found})
    return found


def development(dataset: str, pool: list[str], count: int, avoid: list[str] = (), have: list[str] | None = None) -> list[str]:
    """The dataset's development cases brought up to ``count`` out of the pool: those it has, then the last cases of
    the seeded order, each stratum in proportion to its share of what the test draw left, as that draw takes them
    (the stratum furthest below its share gives the next one), each kept only if the test cases drawn stay the same. The
    cases to ``avoid`` (a test patient's other scans, a test subject in another pair) stay in the pool for the draw
    and never become development. A pool that holds none of the test cases is another split (a training set, when
    the test cases are the provider's or drawn from its test set): it owes the draw nothing and is taken in its
    seeded order, and the part of a pool outside the test split (test_split) is one more stratum. ``have``: the cases to
    start from when they are not the descriptor's (a split brought up before)."""
    info = descriptor(dataset)
    spec, test = info.get("draw"), sorted(info["cases"])
    out = {*(spec or {}).get("held_out", [])}  # another dataset's patients, say: never a development case either
    have = [name for name in (info.get("development", []) if have is None else have) if name not in out]
    drawn = bool(spec) and bool(set(test) & set(pool))  # the pool the test cases came out of
    split = test_split(dataset, pool) if drawn else pool
    if drawn and draw(dataset, split) != test:
        raise SystemExit(f"{dataset}: this pool does not give the test cases the descriptor holds")
    left = set(pool) - set(test) - set(have) - set(avoid) - out
    strata = _strata(spec, {*split, *have}) if drawn and "strata" in spec else [set(split)]
    if drawn and (other := set(pool) - set(split)):  # another split of the provider: the draw never sees it
        strata.append(other)
    queues = [shuffled(left & s, f"{spec['seed'] if spec else 2026}:{(spec or {}).get('name', dataset)}")[::-1] for s in strata]
    taken = [len(set(have) & s) for s in strata]
    share = [len(q) + t for q, t in zip(queues, taken)]  # a stratum's development cases and what is left of it
    while len(have) < count:
        for i in sorted((i for i, q in enumerate(queues) if q), key=lambda i: (taken[i] + 0.5) / share[i]):
            if not drawn or draw(dataset, split, have + queues[i][:1]) == test:
                have.append(queues[i].pop(0))
                taken[i] += 1
                break
        else:
            break  # no stratum can give one more without changing the test cases
    return have

#: A case's files by role, in its own folder; a dataset derived from another names a pair's files instead.
FILES = {"image": "image.ome.zarr", "mask": "mask.ome.zarr", "labels": "truth/labels.ome.zarr", "ignore": "truth/ignore.ome.zarr",
         "target": "truth/target.ome.zarr"}


@dataclass(frozen=True)
class Case:
    dataset: str
    name: str
    folder: Path
    files: dict = field(default_factory=lambda: dict(FILES), compare=False)  # the files, not the identity

    @property
    def slug(self) -> str:
        """The name as a file name: a case taken from a pair's side, ``<pair>/<side>``, is ``<pair>__<side>`` on disk and
        in KonfAI's groups; the rows keep the name."""
        return self.name.replace("/", "__")

    def _optional(self, relative: str) -> Path | None:
        if not relative:  # a file the case's kind has none of ("target" of a segmentation drawn from pairs)
            return None
        path = self.folder / relative
        return path if path.exists() else None

    @property
    def large(self) -> bool:
        """Images too large for memory, read a level at a time (large.py): the descriptor's ``"large"``."""
        return ((self.folder / "fixed.ome.zarr").exists() and self.dataset in _index()
                and bool(descriptor(self.dataset).get("large")))

    @property
    def fixed(self) -> Path:
        return self.folder / "fixed.ome.zarr"

    @property
    def moving(self) -> Path:
        return self.folder / "moving.ome.zarr"

    @property
    def fixed_mask(self) -> Path | None:
        return self._optional("fixed_mask.ome.zarr")

    @property
    def moving_mask(self) -> Path | None:
        return self._optional("moving_mask.ome.zarr")

    @property
    def image(self) -> Path:
        """A segmentation case's image."""
        return self.folder / self.files["image"]

    @property
    def mask(self) -> Path | None:
        return self._optional(self.files["mask"])

    @property
    def target(self) -> Path | None:
        """A synthesis case's real image of the target modality."""
        return self._optional(self.files["target"])

    @property
    def truth_labels(self) -> Path | None:
        """A segmentation case's label map."""
        return self._optional(self.files["labels"])

    @property
    def ignore(self) -> Path | None:
        """A region a segmentation protocol takes out of both maps before scoring."""
        return self._optional(self.files["ignore"])

    @property
    def labels(self) -> tuple[Path, Path] | None:
        pair = self._optional("truth/fixed_labels.ome.zarr"), self._optional("truth/moving_labels.ome.zarr")
        return pair if all(pair) else None

    @property
    def other_labels(self) -> dict[str, tuple[Path, Path]]:
        """The case's other label sets (tumors that change under treatment, a network's organs next to expert
        labels): each scored like the labels and never ranked, but for the set "organs" (tables.ranked)."""
        names = sorted(p.name[len("fixed_labels_"):].removesuffix(".ome.zarr") for p in (self.folder / "truth").glob("fixed_labels_*.ome.zarr"))
        pairs = {name: (self._optional(f"truth/fixed_labels_{name}.ome.zarr"), self._optional(f"truth/moving_labels_{name}.ome.zarr")) for name in names}
        return {name: pair for name, pair in pairs.items() if all(pair)}

    @property
    def landmarks(self) -> tuple[Path, Path] | None:
        pair = self._optional("truth/fixed_landmarks.csv"), self._optional("truth/moving_landmarks.csv")
        return pair if all(pair) else None


def recorded(dataset: str) -> dict[str, str]:
    """{<case>/<file>: checksum} of its cases, test and development, as its repository records them."""
    return {k: v for f in ("checksums.json", "checksums_development.json") if (path := dataset_file(dataset, f)).exists()
            for k, v in json.loads(path.read_text()).items()}


def builds(dataset: str, names) -> dict[str, str | None]:
    """What each case was built as: a digest of the checksums the repository records for its pair's files (a derived
    case's pair is in its source dataset), None when none are recorded. A row keeps it (``built``); a row of another
    build is stale: run again, and not ranked."""
    spec = descriptor(dataset).get("from")
    sums = recorded(spec["dataset"] if spec else dataset)
    out = {}
    for name in names:
        pair = name.rsplit("/", 1)[0] if spec and "images" in spec else name
        mine = sorted((k, v) for k, v in sums.items() if k.startswith(f"{pair}/"))
        out[name] = hashlib.sha256(json.dumps(mine).encode()).hexdigest()[:16] if mine else None
    return out


def present(dataset: str, names: list[str] | None = None) -> list[Case]:
    """The cases asked for, as ``cases`` gives them, each built under FIDOPT_DATA: a case that is not is refused before
    a method runs, which would only fail on it."""
    info, found = descriptor(dataset), cases(dataset, names)
    if part := next((c.folder.parent for c in found if (c.folder.parent / PARTIAL).exists()), None):
        raise SystemExit(f"{part} is not whole, its download runs or was stopped: fidopt get {part.parent.name}"
                         f"{' --test' if part.name == 'test' else ''} ends it")
    if absent := [c.name for c in found if not c.folder.is_dir()]:
        known = set(info["cases"]) | set(info.get("development", []))
        def some(names): return ", ".join(names[:5]) + (f" … ({len(names)} in all)" if len(names) > 5 else "") if names else "none"
        raise SystemExit(f"{', '.join(absent[:5])}{' …' if len(absent) > 5 else ''} not in {root() / dataset}: "
                         + (f"{dataset} has no such case: its development cases are {some(info.get('development', []))}, its test cases {some(info['cases'])}" if set(absent) - known else
                            f"fidopt get {dataset} brings the development cases (run them with --dev)" if set(absent) <= set(info.get("development", [])) else
                            f"fidopt get {dataset} --test brings the test cases; fidopt verify {dataset} checks them"))
    files = recorded(source := info.get("from", {}).get("dataset", dataset))
    for case in found:  # a reference that is not there would only leave its measure out of the row
        if lost := [k for k in files if k.startswith(f"{case.folder.name}/") and not (case.folder.parent / k).exists()]:
            raise SystemExit(f"{case.folder.parent / lost[0]} is missing: fidopt get {source}{' --test' * (case.folder.parent.name == 'test')} brings it back")
    return found


def cases(dataset: str, names: list[str] | None = None) -> list[Case]:
    """The dataset's test cases, in the descriptor's order, or the ``names`` asked for."""
    info = descriptor(dataset)
    if "from" not in info:
        return [Case(dataset, name, case_folder(dataset, name)) for name in (info["cases"] if names is None else names)]
    spec = info["from"]
    out = []
    for name in (info["cases"] if names is None else names):  # a pair's image of one side, or a pair's source and target
        if "images" in spec and "/" not in name:  # the folder's name on disk
            raise SystemExit(f"{dataset}: no case {name!r}: each is one image of a pair, {info['cases'][0]} say")
        pair, side = (name.rsplit("/", 1) if "images" in spec else (name, spec["source"]))
        labels = f"_{spec['labels']}" if "labels" in spec else ""  # one of the source's other label sets
        files = {"image": f"{side}.ome.zarr", "mask": f"{side}_mask.ome.zarr", "labels": f"truth/{side}_labels{labels}.ome.zarr",
                 "ignore": f"truth/{side}_ignore.ome.zarr", "target": f"{spec['target']}.ome.zarr" if "target" in spec else ""}
        out.append(Case(dataset, name, case_folder(spec["dataset"], pair), files))
    return out


def grow(dataset: str, source: Path, count: int, avoid: list[str] = ()) -> list[str]:
    """The dataset's development cases brought up to ``count`` from the cases of ``source``, by the seeded order that
    leaves the test cases as they are (corpus.development; a test patient's other scans go in ``avoid``). The cases in
    train/ stay there: a method may have been trained on them."""
    if "from" in descriptor(dataset):
        raise SystemExit(f"{dataset} takes its cases from {descriptor(dataset)['from']['dataset']}: bring that dataset's up")
    have = development_cases(dataset)
    if count <= len(have):  # brought up, never down: a case taken out of development could then be trained on
        print(f"{dataset}: {len(have)} development cases already")
        return have
    trained = [p.name for p in (root() / dataset / "train").glob("*") if p.is_dir()]
    names = development(dataset, [p.name for p in source.iterdir() if p.is_dir()], count, [*avoid, *trained], have=have)
    if len(names) < count:
        print(f"{dataset}: {len(names)} development cases, the most this dataset can give (asked for {count})"
              + f"; the {len(trained)} in {root() / dataset / 'train'} are left to training" * bool(trained))
    return names


def trainable(dataset: str, pool: list[str], avoid: list[str]) -> list[str]:
    """The cases of ``pool`` a method may train on: neither test nor development (as brought up), nor held out by the
    draw, nor in ``avoid``: the cases that share a subject with a test or development case, which only a person can name."""
    info = descriptor(dataset)
    if "from" in info:
        raise SystemExit(f"{dataset} takes its cases from {info['from']['dataset']}: train on that dataset's")
    barred = {*info["cases"], *info.get("development", []), *development_cases(dataset), *(info.get("draw") or {}).get("held_out", []), *avoid}
    return sorted(set(pool) - barred)


def warn_shared(dataset: str, names: list[str]) -> None:
    """A loud warning for the cases of ``names`` that share a subject with a test case (corpus.shared)."""
    if found := shared(dataset, names):
        lines = "".join(f"    {case}  shares a subject with  {test}\n" for case, test in sorted(found.items()))
        print(f"\n!!! {dataset}: {len(found)} of these cases share a subject with a test case:\n{lines}!!! A method tuned "
              "or trained on them is not to be scored on those test cases. --skip-shared leaves them out.\n",
              file=sys.stderr, flush=True)


def warn_exposed(dataset: str) -> None:
    """A loud warning when this machine's development or training cases share a subject with a test case of ``dataset``."""
    found = []
    for held in sorted(root().iterdir()) if root().is_dir() else ():
        if held.name in datasets():
            cases = [c.name for split in ("development", "train") if (held / split).is_dir()
                     for c in (held / split).iterdir() if c.is_dir() and not c.name.startswith(".")]
            found += [f"{held.name}/{case}" for case, test in shared(held.name, cases).items() if test.startswith(f"{dataset}/")]
    if found:
        print(f"\n!!! {len(found)} cases on this machine share a subject with a test case of {dataset}: "
              f"{', '.join(found[:8])}{' ...' if len(found) > 8 else ''}\n!!! A method tuned or trained on them may score "
              f"better on {dataset}'s test cases than it otherwise would.\n", file=sys.stderr, flush=True)


def keep(dataset: str, names: list[str]) -> None:
    """The cases of ``grow``, listed in $FIDOPT_DATA/<dataset>/development.json: the descriptor stays as it is."""
    (root() / dataset).mkdir(parents=True, exist_ok=True)
    (part := root() / dataset / "development.json.part").write_text(json.dumps(names, indent=1) + "\n")
    part.replace(part.with_suffix(""))
