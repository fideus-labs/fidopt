"""The corpus: one folder per dataset and per case, the same file names everywhere.

    $FIDOPT_DATA/<dataset>/<case>/
        fixed.ome.zarr, moving.ome.zarr              the pair (CT in Hounsfield units)
        fixed_mask.ome.zarr, moving_mask.ome.zarr    optional: the masks a method may use, each on its image's grid
        truth/fixed_labels.ome.zarr, truth/moving_labels.ome.zarr        optional
        truth/fixed_labels_<set>.ome.zarr, truth/moving_labels_<set>.ome.zarr   optional, shown and never ranked
        truth/fixed_landmarks.csv, truth/moving_landmarks.csv            optional: x,y,z in mm (LPS), one point a row

A segmentation dataset (``"task": "segmentation"``) has one image a case:
    $FIDOPT_DATA/<dataset>/<case>/
        image.ome.zarr                           the image
        mask.ome.zarr                            optional: the mask a method may use
        truth/labels.ome.zarr                    the label map, its labels named in the descriptor (``truth.labels``)
        truth/ignore.ome.zarr                    optional: a region taken out of both maps before scoring (a protocol's)
A synthesis dataset (``"task": "synthesis"``) has the same files, the image in the source modality, and
        truth/target.ome.zarr                    the real image of the target modality, on the image's grid
Every image, mask and label map is one OME-Zarr store (large.py says what it holds; store.py reads one as the image
it was written from, voxel for voxel, and gives a method the NIfTI it expects). A copy of the corpus that is not
converted yet holds the same names in .nii.gz, and is read the same: a store is taken where there is one.
A dataset may take its cases from another's pairs without a file copied (``"from"`` in its descriptor): each image
of a pair is a segmentation case, ``<pair>/<side>``, with that side's mask and label map; a pair is a synthesis case,
its ``source`` image and its ``target``. What it inherits, its cases, its development cases, its label names, its
licence, ``descriptor`` resolves; and the partition follows the image: a test pair's images are test cases.
A large dataset (``"large": true``: whole slides, light-sheet volumes) has images that do not fit in memory: its
stores are built block by block and read a level at a time (large.py).

What a method may read sits beside the pair; what it is scored against sits in truth/, which a method is never given.
A 2D dataset (``"dimension": 2`` in its descriptor) has the same files in 2D: images as delivered, a colour or
multiband one a vector a pixel, and landmarks x,y. Its ``"unit"`` names the unit of its spacing and of every distance
measured on it: the unit of the provider's pixel size (µm for a slide, m for a satellite image), or ``"px"`` with a
spacing of 1 when none is given. Everywhere else the unit is the mm.
A dataset is described by <name>/dataset.json in the corpus repository of its licence on Hugging Face (CORPORA): its
modalities, its cases, where it comes from. Nothing else about a dataset lives in the code.

Where a dataset has an official split, its test cases are that split. Where it has none, they are drawn: the
descriptor's ``draw`` states the seed, the count and, when the dataset mixes sources, the strata, and its
``development`` cases, public for tuning, never enter the draw.
"""
import functools
import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]
#: The corpus on Hugging Face, one repository a licence, never mixed: the datasets that may be used for any purpose
#: (``"use": "open"``), then those for non-commercial research only (``"use": "non-commercial"``). Each holds one folder
#: a dataset: its descriptor, licence, prepare.py, checksums, alignment, thumbnail, transforms, and its development and
#: test cases; the first also the maintainers' surveys (screening.json, truth_tools.json) and the tools the prepare scripts
#: share (tools/), which no dataset changes.
CORPORA = {"open": "fideus-labs/fidopt", "non-commercial": "fideus-labs/fidopt-restrictive"}
#: The folders of a corpus repository that are not read to know its datasets: the cases themselves
CASES = {"development", "test", "examples"}


def _fetch(repo: str) -> Path:
    """The repository at its last revision, all but its cases: each folder listed on its own (the cases are most of
    its files, a listing of the whole tree takes minutes), each file downloaded once a revision. A revision is listed
    once: fetched whole, it is marked so (``.fetched`` in its folder), and the hub is asked for the revision only."""
    from concurrent.futures import ThreadPoolExecutor

    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.hf_api import RepoFolder
    first = Path(hf_hub_download(repo, ".gitattributes", repo_type="dataset"))  # the revision, or the cached one offline
    whole = first.parent / ".fetched"
    if whole.exists():
        return first.parent
    api, revision, files, todo = HfApi(), first.parent.name, [], [None]
    try:
        with ThreadPoolExecutor(16) as pool:
            while todo:
                found = [e for entries in pool.map(lambda path: list(api.list_repo_tree(
                    repo, path, repo_type="dataset", revision=revision)), todo) for e in entries]
                files += [e.path for e in found if not isinstance(e, RepoFolder)]
                todo = [e.path for e in found if isinstance(e, RepoFolder) and Path(e.path).name not in CASES]
            list(pool.map(lambda path: hf_hub_download(repo, path, repo_type="dataset", revision=revision), files))
        whole.touch()
    except OSError as error:  # offline: what was fetched before
        print(f"fidopt: {repo} not updated ({type(error).__name__}): its last copy is read", file=sys.stderr)
    return first.parent


@functools.cache
def folders() -> list[Path]:
    """Where datasets are described, the first that holds one winning: the folders of FIDOPT_DATASETS (a local copy of
    a corpus repository: a dataset being added or changed, before its pull request), then the corpus repositories,
    fetched without their cases. A repository this account cannot read, or not fetched before and offline, is left
    out, and said so."""
    from huggingface_hub.errors import GatedRepoError, LocalEntryNotFoundError, RepositoryNotFoundError
    found = [Path(p) for p in os.environ.get("FIDOPT_DATASETS", "").split(os.pathsep) if p]
    for repo in CORPORA.values():
        try:
            found.append(_fetch(repo))
        except (GatedRepoError, LocalEntryNotFoundError, RepositoryNotFoundError) as error:
            print(f"fidopt: {repo} could not be read ({type(error).__name__}): its datasets are left out", file=sys.stderr)
    return found


@functools.cache
def _index() -> dict[str, Path]:
    return {p.parent.name: p.parent for f in reversed(folders()) for p in f.glob("*/dataset.json")}


def folder(dataset: str) -> Path:
    """The folder that describes the dataset."""
    if dataset not in _index():
        raise SystemExit(f"no dataset {dataset} in {', '.join(map(str, folders()))}")
    return _index()[dataset]


@functools.cache
def tool(name: str):
    """A module the prepare scripts share, the maintainers' (tools/<name>.py at the root of a corpus repository)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(f"fidopt_tools.{name}", common(f"tools/{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def common(name: str) -> Path:
    """A survey of the maintainers (screening.json, truth_tools.json): the first folder's that holds it."""
    return next((f / name for f in folders() if (f / name).exists()), folders()[0] / name)

# The licences a dataset of the official leaderboards may carry (SPDX identifiers): open, commercial use allowed,
# share-alike included; non-commercial, no-derivatives, research-only and unstated terms are not.
LICENCES = {"CC0-1.0", "PDDL-1.0", "CC-BY-2.0", "CC-BY-2.5", "CC-BY-3.0", "CC-BY-4.0", "ODC-By-1.0", "CC-BY-SA-3.0",
            "CC-BY-SA-4.0", "ODbL-1.0", "MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause"}


#: The licences a method is ranked under, for its code and its weights: open, and allowing commercial use. A method
#: under another (non-commercial, share-alike, custom) is run and shown apart, ranked nowhere.
METHOD_LICENCES = {"MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC", "Zlib", "CC0-1.0", "Unlicense"}


def open_terms(spdx: str) -> bool:
    """Is every part of an SPDX expression (its parts joined by AND) a licence of LICENCES?"""
    return all(part.strip() in LICENCES for part in spdx.split(" AND "))


def apart_reason(info: dict) -> str | None:
    """Why a method (what its app.json says, run.method_info) is shown apart, ranked nowhere, or None when it is ranked: its code and weights
    (``licence``, the two joined by AND where they differ) under a licence outside METHOD_LICENCES, or weights learnt
    from data (``training_licence``, an SPDX expression, its parts joined by AND) that could not join the official
    board as a dataset (LICENCES)."""
    if not all(part.strip() in METHOD_LICENCES for part in (info.get("licence") or "").split(" AND ")):
        return info.get("licence") or "no licence declared"
    data = info.get("training_licence")
    if data and not open_terms(data):
        return f"trained on {data} data"
    return None


def root() -> Path:
    if "FIDOPT_DATA" not in os.environ:
        raise SystemExit("FIDOPT_DATA is not set: the folder that holds the corpus, one folder per dataset.")
    return Path(os.environ["FIDOPT_DATA"])


def results() -> Path:
    """Where rows are written and read before they are published: results/ beside the code (never committed), unless
    FIDOPT_RESULTS names another folder (tuning writes its rows apart, never among the benchmark's)."""
    return Path(os.environ.get("FIDOPT_RESULTS", REPOSITORY / "results"))


def datasets() -> list[str]:
    return sorted(_index())


def descriptor(dataset: str) -> dict:
    """The dataset's descriptor; one derived from another (``from``) with what it takes from it filled in."""
    info = json.loads((folder(dataset) / "dataset.json").read_text())
    if "from" in info:
        spec, source = info["from"], descriptor(info["from"]["dataset"])
        sides = spec.get("images", [None])  # one case an image, or one a pair
        for key in ("cases", "development"):
            if key in source:
                info.setdefault(key, [f"{pair}/{side}" if side else pair for pair in source[key] for side in sides])
        info.setdefault("spdx", source.get("spdx", "NOASSERTION"))
        if "images" in spec and "labels" not in spec:  # its main labels; a synthesis segments both images itself
            info.setdefault("truth", {}).setdefault("labels", source.get("truth", {}).get("labels", {}))
    if task(info) == "segmentation":  # a structure not produced has no distance: ranked, HD95 would reward leaving it out
        info["unranked"] = sorted({*info.get("unranked", ()), "hd95"})
    return info


def admitted(dataset: str) -> bool:
    """Is the dataset on the official leaderboards? Its licence must admit it: ``spdx`` in its descriptor is an SPDX
    expression, its parts joined by AND when images and annotations differ, and every part must be an admitted licence.
    And the maintainers must have accepted it: a dataset brought to the benchmark carries ``"unofficial": true``
    until then, and is ranked on the research board only."""
    info = descriptor(dataset)
    return not info.get("unofficial") and open_terms(info.get("spdx", "NOASSERTION"))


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
    """Why an array is no label map, or None: a label map holds whole numbers within int32's range."""
    import numpy as np

    if np.issubdtype(values.dtype, np.floating) and not (np.isfinite(values).all() and np.array_equal(values, np.round(values))):
        return "it holds values that are not whole numbers"
    limits = np.iinfo(np.int32)
    if values.size and (values.min() < limits.min or values.max() > limits.max):
        return "it holds values out of int32's range"
    return None


@functools.cache
def tracks() -> dict:
    """The boards. A track is defined in the descriptors of the datasets it ranks, the same in each (``tracks``: its
    name, its ``title``, and ``apart`` why it is shown apart, ``truth``, ``task``, ``note`` when it says them)."""
    found = {}
    for name in datasets():
        for track, spec in descriptor(name).get("tracks", {}).items():
            found.setdefault(track, {**spec, "datasets": []})["datasets"].append(name)
    return found


def shuffled(names, salt: str) -> list[str]:
    """The names in the order of sha256("<salt>:<name>"): a shuffle anyone can redo, whatever the language."""
    return sorted(names, key=lambda name: hashlib.sha256(f"{salt}:{name}".encode()).hexdigest())


def draw(dataset: str, pool: list[str], development: list[str] | None = None) -> list[str]:
    """The dataset's test cases out of the pool (its cases that have a ground truth): the development cases (the
    descriptor's, or these) and the draw's ``held_out`` (cases left out when it was made, such as development cases
    since taken from another split) never enter, and each stratum gives in proportion to its share of what is left
    (largest remainders first)."""
    info = descriptor(dataset)
    spec = info["draw"]
    pool = set(pool) - set(info.get("development", []) if development is None else development) - set(spec.get("held_out", []))
    strata = [pool & set(s) for s in spec["strata"].values()] if "strata" in spec else [pool]
    if set().union(*strata) != pool:
        raise SystemExit(f"{dataset}: the strata do not cover {sorted(pool - set().union(*strata))}")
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
        inside = set().union(*map(set, spec["strata"].values()))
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
    have = list(info.get("development", []) if have is None else have)
    drawn = bool(spec) and bool(set(test) & set(pool))  # the pool the test cases came out of
    split = test_split(dataset, pool) if drawn else pool
    if drawn and draw(dataset, split) != test:
        raise SystemExit(f"{dataset}: this pool does not give the test cases the descriptor holds")
    # the draw's held_out (another dataset's patients, say) never becomes development either
    left = set(pool) - set(test) - set(have) - set(avoid) - set((spec or {}).get("held_out", []))
    strata = [set(s) for s in spec["strata"].values()] if drawn and "strata" in spec else [set(split)]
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
FILES = {"image": "image.nii.gz", "mask": "mask.nii.gz", "labels": "truth/labels.nii.gz", "ignore": "truth/ignore.nii.gz",
         "target": "truth/target.nii.gz"}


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

    def _path(self, relative: str) -> Path:
        """A file of the case: its OME-Zarr store, as the corpus keeps an image, or the NIfTI of a copy not converted."""
        store = self.folder / relative.replace(".nii.gz", ".ome.zarr")
        return store if store.exists() else self.folder / relative

    def _optional(self, relative: str) -> Path | None:
        if not relative:  # a file the case's kind has none of ("target" of a segmentation drawn from pairs)
            return None
        path = self._path(relative)
        return path if path.exists() else None

    @property
    def large(self) -> bool:
        """Images too large for memory, read a level at a time (large.py): the descriptor's ``"large"``."""
        return ((self.folder / "fixed.ome.zarr").exists() and self.dataset in _index()
                and bool(descriptor(self.dataset).get("large")))

    @property
    def fixed(self) -> Path:
        return self._path("fixed.nii.gz")

    @property
    def moving(self) -> Path:
        return self._path("moving.nii.gz")

    @property
    def fixed_mask(self) -> Path | None:
        return self._optional("fixed_mask.nii.gz")

    @property
    def moving_mask(self) -> Path | None:
        return self._optional("moving_mask.nii.gz")

    @property
    def image(self) -> Path:
        """A segmentation case's image."""
        return self._path(self.files["image"])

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
        pair = self._optional("truth/fixed_labels.nii.gz"), self._optional("truth/moving_labels.nii.gz")
        return pair if all(pair) else None

    @property
    def other_labels(self) -> dict[str, tuple[Path, Path]]:
        """The case's other label sets (tumours that change under treatment, a network's organs next to expert
        labels): each scored like the labels, shown on the boards and never ranked."""
        names = sorted({p.name[len("fixed_labels_"):].removesuffix(suffix) for suffix in (".ome.zarr", ".nii.gz")
                        for p in (self.folder / "truth").glob(f"fixed_labels_*{suffix}")})
        pairs = {name: (self._optional(f"truth/fixed_labels_{name}.nii.gz"), self._optional(f"truth/moving_labels_{name}.nii.gz")) for name in names}
        return {name: pair for name, pair in pairs.items() if all(pair)}

    @property
    def landmarks(self) -> tuple[Path, Path] | None:
        pair = self._optional("truth/fixed_landmarks.csv"), self._optional("truth/moving_landmarks.csv")
        return pair if all(pair) else None


def builds(dataset: str, names) -> dict[str, str | None]:
    """What each case was built as: a digest of the checksums the repository records for its pair's files (a derived
    case's pair is in its source dataset), None when none are recorded. A row keeps it (``built``); a row of another
    build is stale: run again, and not ranked."""
    spec = descriptor(dataset).get("from")
    where = folder(spec["dataset"] if spec else dataset)
    sums = [json.loads((where / f).read_text()) for f in ("checksums.json", "checksums_development.json") if (where / f).exists()]
    out = {}
    for name in names:
        pair = name.rsplit("/", 1)[0] if spec and "images" in spec else name
        mine = next((m for s in sums if (m := sorted((k, v) for k, v in s.items() if k.startswith(f"{pair}/")))), None)
        out[name] = hashlib.sha256(json.dumps(mine).encode()).hexdigest()[:16] if mine else None
    return out


def cases(dataset: str, names: list[str] | None = None) -> list[Case]:
    """The dataset's test cases, in the descriptor's order, or the ``names`` asked for."""
    info = descriptor(dataset)
    if "from" not in info:
        return [Case(dataset, name, root() / dataset / name) for name in (info["cases"] if names is None else names)]
    spec, folder = info["from"], root() / info["from"]["dataset"]
    out = []
    for name in (info["cases"] if names is None else names):  # a pair's image of one side, or a pair's source and target
        pair, side = (name.rsplit("/", 1) if "images" in spec else (name, spec["source"]))
        labels = f"_{spec['labels']}" if "labels" in spec else ""  # one of the source's other label sets
        files = {"image": f"{side}.nii.gz", "mask": f"{side}_mask.nii.gz", "labels": f"truth/{side}_labels{labels}.nii.gz",
                 "ignore": f"truth/{side}_ignore.nii.gz", "target": f"{spec['target']}.nii.gz" if "target" in spec else ""}
        out.append(Case(dataset, name, folder / pair, files))
    return out
