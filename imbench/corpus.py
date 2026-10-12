"""The corpus: one folder per dataset and per case, the same file names everywhere.

    $IMBENCH_DATA/<dataset>/<case>/
        fixed.nii.gz, moving.nii.gz              the pair (CT in Hounsfield units)
        fixed_mask.nii.gz, moving_mask.nii.gz    optional: the masks a method may use, each on its image's grid
        truth/fixed_labels.nii.gz, truth/moving_labels.nii.gz        optional
        truth/fixed_labels_<set>.nii.gz, truth/moving_labels_<set>.nii.gz   optional, shown and never ranked
        truth/fixed_landmarks.csv, truth/moving_landmarks.csv        optional: x,y,z in mm (LPS), one point a row

A large dataset (``"large": true``: whole slides, light-sheet volumes) has the same names with .ome.zarr in place of
.nii.gz for its images, masks and label maps: multiscale OME-Zarr stores, read a level at a time (large.py).

What a method may read sits beside the pair; what it is scored against sits in truth/, which a method is never given.
A 2D dataset (``"dimension": 2`` in its descriptor) has the same files in 2D: images as delivered, a colour or
multiband one a vector a pixel, and landmarks x,y. Its ``"unit"`` names the unit of its spacing and of every distance
measured on it: the unit of the provider's pixel size (µm for a slide, m for a satellite image), or ``"px"`` with a
spacing of 1 when none is given. Everywhere else the unit is the mm.
A dataset is described by datasets/<name>/dataset.json in this repository: its modalities, its cases, where it comes
from. Nothing else about a dataset lives in the code.

Where a dataset has an official split, its test cases are that split. Where it has none, they are drawn: the
descriptor's ``draw`` states the seed, the count and, when the dataset mixes sources, the strata, and its
``development`` cases, public for tuning, never enter the draw.
"""
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]


def root() -> Path:
    if "IMBENCH_DATA" not in os.environ:
        raise SystemExit("IMBENCH_DATA is not set: the folder that holds the corpus, one folder per dataset.")
    return Path(os.environ["IMBENCH_DATA"])


def results() -> Path:
    """Where rows are written and read: the repository's results, unless IMBENCH_RESULTS names another folder (tuning
    writes its rows apart, never among the benchmark's)."""
    return Path(os.environ.get("IMBENCH_RESULTS", REPOSITORY / "results"))


def datasets() -> list[str]:
    return sorted(p.parent.name for p in (REPOSITORY / "datasets").glob("*/dataset.json"))


def descriptor(dataset: str) -> dict:
    return json.loads((REPOSITORY / "datasets" / dataset / "dataset.json").read_text())


def tracks() -> dict:
    return json.loads((REPOSITORY / "datasets" / "tracks.json").read_text())


def shuffled(names, salt: str) -> list[str]:
    """The names in the order of sha256("<salt>:<name>"): a shuffle anyone can redo, whatever the language."""
    return sorted(names, key=lambda name: hashlib.sha256(f"{salt}:{name}".encode()).hexdigest())


def draw(dataset: str, pool: list[str], development: list[str] | None = None) -> list[str]:
    """The dataset's test cases out of the pool (its cases that have a ground truth): the development cases (the
    descriptor's, or these) never enter, and each stratum gives in proportion to its share of what is left (largest
    remainders first)."""
    info = descriptor(dataset)
    spec, pool = info["draw"], set(pool) - set(info.get("development", []) if development is None else development)
    strata = [pool & set(s) for s in spec["strata"].values()] if "strata" in spec else [pool]
    if set().union(*strata) != pool:
        raise SystemExit(f"{dataset}: the strata do not cover {sorted(pool - set().union(*strata))}")
    share = [spec["count"] * len(s) / len(pool) for s in strata]
    take = [int(x) for x in share]
    for i in sorted(range(len(strata)), key=lambda i: take[i] - share[i])[:spec["count"] - sum(take)]:
        take[i] += 1
    return sorted(name for s, k in zip(strata, take) for name in shuffled(s, f"{spec['seed']}:{dataset}")[:k])



def development(dataset: str, pool: list[str], count: int, avoid: list[str] = ()) -> list[str]:
    """The dataset's development cases brought up to ``count`` out of the pool: those it has, then the last cases of
    the seeded order, from the source with the most left, each kept only if the test cases drawn stay the same. The
    cases to ``avoid`` (a test patient's other scans, a test subject in another pair) stay in the pool for the draw
    and never become development. A Learn2Reg task has no draw: its pool is its training set, taken in the same order."""
    info = descriptor(dataset)
    spec, have = info.get("draw"), list(info.get("development", []))
    test = draw(dataset, pool) if spec else sorted(info["cases"])
    if test != sorted(info["cases"]):
        raise SystemExit(f"{dataset}: this pool does not give the test cases the descriptor holds")
    left = set(pool) - set(test) - set(have) - set(avoid)
    groups = [left & set(s) for s in spec["strata"].values()] if spec and "strata" in spec else [left]
    queues = [shuffled(g, f"{spec['seed'] if spec else 2026}:{dataset}")[::-1] for g in groups]
    while len(have) < count:
        for queue in sorted((q for q in queues if q), key=len, reverse=True):
            if not spec or draw(dataset, pool, have + queue[:1]) == test:
                have.append(queue.pop(0))
                break
        else:
            break  # no source can give one more without changing the test cases
    return have

@dataclass(frozen=True)
class Case:
    dataset: str
    name: str
    folder: Path

    def _optional(self, relative: str) -> Path | None:
        path = self.folder / (relative.replace(".nii.gz", ".ome.zarr") if self.large else relative)
        return path if path.exists() else None

    @property
    def large(self) -> bool:
        """Stored as OME-Zarr, images too large for memory (large.py)."""
        return (self.folder / "fixed.ome.zarr").exists()

    @property
    def fixed(self) -> Path:
        return self.folder / ("fixed.ome.zarr" if self.large else "fixed.nii.gz")

    @property
    def moving(self) -> Path:
        return self.folder / ("moving.ome.zarr" if self.large else "moving.nii.gz")

    @property
    def fixed_mask(self) -> Path | None:
        return self._optional("fixed_mask.nii.gz")

    @property
    def moving_mask(self) -> Path | None:
        return self._optional("moving_mask.nii.gz")

    @property
    def labels(self) -> tuple[Path, Path] | None:
        pair = self._optional("truth/fixed_labels.nii.gz"), self._optional("truth/moving_labels.nii.gz")
        return pair if all(pair) else None

    @property
    def other_labels(self) -> dict[str, tuple[Path, Path]]:
        """The case's other label sets (tumours that change under treatment, a network's organs next to expert
        labels): each scored like the labels, shown on the boards and never ranked."""
        suffix = ".ome.zarr" if self.large else ".nii.gz"
        sets = {p.name[len("fixed_labels_"):-len(suffix)]: p for p in sorted((self.folder / "truth").glob(f"fixed_labels_*{suffix}"))}
        return {name: (p, p.with_name(f"moving_labels_{name}{suffix}")) for name, p in sets.items()
                if p.with_name(f"moving_labels_{name}{suffix}").exists()}

    @property
    def landmarks(self) -> tuple[Path, Path] | None:
        pair = self._optional("truth/fixed_landmarks.csv"), self._optional("truth/moving_landmarks.csv")
        return pair if all(pair) else None


def cases(dataset: str, names: list[str] | None = None) -> list[Case]:
    """The dataset's test cases, in the descriptor's order, or the ``names`` asked for."""
    folder = root() / dataset
    return [Case(dataset, name, folder / name) for name in names or descriptor(dataset)["cases"]]
