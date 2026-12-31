"""Rewrite the card of each corpus repository (corpus.CORPORA: one a license) from the descriptors and what it holds:
python skills/add-dataset/scripts/hf_card.py. It commits to their main branch, for a maintainer to run after a dataset is
merged: it reads the corpus as merged (never FIDOPT_DATASETS), and writes its partition manifest (partitions.json, which
also says what each dataset weighs) in the same commit.
"""

import argparse
import json
import os

from huggingface_hub import CommitOperationAdd, HfApi
from huggingface_hub.hf_api import RepoFolder
from huggingface_hub.utils import EntryNotFoundError, build_hf_headers, http_backoff

from fidopt import corpus

UNIT = {"registration": "pairs", "segmentation": "images", "synthesis": "pairs"}
HEAD = """---
license: other
pretty_name: fidopt corpus
viewer: false
task_categories:
- image-to-image
- image-segmentation
tags:
- medical-imaging
- image-registration
- image-segmentation
- image-synthesis
- benchmark
- medical
---

# fidopt corpus

Paper: [FidOpt: A frictionless research exchange for biomedical imaging](https://huggingface.co/papers/2612.48856) | Code: [github.com/fideus-labs/fidopt](https://github.com/fideus-labs/fidopt)

The test and development cases of [fidopt](https://fidopt.io), for registration, segmentation and
synthesis, exactly as `fidopt build` writes them, with their ground truth, so that the benchmark runs without
rebuilding the corpus. Its [documentation](https://docs.fidopt.io) says how to run, score and add a method. Each dataset keeps its own license, listed below and in its folder's LICENSE.md.

To be evaluated on this benchmark, a method leaves its test and development cases out of training, and the same
patients from another collection: a condition of the benchmark, not of any license. The case names of every split are
public in the partition manifest, partitions.json.

## Use

```bash
pip install fidopt
export FIDOPT_DATA=$PWD/corpus           # laid out as this repository: <dataset>/test, <dataset>/development
fidopt get {dataset} --test && fidopt verify {dataset}  # the test cases, against their checksums
fidopt get {dataset} && fidopt verify --dev {dataset}   # the development cases
```

## Layout

```
<dataset>/test/<case>/ and <dataset>/development/<case>/
    fixed.ome.zarr, moving.ome.zarr           registration: the pair on its native grids, the start in the moving header
    fixed_mask.ome.zarr, moving_mask.ome.zarr when the dataset has them
    image.ome.zarr, mask.ome.zarr             segmentation and synthesis: the image a method receives, its mask
    truth/                                    labels, landmarks (CSV), the synthesis target: read by the scorer only
```

Every image is an OME-Zarr store (NGFF 0.6, Zarr v3, lossless): level 0 is the image as built, with a pyramid below
it. Its direction, origin and spacing are the store's transformation to the world. CT is in Hounsfield units. `fidopt` hands apps the stores as they are.

A derived dataset (`in <source>` below) has no images of its own: its descriptor's `from` names its source's cases. A dataset whose terms forbid derivatives or redistribution, or ask each user to
register (`ask`), holds its descriptor, license, `prepare.py` and checksums alone: each user builds its cases. Test sets
over 20 GB stay on the reference machine. Each dataset is described by `<dataset>/dataset.json` beside its cases: its license
(`license`, the most restrictive of its holders' latest statements), where it comes from, its cases and
its truth. Open data and the rest never share a repository: `fideus-labs/fidopt` holds the datasets whose license leaves any
use, `fideus-labs/fidopt-restrictive` the others.

## Datasets

`use`: `open` allows any use, commercial included, `restricted` what the license allows, `ask` means the cases are not
redistributed (built by each user). `here`: whether the test and development cases are in this copy.
"""


def held(api: HfApi, repo: str, folder: str) -> int | None:
    """How many cases a split folder of the copy holds; None when absent."""
    try:
        entries = list(api.list_repo_tree(repo, repo_type="dataset", path_in_repo=folder))
    except EntryNotFoundError:  # any other error stops the card: it would say "no" of a folder that is there
        return None
    return sum(isinstance(e, RepoFolder) for e in entries) or None


def size(api: HfApi, repo: str, name: str) -> int:
    """The bytes the dataset's folder takes in the repository."""
    answer = http_backoff("GET", f"{api.endpoint}/api/datasets/{repo}/treesize/main/{name}", headers=build_hf_headers())
    answer.raise_for_status()
    return answer.json()["size"]


def manifest(names: list[str]) -> dict:
    """partitions.json: the public test and development case lists of the datasets named, resolved through the corpus's
    descriptors so that a derived dataset takes its source's partition."""
    datasets = {}
    for name in names:
        info = corpus.descriptor(name)
        test, development = sorted(info["cases"]), sorted(info.get("development", []))
        if len(test) != len(set(test)) or len(development) != len(set(development)) or set(test) & set(development):
            raise ValueError(f"{name}: duplicate cases or overlapping test/development partitions")
        datasets[name] = {"task": corpus.task(info), "origin": info.get("origin", []), "test": test,
                          "development": development}
        if "from" in info:
            datasets[name]["from"] = info["from"]
    return {
        "format_version": 1,
        "training_exclusion": "For evaluation on this benchmark, exclude test and development cases from training, including the same patients, their other examinations, and copies in other collections or tasks.",
        "identifier_scope": "Benchmark case names, resolved from dataset descriptors. These lists are not a complete mapping to original patient IDs; consult each source and prepare.py before excluding subjects from another collection.",
        "versioning": "Use this manifest from the same revision of this repository as the descriptors and checksums.",
        "datasets": datasets,
    }


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    os.environ.pop("FIDOPT_DATASETS", None)
    tracks = corpus.tracks()
    if corpus.UNREAD:  # its card would say it holds nothing
        raise SystemExit(f"{', '.join(sorted(corpus.UNREAD))} could not be read: no card written")
    for repo in corpus.CORPORA.values():
        card(repo, sorted({n for t in tracks.values() for n in t["datasets"] if corpus.corpus_of(corpus.descriptor(n)["license"]) == repo}))


def card(repo: str, names: list[str]) -> None:
    api = HfApi()
    present = {e.path for e in api.list_repo_tree(repo, repo_type="dataset") if isinstance(e, RepoFolder)}
    rows = {t: [] for t in UNIT}
    total = {t: [0, 0] for t in UNIT}
    partitions = manifest(names)
    for name in names:
        info = corpus.descriptor(name)
        task = corpus.task(info)
        test, dev = len(info["cases"]), len(info.get("development", []))
        total[task][0] += test
        total[task][1] += dev
        source = info["from"]["dataset"] if "from" in info else name  # whose cases fidopt get downloads
        got = [held(api, repo, f"{source}/{split}") for split in ("test", "development")] if source in present else []
        if any(got):
            partitions["datasets"][name]["bytes"] = size(api, repo, source)
        if "from" in info:
            here = f"in `{info['from']['dataset']}`"
        elif name not in present:
            here = "reference machine"
        else:
            here = " / ".join("–" if n == 0 else "yes" if g == n else "no" if g is None else f"{g} of {n}"
                              for g, n in zip(got, (test, dev)))
        rows[task].append(f"| `{name}` | {info['title']} | {test} | {dev} | {here} | {corpus.license_name(info['license'])} | {corpus.use(info['license'])} |")
    body = []
    for task, unit in UNIT.items():
        body += [f"\n### {task.capitalize()}: {len(rows[task])} datasets, {total[task][0]} test and {total[task][1]} "
                 f"development {unit}\n\n| dataset | title | test | development | here | license | use |\n"
                 "|---|---|---|---|---|---|---|\n" + "\n".join(rows[task]) + "\n"]
    head = HEAD.replace("{dataset}", next((n for n in names if n in present), "<dataset>"))  # its example: a dataset it holds
    api.create_commit(repo, repo_type="dataset", commit_message="Card: " + ", ".join(f"{len(rows[t])} {t}" for t in UNIT),
                      operations=[CommitOperationAdd("README.md", (head + "".join(body)).encode()),
                                  CommitOperationAdd("partitions.json", (json.dumps(partitions, indent=1, ensure_ascii=False) + "\n").encode())])
    print(repo, {t: (len(rows[t]), *total[t]) for t in UNIT})


if __name__ == "__main__":
    main()
