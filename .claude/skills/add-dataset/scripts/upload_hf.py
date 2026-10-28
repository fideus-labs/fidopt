"""Usage: FIDOPT_DATA=<built corpus> python upload_hf.py <Name> [<Name> ...]

Send the new datasets' test cases to the private copy, one commit a dataset (resumable: a dataset already there is
skipped; a dataset whose licence is not admitted, or derived from another, is never sent; one whose test set weighs more
than LOCAL_GB stays on the reference machine, Valentin's rule of 2026-10-13), then rewrite the card from every
descriptor: the three tasks, the datasets derived from another's pairs listed with their source, and the datasets kept
on the reference machine."""
import json
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi

LOCAL_GB = 20  # Team storage since 2026-10-13: only a test set heavier than this stays on the reference machine
REPO = "fideus-labs/fidopt"
CODE = Path(__file__).resolve().parents[4]  # the repository: .claude/skills/add-dataset/scripts/
DATA = Path(os.environ["FIDOPT_DATA"])  # the built test cases
sys.path.insert(0, str(CODE))
from fidopt import corpus  # noqa: E402  the worktree's own descriptor resolution

api = HfApi()


def weight(name: str) -> float:
    """The built test set's size on disk, in GB."""
    return sum(f.stat().st_size for f in (DATA / name).rglob("*") if f.is_file()) / 1e9


present = {e.path for e in api.list_repo_tree(REPO, repo_type="dataset")}
for name in sys.argv[1:]:
    info = corpus.descriptor(name)
    if name in present:
        print(name, "already there", flush=True)
        continue
    if "from" in info or info.get("use") not in ("open", "non-commercial"):
        print(name, "not sent:", "derived" if "from" in info else f"use {info.get('use')}", flush=True)
        continue
    if "-ND" in info.get("spdx", "").upper():  # no derivatives: the built cases are resampled or merged, so not passed on
        print(name, "not sent: no-derivatives licence", flush=True)
        continue
    if weight(name) > LOCAL_GB:
        print(name, f"kept on the reference machine ({weight(name):.2f} GB)", flush=True)
        continue
    api.upload_folder(repo_id=REPO, repo_type="dataset", folder_path=str(DATA / name), path_in_repo=name,
                      commit_message=f"{name}: {len(info['cases'])} test cases ({info.get('task', 'registration')})")
    print(name, "sent", flush=True)

present = {e.path for e in api.list_repo_tree(REPO, repo_type="dataset")}  # the card counts what is there
rows, count = {"registration": [], "segmentation": [], "synthesis": []}, {"registration": 0, "segmentation": 0, "synthesis": 0}
local = []
for d in sorted(p.parent.name for p in (CODE / "datasets").glob("*/dataset.json")):
    info = corpus.descriptor(d)
    task = info.get("task", "registration")
    source = info["from"]["dataset"] if "from" in info else d
    if source not in present:
        if "from" not in info and info.get("use") in ("open", "non-commercial") and "-ND" not in info.get("spdx", "").upper() and (DATA / d).is_dir():
            local.append(f"| `{d}` | {task} | {info['title']} | {len(info['cases'])} | {weight(d):.1f} GB | {info.get('use')} |")
        continue
    n = len(info["cases"])
    count[task] += n
    where = f"`{d}`" if source == d else f"`{d}` (in `{source}`)"
    rows[task].append(f"| {where} | {info['title']} | {n} | {info.get('licence', 'see the source')} | {info.get('use', 'ask')} | {(info.get('origin') or [''])[0]} |")
head = """---
license: other
pretty_name: fidopt corpus
viewer: false
tags:
- medical-imaging
- image-registration
- image-segmentation
- image-synthesis
- benchmark
---

# fidopt corpus (private)

The test cases of [fidopt](https://github.com/fideus-labs/fidopt) for its three tasks, registration, segmentation and
synthesis, exactly as `fidopt build` writes them, with their ground truth. This copy is private to Fideus Labs so
that the team can run the benchmark without rebuilding the corpus. **Do not share it outside the organisation**: each
dataset keeps its own licence and terms, listed below. The development cases are not here: `fidopt build <name>
--dev` builds them from the original datasets.

## Use

```bash
huggingface-cli download fideus-labs/fidopt --repo-type dataset --local-dir corpus
export FIDOPT_DATA=$PWD/corpus
fidopt verify          # every file against the checksums of the code repository
```

## Layout

```
<dataset>/<case>/
    fixed.ome.zarr, moving.ome.zarr          registration: the pair (CT in Hounsfield units), aligned as the protocol says
    fixed_mask.ome.zarr, moving_mask.ome.zarr when the dataset has them
    image.ome.zarr, mask.ome.zarr            segmentation and synthesis: the image a method receives, its mask
    truth/                                   labels, landmarks (CSV), the synthesis target: read by the scorer only
```

Every image is an OME-Zarr store (NGFF 0.5, Zarr v3, lossless): level 0 is the built image untouched, with a pyramid
below it; direction, origin and spacing are in the store's `konfai` attribute. `fidopt` hands methods NIfTI. The
last revision stored as NIfTI is the tag `nifti-final`.

A dataset derived from another's pairs has no folder of its own: its cases are the images (segmentation) or the
pairs (synthesis) of its source's folder. The test cases of each dataset, their source and their ground truth are
described in `datasets/<dataset>/dataset.json` of the code repository, and the rules in its `PROTOCOL.md`.

"""
unit = {"registration": "pairs", "segmentation": "images", "synthesis": "pairs"}
table = ["## Datasets and their licences\n",
         "`use` says what the licence allows: `open` includes commercial use, `non-commercial` excludes it (these datasets "
         "stay out of any paid service), `ask` means the terms are unclear and the provider must be asked. A dataset named "
         "\"in `<folder>`\" takes its cases from that folder's pairs, nothing copied: the image of a test pair is a test "
         "case in every task.\n"]
for task in ("registration", "segmentation", "synthesis"):
    table += [f"\n### {task.capitalize()}: {len(rows[task])} datasets, {count[task]} test {unit[task]}\n",
              f"| dataset | title | test {unit[task]} | licence | use | source |\n|---|---|---|---|---|---|\n" + "\n".join(rows[task]) + "\n"]
if local:
    table += [f"\n### Built on the reference machine only: {len(local)} datasets\n",
              f"Their test sets weigh more than {LOCAL_GB} GB each, so they are not in this copy. `fidopt build <dataset> "
              "--from <prepared cases>` rebuilds them from the original data with the dataset's `prepare.py`, and "
              "`fidopt verify <dataset>` checks every file against the checksums of the code repository.\n",
              "| dataset | task | title | test cases | test set | use |\n|---|---|---|---|---|---|\n" + "\n".join(local) + "\n"]
api.upload_file(path_or_fileobj=(head + "".join(table)).encode(), path_in_repo="README.md", repo_id=REPO, repo_type="dataset",
                commit_message="Card: " + ", ".join(f"{len(rows[t])} {t} datasets" for t in rows))
print("CARD DONE", {t: (len(rows[t]), count[t]) for t in rows}, flush=True)
