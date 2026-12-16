---
name: correct-reference
description: Propose a correction of a fidopt reference - a segmentation's label map, a registration pair's landmarks or labels, a synthesis's mask or target - as a pull request on the corpus on Hugging Face. Use when a reference (ground truth) of a fidopt case is wrong, when asked to correct, fix or redraw a label, a landmark or a target, or to answer a remark of KonfAI Scout about a reference.
---

# Propose a correction of a reference

A reference is what a method's result is scored against. A correction of one is a pull request on the corpus
repository of the dataset's licence on Hugging Face, `fideus-labs/fidopt` or, for a dataset under non-commercial
terms (`"use": "non-commercial"` in its descriptor), `fideus-labs/fidopt-restrictive`, opened under your own account: it never changes the reference by
itself. A maintainer reads it, and accepting it is a new version of the dataset's truth, every row scored again
against it ([Review results and references](../../../docs/review.md)).

## 1. Find what is wrong

Read the case with its reference: `fidopt get <dataset>` builds the development cases with their truth; a test case's
files are in the dataset's `test/` folder of the corpus. Name the case, the structure, and what is wrong with it, in
one sentence a reader can check on the image. A remark of KonfAI Scout on the dataset's page may already point at it.

## 2. Make the corrected file

What can be sent depends on the task:

| Task | The corrected file |
|---|---|
| segmentation | `labels`: the label map, on the image's grid, in the dataset's label ids (`truth.labels` of its descriptor), `.nii.gz` or a zipped Zarr store |
| registration | `landmarks`: one row a point, x,y,z in millimetres for a 3D dataset, x,y in the dataset's unit for a 2D one, the fixed and the moving image's files zipped together; or `labels`: the label map of the fixed or the moving image, on that image's grid |
| synthesis | `mask`: where the target must not be scored (the body changed between the two acquisitions, or the target is off the source); or `target`: the target registered again to the source, on the source's grid |

Change only what is wrong: every other voxel or point stays as it is. Make it in any tool (3D Slicer, ITK-SNAP, code);
a person can instead retouch a segmentation on the site's workbench, which opens the pull request itself.

## 3. Open the pull request

One commit, as a pull request, never on `main`, that adds `corrections/<dataset>/<case>/<id>/`: the case's name with
`/` written `__`, the id the UTC time `YYYYMMDDHHMMSS` and your Hugging Face name.

```python
import json, time
from huggingface_hub import CommitOperationAdd, HfApi
from fidopt.corpus import CORPORA, descriptor

api = HfApi()  # HF_TOKEN: your account
by = api.whoami()["name"]
dataset, case, what, file = "<dataset>", "<case>", "labels", "corrected.nii.gz"
corpus = CORPORA[descriptor(dataset).get("use", "open")]  # the corpus repository of the dataset's licence
folder = f"corrections/{dataset}/{case.replace('/', '__')}/{time.strftime('%Y%m%d%H%M%S', time.gmtime())}-{by}"
said = {"dataset": dataset, "case": case, "structure": None, "kind": "file", "what": what,
        "note": "<what is wrong, and what the file changes>", "by": by, "files": [file]}
api.create_commit(corpus, repo_type="dataset", create_pr=True,
                  commit_message=f"Correct the reference of {dataset}, case {case}",
                  operations=[CommitOperationAdd(f"{folder}/correction.json", (json.dumps(said, indent=1) + "\n").encode()),
                              CommitOperationAdd(f"{folder}/{file}", file)])
```

`structure` names the structure corrected (a name of `fidopt/structures.json`), `null` for several. The dataset's page
and the case's list the pull request from then on: open, accepted (merged) or not accepted (closed, with why).

## What a maintainer does with it

`fidopt corrections` lists the open ones; a maintainer reads the file as data and checks it against the case and its
reference. Accepted, it is merged and versioned (`fidopt truth <dataset> --what "..." --correction <url>`), and the
leaderboard moves to the new version once the rows are scored against it.
