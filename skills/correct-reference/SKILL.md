---
name: correct-reference
description: Propose a correction of a fidopt reference - a segmentation's label map, a registration pair's landmarks or labels, a synthesis's mask or target - as a pull request on the corpus on Hugging Face. Use when a reference (ground truth) of a fidopt case is wrong, when asked to correct, fix or redraw a label, a landmark or a target.
license: Apache-2.0
---

# Propose a correction of a reference

A reference is what a method's result is scored against. A correction of one is a pull request on the corpus on
Hugging Face, opened under your own account; what happens to it is in
[Correct a reference](https://docs.fidopt.io/review).

## 1. Find what is wrong

Read the case with its reference: `fidopt get <dataset>` brings the development cases, `fidopt get <dataset> --test` the
test cases. Name the case, the structure, and what is wrong with it, in one sentence a reader can check on the image.

## 2. Make the corrected file

What each task takes, and how to write the case's files as `.nii.gz`: "What the file must be" and "From Python" of
[Correct a reference](https://docs.fidopt.io/review). The label ids are `fidopt.corpus.descriptor("<dataset>")["truth"]["labels"]`: a
dataset made from another one (`from`) has them in its source's `dataset.json`. Change only what is wrong, then hold a
label map against the one it replaces, which must say no other change than yours:

```python
from fidopt.corrections import against
# "labels" for a segmentation; "fixed_labels" or "moving_labels" for a registration
print("\n".join(against("corrected.nii.gz", "<dataset>", "<case>", "labels")))
```

## 3. Open the pull request

One commit, as a pull request, never on `main`, that adds `corrections/<dataset>/<case>/<id>/`: the case's name with
`/` written `__`, the id the UTC time `YYYYMMDDHHMMSS` and your Hugging Face name. `what` is a name of the page's table;
landmarks go as their two files.

```python
import json, time
from huggingface_hub import CommitOperationAdd, HfApi
from fidopt.corpus import corpus_of, descriptor

api = HfApi()  # HF_TOKEN: your account
by = api.whoami()["name"]
dataset, case, what, files = "<dataset>", "<case>", "labels", ["corrected.nii.gz"]
corpus = corpus_of(descriptor(dataset)["use"])  # the corpus repository of the dataset's licence
folder = f"corrections/{dataset}/{case.replace('/', '__')}/{time.strftime('%Y%m%d%H%M%S', time.gmtime())}-{by}"
said = {"dataset": dataset, "case": case, "what": what,
        "note": "<what is wrong, and what the file changes>", "by": by, "files": files}
api.create_commit(corpus, repo_type="dataset", create_pr=True,
                  commit_message=f"Correct the reference of {dataset}, case {case}",
                  operations=[CommitOperationAdd(f"{folder}/correction.json", (json.dumps(said, indent=1) + "\n").encode()),
                              *(CommitOperationAdd(f"{folder}/{file}", file) for file in files)])
```

