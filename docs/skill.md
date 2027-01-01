---
name: fidopt
description: Find, compare, run and evaluate methods for biomedical image registration, segmentation and synthesis with fidopt, its public leaderboards, corpus and command line. Use when asked which method suits a CT, MR, CBCT or microscopy problem, how well a published method does on a dataset, for a test set with its ground truth and license, or to benchmark a method of one's own against the published ones.
license: Apache-2.0
---

# fidopt

fidopt ranks methods of biomedical image registration, segmentation and synthesis on the same test cases, with one
scorer. The boards are at https://fidopt.io, the documentation at https://docs.fidopt.io.

## Read the leaderboards

Nothing to install, no key, no account:

```bash
# what the API holds: tasks, leaderboards, datasets, methods
curl https://fidopt.io/api/v2/index.json
# one leaderboard: each method's place and mean rank; the scores are in each dataset's file, /api/v2/datasets/NAME.json
curl https://fidopt.io/api/v2/leaderboards/heart-mr-same.json
```

Prefer the leaderboard whose images look like the user's: same kind of image, same region, same kind of patient. Lines
whose places overlap are not told apart by the test. Give the date and the page's address with a result: the boards change.

## Run a method on the user's images

Each method is a KonfAI app at a fixed version. Its page on https://fidopt.io gives the command that runs it, its
license and its requirements. Two images to register must already overlap roughly. A method can fail without an
error: look at the result over the image.

## Evaluate a method

```bash
# about 15 GB with the methods' environment; without a GPU, less: add
#   --extra-index-url https://download.pytorch.org/whl/cpu
pip install fidopt
export FIDOPT_DATA=/path/to/corpus FIDOPT_WORK=/path/to/scratch
# the datasets of a task, as data
fidopt datasets --task segmentation --json
# a dataset's development cases, with their ground truth
fidopt get <dataset>
# results computed your own way, one <case>.nii.gz a case, scored
fidopt score <name> <dataset> --outputs DIR --dev
# the development board
fidopt table <dataset> --dev --json
```

## Rules

- Choose nothing on the test cases: iterate with `--dev`, and run the test cases once, at the end.
- Each dataset and each method keeps its own license, and some do not allow commercial use: check it before use.
- These methods are research software, not medical devices: never for a patient's care.

## Go further

- Every page of the documentation, in Markdown: https://docs.fidopt.io/llms.txt
- The same pages to search and read over MCP: https://docs.fidopt.io/mcp
- A skill for each kind of work (evaluate, add or wrap a method, add a dataset, correct a reference):
  `npx skills add fideus-labs/fidopt`, described at https://docs.fidopt.io/skills.md
