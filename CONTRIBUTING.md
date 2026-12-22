# Contributing

fidopt takes four kinds of contribution, each with its own place and its own guide in the
[documentation](https://docs.fidopt.io).

| You bring | It is | Guide |
|---|---|---|
| A method | a pull request on the apps repository of its task on Hugging Face | [Add a method](docs/add-method.md) |
| A dataset | a pull request on the corpus repository of its licence on Hugging Face | [Add a dataset](docs/add-dataset.md) |
| A correction of a reference | a pull request on the corpus, opened from the dataset's page on [fidopt.io](https://fidopt.io) | [Correct a reference](docs/review.md) |
| A change to fidopt's code or documentation | a pull request on this repository | below |

Results are not a contribution: every line of a leaderboard is run by the maintainers, on the same machine. Bring the method.

Spotted a problem? Open an issue: every number can be traced back, so every number can be questioned.

## From a pull request to the leaderboards

Everything is decided on Hugging Face, by who maintains the repository: the site holds no decision of its own.

1. **Brought.** The pull request is open. Nothing runs yet.
2. **Checked.** A maintainer has read what was brought and checked that it runs. A method is somebody else's code:
   it is read before it is run (`konfai-apps check`, `fidopt check METHOD`), and run as every method is, without
   network and without the annotations. A dataset is built (`fidopt build`) with `"unofficial": true` in its
   descriptor: it is on the site, tagged unofficial, and ranked on the research board only.
3. **Accepted.** The pull request is merged. The maintainers run the method on the datasets it applies to, on a
   reference machine, and it is ranked as every other. `"unofficial"` leaves a dataset's descriptor, and it joins the
   official board when its licence admits it.
   A pull request closed unmerged is **rejected**, and says why.

## For the maintainers: answer a pull request

```bash
# what waits, on each repository: fideus-labs/fidopt and fidopt-restrictive (--type dataset), and the three apps repositories
hf discussions list fideus-labs/fidopt --type dataset --kind pull_request
# one folder of a pull request, on this machine
hf download fideus-labs/fidopt --type dataset --revision refs/pr/<n> --include "<Name>/*" --local-dir /path/to/datasets
```

| It brings | Check it with |
|---|---|
| a method | [`verify-method`](skills/verify-method/SKILL.md) |
| a dataset | the [review of a dataset](skills/add-dataset/review.md); `FIDOPT_DATASETS` names the folder it was downloaded to |
| a correction | `fidopt corrections <its address>`, then [Correct a reference](docs/review.md), "accept one" |
| results | nothing: it is closed, and its author is asked for the method |

Small faults are asked for in a comment. Then `hf discussions merge <repository> <n>` or
`hf discussions close <repository> <n> --comment "<why>"`, with `--type dataset` for the corpus (a draft is marked ready on its page first). A dataset is merged
with its `"unofficial": true`; a commit takes it out once the dataset is accepted. When a dataset joins, the methods published before it say in
`trained_on` whether they saw its test cases.

## A change to the code

A change to fidopt's code or documentation is a pull request on this repository. Before the first:

```bash
pixi run test   # the tests
pixi run docs   # the documentation, built as docs.fidopt.io serves it
```
