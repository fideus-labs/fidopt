# Contributing

fidopt takes four kinds of contribution, each with its own place and its own guide in the
[documentation](https://docs.fidopt.io).

| You bring | It is | Guide |
|---|---|---|
| A method | a pull request on the apps repository of its task on Hugging Face | [Add a method](docs/add-method.md) |
| A dataset | a pull request on the corpus repository of its license on Hugging Face | [Add a dataset](docs/add-dataset.md) |
| A correction of a reference | a pull request on the corpus, opened from the dataset's page on [fidopt.io](https://fidopt.io) | [Correct a reference](docs/review.md) |
| A change to fidopt's code or documentation | a pull request on this repository | below |

Results are not a contribution: every line of a leaderboard is run by the maintainers, on a reference machine that its line names. Bring the method.

Spotted a problem? Open an issue: every number can be traced back, so every number can be questioned.

## From a pull request to the leaderboards

Everything is decided on Hugging Face, by who maintains the repository: the site holds no decision of its own.

1. **Brought.** The pull request is open. Nothing runs yet.
2. **Checked.** A maintainer has read what was brought and checked that it runs. A method is somebody else's code:
   it is read before it is run (`konfai-apps check`, `fidopt check METHOD`), and run as every method is, in the
   [apps' sandbox](docs/environment.md#the-apps-sandbox) and without the annotations. A dataset is built (`fidopt build`) with `"unofficial": true` in its
   descriptor: it is on the site, tagged unofficial, and ranked on the research board only.
3. **Accepted.** The pull request is merged. The maintainers run the method on the datasets it applies to, on a
   reference machine, and it is ranked as every other. `"unofficial"` leaves a dataset's descriptor, and it joins the
   official board when its license admits it.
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
| a method | [`verify-method`](https://github.com/fideus-labs/fidopt/blob/main/skills/verify-method/SKILL.md) |
| a dataset | the [review of a dataset](https://github.com/fideus-labs/fidopt/blob/main/skills/add-dataset/review.md); `FIDOPT_DATASETS` names the folder it was downloaded to |
| a correction | `fidopt corrections <its address>`, then [Correct a reference](docs/review.md), "accept one" |
| results | nothing: it is closed, and its author is asked for the method |

Small faults are asked for in a comment. Then `hf discussions merge <repository> <n>` or
`hf discussions close <repository> <n> --comment "<why>"`, with `--type dataset` for the corpus (a draft is marked ready on its page first). A dataset is merged
with its `"unofficial": true`; a commit takes it out once the dataset is accepted. When a dataset joins, the methods published before it say in
`trained_on` whether they saw its test cases.

A merged app is seen by nobody until the tag of its repository moves: `konfai-apps`, fidopt and the site read an apps
repository at the tag of the konfai-apps release they run. Once the merge is what was reviewed:

```bash
pip show konfai-apps                                   # its version: 1.9.2, the tag v1.9.2
hf repos tag delete fideus-labs/fidopt-segmentation v1.9.2 -y
hf repos tag create fideus-labs/fidopt-segmentation v1.9.2 --revision main
HF_HOME=$(mktemp -d) konfai-apps show fideus-labs/fidopt-segmentation:MyMethod   # from an empty cache
```

## A change to the code

A change to fidopt's code or documentation is a pull request on this repository, from a branch of your fork, its commits
[Conventional](https://www.conventionalcommits.org). What two parts rely on (a descriptor's field, a row's key, the layout of
a case) is changed in `docs/` or `PROTOCOL.md` first. Before opening it, with pixi 0.87 or later:

```bash
pixi run test   # the tests; the first run downloads elastix
pixi run docs   # the documentation, built as docs.fidopt.io serves it
```

### With fidfab

[fidfab](https://github.com/fideus-labs/fidfab) turns a goal into a verified and reviewed pull request: its agents work
in a Docker sandbox on your workstation, through [Fabro](https://fabro.sh), on your own subscriptions. This repository
carries it in `fidfab/`, with a sandbox image that has the environment of `pixi.lock` installed.

Once a workstation, set up Fabro and the agents' credentials
([fidfab's setup](https://github.com/fideus-labs/fidfab/blob/main/docs/setup.md)), give Fabro's GitHub App access to this
repository, then build the image and load its environment:

```bash
fidfab/scripts/litellm-proxy.sh init PROJECT_ID   # then put the service-account key where it says
fidfab/scripts/litellm-proxy.sh start
fidfab/scripts/setup.sh
docker/build.sh          # again when pixi.lock or fidfab changes
fabro server restart     # once, when no run is in progress (fabro ps)
```

Then, on the branch to start from:

```bash
fabro run small  --environment fidopt --goal "…"              # implemented at once
fabro run medium --environment fidopt --goal-file task.md     # a plan first, which you approve
fabro run verify --environment fidopt --goal "Verify the current branch"
```

`--environment fidopt` is needed every time: without it Fabro runs in an image of its own, and the first stage fails.
A run has no Hugging Face token, no corpus and none of the methods' environment (`fidopt setup`): it runs the tests and
builds the documentation, it does not score a method. Its commits are not signed: sign them before they reach `main`.

To update fidfab:

```bash
git subtree pull --prefix fidfab https://github.com/fideus-labs/fidfab.git main --squash
.fabro/sync.sh           # writes .fabro/workflows/ again
docker/build.sh
```
