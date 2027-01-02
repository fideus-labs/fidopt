# Changes

## 0.1.3

**Upgrade: `pip install -U fidopt`, then `fidopt setup`**: it brings the sandbox the methods now run in. An earlier fidopt
still ranks by the former rules: its places may differ from the site's.

**A large image is given at full resolution.** A registration method used to get a reduced copy of it, and now gets the pair as
it is, as on any other dataset. `max_side` is gone from `app.json`.

**A limit of the method is a result.** A case that runs out of GPU memory or of RAM, or is not done in an hour, is published
and shown as failed ([A failed case](protocol.md#a-failed-case)). `fidopt publish` refused its whole line; it still does for
any other failure.

**A pair of volumes runs with KonfAI's registration command**, `konfai-reg` (`impact-reg-konfai` until KonfAI 1.9.3), whole, on
one fixed route ([The command that runs it](protocol.md#the-command-that-runs-it)). `fidopt setup` installs it.

**A structure the image shows and the ground truth leaves out** is no longer a false positive, where the dataset names it
(`truth.not_annotated`).

**A network's organs count in registration**, half the Dice, where a dataset has them beside the labels people made. Only the
organs both images hold whole are kept ([Whole organs](protocol.md#whole-organs)). The same goes for the datasets a network
alone labelled, where that leaves every test case at least five.

**A method is set beside its authors' program** on its page: time and memory on one computer, which `cost` says in `app.json`.
`original` stays in the file and is no longer shown.

**A method runs in a sandbox.** Your files and tokens are out of its reach, and it reaches the hosts it installs from
alone ([Environment](environment.md)). Its downloads go in a cache of its own: a method you already ran is fetched
once more. On macOS and Windows, name the apps' Python with `FIDOPT_APP_PYTHON`.

**A method runs at the commit that was read.** `apps.json` gives each app of another repository its commit, and `fidopt check`
refuses weights in a format that can run code, known by its name (`.pt`, `.pth`, `.pkl`...), in the app and in those it
needs, and an app or a file of another repository (`needs`, `model_files`) named without its commit.

**A file cut short or damaged is refused.** A NIfTI whose end is missing was read with zeros in its place, in a result to
score as in a dataset to build.

**A CT that is not in Hounsfield units** (`truth.dynamic_range`) is given only to a synthesis method whose `datasets` names
the dataset: another's Hounsfield units were scored against it.

**`fidopt run` takes the first GPU of `CUDA_VISIBLE_DEVICES`** when `--gpu` names none, not GPU 0. A line that already runs in
another command waits for it: two of them deleted each other's work.

**`fidopt check` tells one axis from another.** One component negated or two swapped passed for right. A result that does not
settle it is UNDECIDED for a segmentation and a synthesis too, exit 0: another case may, and a method joins on an OK.

**The apps' torch is 2.14.1**, whatever fidopt's own: with a newer one, the apps built on `itk-impact` did not install. An app
no longer goes on alone when its command is killed.

**A case that lacks a file is refused**, not scored without it, and `fidopt get --count` leaves the cases of `train/` to
training.

**`fidopt corrections <address> --accept`** puts a reader's correction in the case as it is built. Building the case again from it
moved its landmarks.

**`fidopt datasets --structure`** finds a structure under each of its names, and in a longer one: `tumor` finds `liver_tumour`.

**A license is said everywhere.** `fidopt table --track`, `fidopt table --dev` and `fidopt catalog` name the restriction of a
method that is not open to every use, as the site does. `datasets`, `catalog` and `table` exit 1 when a repository could
not be read: what they print is then not whole.

**`fidopt check` says where a method will run.** It lists the datasets its `app.json` lets it run on, and for a segmentation
how many of each one's structures it writes.

## 0.1.2

**Upgrade: `pip install -U fidopt`**. Nothing you wrote changes.

**A launcher of the apps' Python.** `FIDOPT_APP_PYTHON` may name one, a sandbox say: the time it takes to start the app
and its own RAM are left out of a run's `seconds`, `load_seconds` and `ram_mb`. What it must do is in
[Environment](environment.md).

**A machine with a screen.** A benchmark run no longer waits for the programs that draw on its GPU, a desktop's or a
browser's; it still waits for those that only compute.

A run without a launcher is measured as in 0.1.1, but one on a GPU may now be timed beside a desktop: keep it idle.

## 0.1.1

**Upgrade: `pip install -U fidopt`**, which brings KonfAI 1.9.2. The corpus changed with this release, and 0.1.0 can no longer read it: its official
boards come out empty, without an error.

One contract now says what every file holds ([What each file says](files.md)), and 0.1.1 reads nothing else: update
the package, then rename what you wrote. `fidopt lint DATASET` names each key of a descriptor to change.

**A dataset's descriptor**

| Before | 0.1.1 |
|---|---|
| `spdx` | `license`, SPDX identifiers joined by `AND` |
| `licence`, `licence_note` | `license_note` |
| `use` | gone: `licenses.json` says what each license leaves |
| `anatomy` as a string | a list |
| `aligned: true` | `alignment: "provider"` |
| `registration: "rigid"` | `rigid: true` |
| a second set of labels beside `truth.labels` | under `truth.other_labels` |
| `access`, `stains` | gone |

`dimension`, `unit` and `credit` are now said by every dataset that is not derived from another, and its `LICENSE.md` is
written from the descriptor (`fidopt lint --fix DATASET`).

**An app.json**

| Before | 0.1.1 |
|---|---|
| `training_licence` | `training_license` |
| `tier: 2` in a preset | `tuned: true` |
| `xr` in `modalities` | `xray` |

`license` is one SPDX expression for the code and the weights, and a method says `dimensions`. `related` is new: the
publications to read beside the one to cite ([Add your method](add-method.md)).

**Where the cases are.** `FIDOPT_DEV` and `FIDOPT_TRAIN` are gone: a dataset's cases are under
`$FIDOPT_DATA/<dataset>/`, in `test/`, `development/` and `train/`, where `fidopt get` builds them.

**Commands.** `fidopt tune` is gone; `fidopt setup` makes the environment the methods run in. The settings `FIDOPT_ANTS`,
`FIDOPT_MEMORY`, `FIDOPT_INSPECT`, `FIDOPT_APPS_DIGEST` and `FIDOPT_APP_RUNNER_ARGS` are no longer read
([Environment](environment.md)).

**From Python.** The modules are in folders: `fidopt.store` is `fidopt.corpus.store`, and `fidopt.fetch`, which a
`prepare.py` imports, `fidopt.corpus.fetch`.

**Scores.** A case KonfAI could not score is a failed row that says why, no longer a row without its measure. A label map
with a negative value is refused: use 0 for the background. `fidopt publish` refuses a line whose cases ran different
versions of the app or of KonfAI: run the method again without `--case`.

**The API.** Its paths say `v2` ([API](api.md)): `license`, `restriction` and `admitted` say what a dataset or a
method allows, `region` is a list.
