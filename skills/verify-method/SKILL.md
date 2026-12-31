---
name: verify-method
description: Verify a method or app before it joins fidopt, for registration, segmentation or synthesis - its license (open, marked, or not admitted), its convention or its result on a real case with fidopt check, its training data against the corpus, its pins, and whether its settings are the authors' official configuration. Use when asked to review, verify, audit, onboard or admit a method.
license: Apache-2.0
---

# Verify a method before it joins fidopt

A method joins as an app, `<repository>:<App>`, brought as a pull request (`docs/add-method.md`: what its `app.json`
says, and where it is proposed); until it is merged, `FIDOPT_APPS` names a local folder of apps. Look for it in `fidopt catalog`
first, by its tool and not by its name: a method that is there already is a preset or a new version of that app. The verdict rests on
five checks, in this order; a failed check ends the review as "not admitted" with the reason.

1. **License.** `fidopt check <method>` prints the declared license (`app.json` `license`, an SPDX
   identifier) and whether it is among the open ones (PROTOCOL.md, section 5). Then read the authors' repository or package, and the
   weights' host, to confirm the declaration is true: the LICENSE file, the package metadata, any patent or
   non-commercial clause. The app's own LICENSE says the same, and code copied from elsewhere keeps its notice. The rule is PROTOCOL.md, section 5. No license, terms that forbid running it here, or a
   declaration the source does not back: not admitted.
2. **Training data.** List what its weights learned from, in the paper and the authors' repository, and what those
   collections are made of (a challenge's images often come from an older deposit). Every dataset of the corpus whose
   test cases may be among them is in `trained_on`; its descriptor's `origin` and notes say where its images come from. A method that cannot tell declares it.
   The same command lists the datasets it will run on, and how many of their structures it writes: a structure under a
   name the corpus does not know is missing from that count. An extra name, two names swapped or one channel forgotten do
   not show there: hold the app's names to the corpus's `structures.json`, look at the labels on a development case, and
   hold `channels` to the images the authors' network reads.
3. **Convention.** The same command then checks a registration's field on a synthetic pair; a segmentation, a
   synthesis, or a network trained on anatomy is checked `--on` a real case of the anatomy it was trained on
   (`docs/add-method.md`, "Check and run"). How each check decides is `docs/contract.md`, a field's PROTOCOL.md, section 2.
   An OK is what a method joins on. After an UNDECIDED, take other cases, three at least: one FAILED stops the method, and one that never
   gets an OK does not join: check 5, the authors' own output, and reading how `model.py` writes its result say why, and replace no OK.
4. **Pins.** The code runs at a pinned version (a commit, a release archive by hash, an exact version of each of the authors' packages in `requirements.txt`, which no command checks),
   weights are checked against their hash, and nothing is fetched from a moving branch. `apps.json` names an app of
   another repository at the commit you read.
   Then read all its code for what a method has no reason to do: files outside its folders, hosts it does not install
   from, credentials, other programs, code decoded or fetched when it runs. A compiled file (`.so`, `.wasm`) comes with its source and what builds it,
   or is said not verified. For a new version, read the
   difference between the two commits. The sandbox limits what an app reaches; it does not say that its result is honest.
5. **Settings.** Compare what runs (`app.json`, `Prediction.yml`, the pull request's description) with the authors' official
   configuration: their README, their paper, the challenge organizers' call. Defaults compete with defaults: a
   setting chosen for a task must be a declared preset, never the main line. The app must give
   the authors' results (PROTOCOL.md, section 4): read the numbers its port reported against the authors' own code
   (`konfai-port` in KonfAI, "Prove it"), at its defaults and at every setting and preset the app offers, and run one
   case again at a setting you move yourself: the authors' code at its pin, installed by you, in an environment of its
   own, and the app, the two held by `konfai-apps compare`. Read both codes yourself, side by side at the pin
   (`konfai-port`, "Every operation"): a step the authors take and the app does not is a finding, even when the results
   agree. And `konfai-apps check` must say OK: every feature of the app runs.
   Only fidopt starts the sandbox: run a stranger's app in it yourself, not with your files and tokens in its reach. `konfai-apps` is a
   module of the apps' Python, which `sandbox` stands for, and what it writes goes in `FIDOPT_WORK`:

   ```bash
   sandbox=$(python -c "from fidopt.run import RUNNER; print(RUNNER / 'sandbox')")
   FIDOPT_WORK=/path/to/out "$sandbox" -m konfai_apps check /path/to/apps/<App>
   ```

Write the verdict (ranked, ranked with its license marked, or not admitted), then what each check found and where it is
confirmed, and what remains to do. Never admit a method with no license, terms that forbid
running it here, or a failed convention check, and do not change the admitted licenses, the contract or the check
itself: those are the maintainers' decisions.
