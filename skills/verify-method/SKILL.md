---
name: verify-method
description: Verify a method or app before it joins fidopt, for registration, segmentation or synthesis - its license (open, marked, or not admitted), its convention or its result on a real case with fidopt check, its training data against the corpus, its pins, and whether its settings are the authors' official configuration. Use when asked to review, verify, audit, onboard or admit a method.
license: Apache-2.0
---

# Verify a method before it joins fidopt

A method joins as an app, `<repository>:<App>`, brought as a pull request (`docs/add-method.md`: what its `app.json`
says, and where it is proposed); until it is merged, `FIDOPT_APPS` names a local folder of apps. The verdict rests on
five checks, in this order; a failed check ends the review as "not admitted" with the reason.

1. **License.** `fidopt check <method>` first prints the declared license (`app.json` `license`, an SPDX
   identifier) and whether it is among the open ones, the licenses `admitted_licences` lists in `methods/screening.json` of the apps repository of its
   task. Then read the authors' repository or package, and the
   weights' host, to confirm the declaration is true: the LICENSE file, the package metadata, any patent or
   non-commercial clause. The rule is PROTOCOL.md, section 5. No license, terms that forbid running it here, or a
   declaration the source does not back: not admitted.
2. **Training data.** List what its weights learned from, in the paper and the authors' repository, and what those
   collections are made of (a challenge's images often come from an older deposit). Every dataset of the corpus whose
   test cases may be among them is in `trained_on`; its descriptor's `origin` and notes say where its images come from. A method that cannot tell declares it.
3. **Convention.** The same command then checks a registration's field on a synthetic pair; a segmentation, a
   synthesis, or a network trained on anatomy is checked `--on` a real case of the anatomy it was trained on
   (`docs/add-method.md`, "Check and run"). Only `OK` passes; how each check decides is `docs/contract.md`.
4. **Pins.** The code runs at a pinned version (a commit, a release archive by hash, an exact package version),
   weights are checked against their hash, and nothing is fetched from a moving branch. For an app, read
   `model.py` and `requirements.txt`.
5. **Settings.** Compare what runs (`app.json`, `Prediction.yml`, the pull request's description) with the authors' official
   configuration: their README, their paper, the challenge organizers' call. Defaults compete with defaults: a
   setting chosen for a task must be a declared preset, never the main line. The app must give
   the authors' results (PROTOCOL.md, section 4): read the numbers its port reported against the authors' own code
   (`konfai-port` in KonfAI, "Prove it") and run one case again, held by `konfai-apps compare`. And `konfai-apps check` must say OK: every feature of the app runs.

Write the verdict as: ranked, ranked with its license marked (which one) or not admitted; the license and where it is
confirmed; the training data and `trained_on`; the check's output lines; the pins; the settings and any departure from the official configuration; the
comparison with the authors' own results; what remains to do. Never admit a method with no license, terms that forbid
running it here, or a failed convention check, and do not change the admitted licenses, the contract or the check
itself: those are the maintainers' decisions.
