---
name: verify-method
description: Verify a method or app before it joins fidopt, for registration, segmentation or synthesis - its licence (open, marked, or not admitted), its convention or its result on a real case with fidopt check, its pins, and whether its settings are the authors' official configuration. Use when asked to review, verify, audit, onboard or admit a method.
license: Apache-2.0
---

# Verify a method before it joins fidopt

A method joins as an app: a folder `<App>/` of the apps repository of its task on Hugging Face
(https://huggingface.co/fideus-labs), or of a repository that one's `apps.json` names, whose `app.json` says what the
benchmark must know of it (`docs/add-method.md`); it is named as `konfai-apps` names it, `<repository>:<App>`. It comes as a pull request on that
repository; until it is merged, `FIDOPT_APPS` names a local folder of apps (the contract of its task in
`docs/contract.md`). The verdict rests on four checks, in this order; a failed check ends the review
as "not admitted" with the reason.

1. **Licence.** `fidopt check <method>` first prints the declared licence (`app.json` `license`, an SPDX
   identifier) and whether it is among the open ones, the licences `admitted_licences` lists in `methods/screening.json` of the apps repository of its
   task. Then read the authors' repository or package, and the
   weights' host, to confirm the declaration is true: the LICENSE file, the package metadata, any patent or
   non-commercial clause. Code and weights under open licences: ranked. Under another licence (non-commercial,
   share-alike, copyleft such as the GPL, custom), or weights trained on data released for non-commercial use:
   admitted and ranked, that licence marked beside its results. No licence, terms that forbid running it here, or a
   declaration the source does not back: not admitted.
2. **Convention.** The same command then registers a synthetic pair shifted by a known amount and reads the
   field under every wrong convention (sign, component order, RAS axes, direction, spacing): the field as written
   must find the shift and every wrong reading must miss it. The output ends with `OK` or `FAILED`. A network
   trained on anatomy may fail on a synthetic volume: run `fidopt check <method> --on <dataset> <case>` on a case
   of the anatomy it was trained on; the field as written must score best and beat the zero field. A segmentation
   or a synthesis method has no synthetic pair: `--on` a real case is its check, structure by structure (it must
   produce some and beat the empty map on them), or against a constant image.
3. **Pins.** The code runs at a pinned version (a commit, a release archive by hash, an exact package version),
   weights are checked against their hash, and nothing is fetched from a moving branch. For an app, read
   `model.py` and `requirements.txt`.
4. **Settings.** Compare what runs (`app.json`, `Prediction.yml`, the pull request's description) with the authors' official
   configuration: their README, their paper, the challenge organisers' call. Defaults compete with defaults: a
   setting chosen for a task must be a declared preset, never the main line. The app must give
   the results of the authors' own code on the same cases, within that code's run-to-run spread: read the numbers its
   port reported (`konfai-port` in KonfAI, "Prove it") and run one case again, held by `konfai-apps compare`. And `konfai-apps check` must say OK: every feature of the app runs.

Write the verdict as: ranked, ranked with its licence marked (which one) or not admitted; the licence and where it is
confirmed; the check's output lines; the pins; the settings and any departure from the official configuration; the
comparison with the authors' own results; what remains to do. Never admit a method with no licence, terms that forbid
running it here, or a failed convention check, and do not change the admitted licences, the contract or the check
itself: those are the maintainers' decisions.
