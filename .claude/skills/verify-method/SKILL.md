---
name: verify-method
description: Verify a method or app before it joins fidopt, for registration, segmentation or synthesis - its licence (ranked, shown apart, or not admitted), its convention or its result on a real case with fidopt check, its pins, and whether its settings are the authors' official configuration. Use when asked to review, verify, audit, onboard or admit a method.
---

# Verify a method before it joins fidopt

A method joins as an app: a folder `methods/<name>/` of the apps repository of its task on Hugging Face whose
`method.json` names it (`"app": "<repository>:<app>"`), or before that an app of the task's repository under
https://huggingface.co/fideus-labs run by its name (`konfai_app@<App>`, `konfai_segmentation@<App>`,
`konfai_synthesis@<App>`). It comes as a pull request on that repository; until it is merged, `FIDOPT_APPS` names a
local folder of apps and `FIDOPT_METHODS` one of methods' folders (the contract of its task in `docs/contract.md`). The
`run.sh` of a method's private folder is its reference adapter, the authors' code untouched that an app is held to; it
is verified the same way. The verdict rests on four checks, in this order; a failed check ends the review
as "not admitted" with the reason.

1. **Licence.** `fidopt check <method>` first prints the declared licence (`method.json` `licence`, or `app.json`
   `license` for an app not declared yet, an SPDX identifier) and whether it is among the open ones: MIT, Apache-2.0,
   BSD-2-Clause, BSD-3-Clause, ISC, Zlib, CC0-1.0, Unlicense. Then read the authors' repository or package, and the
   weights' host, to confirm the declaration is true: the LICENSE file, the package metadata, any patent or
   non-commercial clause. Code and weights under open licences: ranked. Under another licence (non-commercial,
   share-alike, copyleft such as the GPL, custom), or weights trained on data released for non-commercial use:
   admitted, shown apart under that licence and ranked nowhere. No licence, terms that forbid running it here, or a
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
   `model.py` and `requirements.txt`; for a reference adapter, `setup.sh`.
4. **Settings.** Compare what runs (`NOTES.md`, `app.json`, `Prediction.yml`, `run.sh`) with the authors' official
   configuration: their README, their paper, the challenge organisers' call. Defaults compete with defaults: a
   setting chosen for a task must be a declared variant, never the main line. Anything that could not be
   reproduced must be written down where the method is described. An app with a reference adapter must give the
   adapter's result on the same cases (wrap-method, step 8): the numbers reported, within the tool's own spread.
   A port is held to it by `fidopt compare` (konfai-app), at every level it claims: its outputs, streaming, Edge;
   and `fidopt check-app` must say OK: every feature of a KonfAI app runs on a real case.

Write the verdict as: ranked, shown apart (and under which licence) or not admitted; the licence and where it is
confirmed; the check's output lines; the pins; the settings and any departure from the official configuration; the
comparison with the reference adapter; what remains to do. Never admit a method with no licence, terms that forbid
running it here, or a failed convention check, and do not change the admitted licences, the contract or the check
itself: those are the maintainers' decisions.
