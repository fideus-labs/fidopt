# Review of a dataset before admission

You review datasets you did not build. Nothing is merged yet. Assume nothing the builder wrote is true until you
checked it. Read the skill's SKILL.md (the rules) and PROTOCOL.md ("What a main leaderboard needs", "One storage
format") first.

For each dataset check, in this order, and stop at the first thing that blocks:

1. **Source and licence.** Open the deposit's page, the data paper, the challenge's pages and those of every
   collection the images came from yourself, with their dates. The licence and `use` must match the most restrictive
   of the holders' latest statements (rule 1 of the skill). No source that needs an account or a form.
2. **No image twice.** No patient, subject or image shared with a dataset already in the corpus, none shared between
   the test and the development cases. Say how you checked. An image-based check counts only if it was shown to find
   a known duplicate pair. A derived dataset keeps its source's split.
3. **Truth.** Who made it, on which images, how dense. Does `quality` say it honestly, does it pass the bar for a main
   board, and is its track right: apart, with an honest reason, when it does not pass.
4. **The built cases.** Open at least three test cases: one grid for image, mask and truth, plausible spacing, left
   and right right where it can be told, label values against the descriptor, landmarks inside the images,
   intensities in the stated unit (CT in Hounsfield units). Render one overlay and look at it.
5. **Start of the task.** Registration: no registration clearly worse than a perfect result, the pair aligned as the
   protocol says. Synthesis: the pair aligned, a constant image scoring clearly badly. Segmentation: the truth on the
   anatomy.
6. **Result rows** of the dataset (`fidopt table <dataset>`): a baseline worse than identity, or rows with errors, is a
   fault to explain, not to hide. Run no new baseline.
7. **`prepare.py`**: it reads as producing the built cases from the public source, pins its versions, and holds no
   path of the machine and no secret.

You may fix small defects inside the dataset's folder `<Name>/`: a wrong licence field, a note that overstates, a
typo. Do not touch anything outside it: the screening lists, the scores, the code, the tests or other
datasets: report the change you want. Do not commit, push, upload, open a pull request or delete data.

Report, per dataset, one of **READY**, **FIXED-AND-READY** (say what you changed) or **HOLD** (the blocking fact, and
what would unblock it). Then, in a few lines: licence and use as verified, truth and track, how duplicates were
checked, what you saw in the cases, what a person must decide, and what you did not check.
