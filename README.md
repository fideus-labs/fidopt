<p align="center">
  <img src="docs/logo.svg" width="180" alt="fidopt logo: lungs carried by a breathing deformation, in a graduated dial">
</p>

<h1 align="center">fidopt</h1>

<p align="center">
  <b>A frictionless research exchange for biomedical imaging.</b><br>
  Tune your registration, segmentation or synthesis method, or find the very best analysis method for your datasets.<br>
  Run it yourself, or let your agent query it.<br>
  The boards: <a href="https://fidopt.io">fidopt.io</a> · the documentation: <a href="https://docs.fidopt.io">docs.fidopt.io</a>
</p>

<p align="center">
  <a href="https://github.com/fideus-labs/fidopt/actions/workflows/tests.yml"><img src="https://github.com/fideus-labs/fidopt/actions/workflows/tests.yml/badge.svg" alt="tests"></a>
  <img src="https://img.shields.io/badge/datasets-415-3d6bff" alt="415 datasets">
  <img src="https://img.shields.io/badge/test%20cases-7725-3d6bff" alt="7725 test cases">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-0e1a42" alt="Apache 2.0"></a>
</p>

---

## The problem

To compare a new method with the state of the art, a researcher downloads a dozen datasets, writes the preprocessing,
picks the splits, reimplements the metrics, and runs the baselines, usually with less care than the new method gets.
Every paper does this again, and every paper does it a little differently. The result is well documented: in
registration, baselines are under-reported by several Dice points and conclusions flip with the evaluation set
([Jena et al., NeurIPS 2024](https://arxiv.org/abs/2408.05839)); in segmentation, most claimed improvements over
U-Net vanish once the baseline is configured properly
([Isensee et al., MICCAI 2024](https://arxiv.org/abs/2404.09556)); in synthesis, voxel-wise scores against a
registered reference reward the registration convention, and registration alone produces errors the size of a
winning challenge entry ([Boussot et al., 2026](https://arxiv.org/abs/2609.29387)). Challenges fix this for one task
and one round, on one dataset, then close, and what wins them is tuned to that dataset.

David Donoho calls this in-principle reproducibility: after careful reading, and past the steps a paper leaves out,
someone can eventually get roughly the same result, so results are doubted more often than they are built on
([Donoho, Harvard Data Science Review 2024](https://doi.org/10.1162/99608f92.b91339ef)). He credits the pace of
empirical machine learning to something stronger, frictionless reproducibility: three practices that come together as
open services, each artifact a line of code away. Data is shared. Code is shared, and the whole workflow re-executes.
Challenges fix a task and a metric, with a public leaderboard. Take one away and the effect is blocked: no common data,
no code to build on, or no defined task to improve on. Where a community adopts all three, a frictionless research
exchange forms: people bring code, data and results, take code, data and ideas, and the leaderboard tells everyone what
works. Biomedical imaging has all three practices, but rarely together, and rarely without friction.

This matters more now that experiments are run by agents. When reproducing a result takes no human effort, a script
can do all of it. An agent that develops a method should be able to ask a trusted service how good it is, and iterate,
the way a person submits to a challenge, but in a loop.

## What fidopt does

fidopt is built to be that exchange for biomedical image registration, segmentation and synthesis. It puts the three
practices in one place: a corpus built once, every method's code at a pinned version in an app that re-runs it, and
challenges that do not close, with one scorer and public leaderboards. It takes the whole evaluation off your hands and
keeps it the same for everyone.

- **One corpus, built once.** 415 datasets (144 registration, 211 segmentation, 60 synthesis), 7,725 test cases and 5,324 development cases, with official splits where they exist and a seeded draw
  elsewhere, a checksum for every file, no image in two datasets, and every pair aligned the same way for every
  method. You fetch cases; you do not prepare data.
- **Ground truth made by people.** Every main track is scored on labels or landmarks that experts drew, placed or
  checked. Labels produced by a network, and deformations we made ourselves, are ranked apart and say so.
- **One evaluation.** The same scorer for every method, computing the Learn2Reg metrics like the organisers' code
  (PROTOCOL.md says where it differs) and checked against their zero-displacement submission. You never reimplement a
  metric.
- **Baselines at their best.** Each baseline runs its authors' code at a pinned version, compared line by line with
  its official configuration, and we tell you where a published setting could not be reproduced. Authors are
  invited to check how their method runs.
- **A test apart, an open development set.** Development cases come with their truth, to iterate on as often as you
  like. fidopt does not hand out the test truth: a test line comes from our server, which scores an account's
  submissions on a dataset three times in 30 days at most and logs each one. Most providers publish their truth with their images, so keeping a method
  off the test cases is, as on any public dataset, its authors' part.
- **Every number traceable, everything in the open.** A result records the method version, the corpus checksums,
  the machine and the date; the corpus's recipe, the protocol and the evaluation code are in this repository, and
  every test submission is logged. Anything on a leaderboard can be questioned, and reproduced. What stays on our
  server is whatever would let a method learn a truth rather than the anatomy: how a synthetic deformation is drawn,
  how a synthesis reference was registered.
- **More methods, more datasets.** Since the pipeline is ours, you compare with every baseline on every dataset of
  the corpus in the time it used to take to set up one.
- **Tuning in plain sight.** Defaults compete with defaults; settings chosen for a task are a separate line, shown
  next to the board and never ranked with it. Across 415 datasets, how much a method owes to one dataset shows.
- **Methods you can reuse.** A method on the official board is a KonfAI app, published with its line: see below.

Not all the friction is gone. Each dataset keeps its provider's licence and access terms; the test truth stays hidden,
so that the test remains a test; and the package, the corpus's Hugging Face copy and the app repositories are private
for now, so there is no public way to submit yet. The published boards are at [fidopt.io](https://fidopt.io).

## Three tasks, one set of contracts

| Task | A method receives | It returns | Scored against |
|---|---|---|---|
| Registration | a fixed and a moving image, their modalities, masks | a displacement field | landmarks and labels: TRE, Dice, HD95, folding |
| Segmentation | an image and its modality | a label map | labels drawn by people: Dice, surface distance |
| Synthesis | an image of one modality (MR, CBCT) | the image of another (CT) | the real image: MAE, SSIM, then segmentation and dose computed on the synthetic image |

Segmentation and synthesis reuse the registration machinery: the same descriptors, the same run contract, the same
boards.

## Publish your method, and let people use it

A method that enters the official board comes as a [KonfAI](https://github.com/fideus-labs/KonfAI) app: a
`Prediction.yml`, the weights, an `app.json`. We run it, score it, and, if its licence and its authors allow,
publish it next to its line. From there it runs wherever KonfAI runs, with the same command: the command line,
3D Slicer through SlicerKonfAI, and the browser on WebGPU through KonfAI's Rust engine. The exchange is also the
place where methods are found and used.

## For agents

Everything an agent needs is a command: list the problems (`fidopt datasets --json`), build the development cases,
get scored on them as often as needed (`fidopt run <method> <dataset> --dev`, `fidopt table <dataset> --dev --json`),
submit to the hidden test a limited number of times, read where the method stands next to the baselines; the
`evaluate-method` skill walks that loop. `fidopt table <dataset> --json` gives the board: the published scores, read from the
[results' one copy](https://huggingface.co/datasets/fideus-labs/fidopt-results) at the revision this repository pins,
with the agent's own unpublished runs among them. Without fidopt, its Parquet tables read with pandas or DuckDB.
Skills (`.claude/skills/`, for Claude Code and any agent that reads a `SKILL.md`) follow fidopt's three parts. The
corpus: `add-dataset` adds a dataset, from its licence to its independent review. The methods: `add-method` adds a published method, from its licences and training data to its rows; `wrap-method`
wraps a method of any of the three tasks as an app that meets its contract and checks it; `verify-method` reviews a method
before it joins, its licence, its convention, its pins, its settings against the authors' own. The evaluation:
`score-and-boards` changes a metric, the ranking or the site.

## The corpus

Every dataset is rebuilt from its provider's files and checked file by file (`fidopt verify`). Its test and
development case names are public in the [partition manifest](datasets/partitions.json): leave them out of training,
along with the same subjects' other scans and their copies in other collections. Development cases are for tuning,
test cases for the final evaluation.

A dataset reserves 10% of its independent subjects for testing, at least 10 and at most 30, or keeps its provider's
released test split whole, and as many again for development. Images stay on their native grids: nothing is
resampled. Sources with a single subject are kept as [examples](datasets/examples/README.md), outside the benchmark.

Members of Fideus Labs can download the built corpus from a private
[Hugging Face copy](https://huggingface.co/datasets/fideus-labs/fidopt); everyone else builds it from the original
downloads with `fidopt build`. Each dataset keeps its own licence: the official board ranks the datasets open to
commercial use, the research board every dataset. Tracks outside biomedical imaging (scenes, plants) are kept as
generic 2D registration problems and ranked apart.

| Track | Datasets | Ground truth |
|---|---|---|
| Lung CT, same patient | Lung250M-4B, Learn2Reg LungCT, Lung-DIR-QA, POPI, LUNA25 screening rounds | landmarks |
| Abdomen CT, same patient | Abdominal-DIR-QA, Liver-DIR-QA, HQColon CT colonography supine to prone | landmarks, colon labels |
| Abdomen CT, two patients | AMOS, Learn2Reg AbdomenCTCT, Pancreas-CT, Colorectal-Liver-Metastases | organ labels |
| Abdomen MR, two patients | AMOS MR, TotalSegmentator MRI | organ labels |
| Prostate MR, two patients | PROMISE12, four centres | prostate labels |
| Fluorescence microscopy, between animals | NeuroPAL worm heads | identified neurons |
| Mouse micro-CT, same animal | mice re-positioned between sessions, tumours that grow | organ labels |
| Retina photographs (2D), same eye | FIRE fundus pairs, one pair an eye; COph100 infants' first and last RetCam sessions | landmarks |
| Heart ultrasound (2D), same patient | CAMUS apical views, end diastole to end systole | labels |
| Radiographs (2D), two patients | CSXA lateral cervical spine, Aariz lateral cephalograms | keypoints, landmarks |
| Photographs of scenes (2D), two viewpoints or times | WxBS: day and night, seasons, wide baselines | correspondences placed by hand |
| Plants (2D), same plant over days | MSU-PID Arabidopsis in chlorophyll fluorescence, two days apart | leaf outlines and tips |
| Chest and body CT, two patients | LCTSC, Pediatric-CT-SEG (children), RibSeg (the 24 ribs) | organ and rib labels |
| Head, neck and spine, two patients | PDDCA, VerSe, Spine-generic, inner ear CT, tongue muscles MR, teeth CBCT | labels, landmarks |
| Knee MR, two patients | OAI-ZIB knees, osteoarthritis grades 0 to 4 | bone and cartilage labels |
| Hand MR, two poses, same patient | PIANO right hands | joint landmarks |
| Brain MR, two subjects | Mindboggle-101, AFIDs, Learn2Reg Hippocampus, UltraCortex (9.4 T), M-CRIB neonates | labels, landmarks |
| Brain MR, same patient | BraTS-Reg, Baby Open Brains (infants who grow) | landmarks, labels |
| Heart MR, same patient | STACOM 2011 tagged MR, Sunnybrook, ACDC and York cine MR, pigs at 7 T | landmarks, labels |
| Heart SPECT, two patients | myocardial perfusion scans (PhysioNet) | myocardium masks |
| Heart CT, same animal, months apart | growing pigs, contrast CT at consecutive rounds | heart and left ventricle labels |
| Thorax and abdomen MR, breathing, same patient | children's dynamic MR at end expiration and end inspiration | organ labels |
| Two modalities, same patient | Learn2Reg AbdomenMRCT and ThoraxCBCT, RESECT, BITE, µ-RegPro, Prostate MR–US biopsy, pancreas CT–CBCT, pelvis CT–CBCT, CHAOS MR T1–T2, TopCoW and TopBrain brain MRA–CTA, liver 3D US–CT | labels, landmarks |
| Repeat scans, same patient | RIDER lung CT, QIN prostate MR | labels |
| Tumours under treatment, same patient | autoPET IV whole-body CT follow-up, HNTS-MRG head and neck MR, cervix MR during radiotherapy | lesion centres |
| Learn2Reg validation sets | AbdomenCTCT, AbdomenMRCT, Hippocampus, LungCT, NLST, OASIS, ThoraxCBCT | as released |
| Brain MR, two subjects, ranked apart | LUMIR (Learn2Reg 2024) | labels from a network |
| MR or CBCT to CT, ranked apart | 8 SynthRAD sets | labels from a network |
| Known deformation, ranked apart | Vestibular schwannoma MR, SPIDER spine MR, inner-ear CT to micro-CT, autoPET FDG and PSMA PET to CT | a known warp, exact |
| Same patient, ranked apart | CT colonography prone to supine, UCSD brain metastases, breast MR under chemotherapy, multiple sclerosis brain MR, head and neck CT to CBCT, PSMA PET-CT follow-up | labels from a network, lesions linked by a program |
| Mouse CT to MR, ranked apart | mice scanned by CT and MR in one session | organ labels whose makers are not stated |
| Planar scenes (2D), ranked apart | HPatches viewpoint sequences | homographies the authors estimated |

## The baselines

| Method | Kind | Runs on | Line on the boards (KonfAI app) |
|---|---|---|---|
| [ANTs](https://github.com/ANTsX/ANTs) SyN | classical | CPU | `ants` (`ANTs_SyN`) |
| [NiftyReg](https://github.com/KCL-BMEIS/niftyreg) | classical | CPU | `niftyreg` (`NiftyReg`) |
| [deeds](https://github.com/mattiaspaul/deedsBCV) | classical | CPU | `deeds` (`Deeds`) |
| [greedy](https://github.com/pyushkevich/greedy) | classical, one modality | CPU | `greedy` (`Greedy`) |
| [Demons](https://github.com/InsightSoftwareConsortium/SimpleITK-Notebooks) | classical, one modality | CPU | `demons` (`Demons`) |
| [corrField](https://github.com/multimodallearning/Lung250M-4B) | classical, lungs | GPU | `corrfield` (`CorrField`) |
| [ConvexAdam](https://github.com/multimodallearning/convexAdam) | classical | GPU | `convexadam_mind` (`ConvexAdam_MIND`) |
| [uniGradICON and multiGradICON](https://github.com/uncbiag/uniGradICON) | learned | GPU | `unigradicon`, `multigradicon` (`UniGradICON`, `MultiGradICON`); `*_lungmask` with the lung masks |
| [anatomix](https://github.com/neel-dey/anatomix) + ConvexAdam | learned features | GPU | `anatomix_convexadam` (`Anatomix_ConvexAdam`) |

Each baseline runs as a [KonfAI app](https://huggingface.co/fideus-labs/fidopt-registration): the authors' code at a
pinned version (the network weights checked against their hash), the settings in its `Prediction.yml`, what runs and
how to cite it in its `app.json`. Each app is checked against a private reference that runs the authors' code
untouched at the same pin, outside KonfAI (ConvexAdam's app is itk-impact's C++ port at the authors' settings).

Segmentation baselines are KonfAI apps too, run by `fidopt run konfai_segmentation@<App>`, their labels matched with
each dataset's structures by name. TotalSegmentator runs twice: the authors' package wrapped
([fidopt-segmentation](https://huggingface.co/fideus-labs/fidopt-segmentation)), and its KonfAI port:

| Method | Structures | Modalities | App |
|---|---|---|---|
| [TotalSegmentator](https://github.com/wasserth/TotalSegmentator) 2.18.0 `total`, `total_mr`, the authors' package | 117 of CT, 50 of MR | CT, MR | `TotalSegmentator`, `TotalSegmentator_MR` |
| TotalSegmentator `total`, `total_mr`, its KonfAI port | 117 of CT, 50 of MR | CT, MR | `VBoussot/TotalSegmentator-KonfAI` |
| [MRSegmentator](https://github.com/hhaentze/MRSegmentator) | 40 | MR, CT | `VBoussot/MRSegmentator-KonfAI` |
| IMPACTSeg `body` | 11, tissues and cavities | CT, MR, CBCT | `VBoussot/ImpactSeg` |
| [DentalSegmentator](https://github.com/gaudot/SlicerDentalSegmentator) | jaws, teeth, mandibular canal | CBCT, CT | `VBoussot/DentalSegmentator-KonfAI` |

Synthesis baselines are KonfAI apps as well, run by `fidopt run konfai_synthesis@<App>`:

| Method | From | To | App |
|---|---|---|---|
| TotalSynth `MR` | MR | CT | `VBoussot/ImpactSynth` |
| TotalSynth `CBCT` | CBCT | CT | `VBoussot/ImpactSynth` |

A registration app runs like the IMPACT-Reg presets:
`impact-reg-konfai register ANTs_SyN -f fixed.nii.gz -m moving.nii.gz -o out`, or with konfai-apps alone,
`konfai-apps infer fideus-labs/fidopt-registration:ANTs_SyN -i fixed.nii.gz -i moving.nii.gz -o out`;
`fidopt run ants <dataset>` runs it through the benchmark with the settings of its `method.json`, as the boards'
line `ants`; `fidopt run konfai_app@ANTs_SyN <dataset>` runs the bare app, a line of its own, shown apart: the runner does not
vouch for an app's licence.

## Quick start

```bash
git clone https://github.com/fideus-labs/fidopt && cd fidopt
pixi install                            # the environment pixi.lock holds (https://pixi.sh); then `pixi shell`
export FIDOPT_DATA=/path/to/corpus      # built from the original datasets, see CONTRIBUTING.md
fidopt verify                           # checks the corpus against the repository's checksums

methods/konfai_app/setup.sh             # KonfAI and konfai-apps, which run every app (outside `pixi shell`)
methods/konfai_app/venv/bin/konfai-apps infer fideus-labs/fidopt-registration:ConvexAdam_MIND -i fixed.nii.gz -i moving.nii.gz -o out --gpu 0
fidopt run convexadam_mind L2R_ThoraxCBCT   # the same app on every test pair, scored as the boards' line
fidopt table L2R_ThoraxCBCT             # its leaderboard, your rows among the published ones (HF_TOKEN)
pixi run serve                          # the leaderboards as a website on :8090, its viewer given a Hugging Face token
```

Already have results? `fidopt score my_method L2R_ThoraxCBCT --dev --outputs /path/to/fields` scores them on the
development cases: fields, label maps or synthetic images, one file a case (CONTRIBUTING.md).
The rules behind every number are in [PROTOCOL.md](PROTOCOL.md).

## Get involved

- **Bring your method.** Wrapped as a KonfAI app and checked by one command, it runs on every leaderboard it
  applies to. See [CONTRIBUTING.md](CONTRIBUTING.md).
- **Bring a dataset.** A public dataset with a ground truth people made is welcome, especially for anatomies and
  modalities the corpus lacks.
- **Wrote one of these methods?** Check how we run it in its app's `app.json` and `model.py` on Hugging Face.
  If it differs from how you would run it, tell us: we want every baseline at its best.
- **Spotted a problem?** Open an issue. Every number can be traced back, so every number can be questioned.

## Acknowledgements

This benchmark stands on the work of the teams who released the datasets and the methods it uses, credited in each
`datasets/<name>/dataset.json` and `methods/<name>/method.json`, and on the Learn2Reg organisers' evaluation code. The
logo draws the lungs of a Lung-DIR-QA scan (CC BY 4.0).

## Status and licence

The code is released under the
[Apache 2.0](LICENSE) licence; each dataset keeps its own. fidopt is developed by
[Fideus Labs](https://fideus.io), whose own methods compete under the same rules.
