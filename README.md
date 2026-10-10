<p align="center">
  <img src="docs/logo.svg" width="180" alt="ImagingBenchmarks logo: lungs carried by a breathing deformation, in a graduated dial">
</p>

<h1 align="center">ImagingBenchmarks</h1>

<p align="center">
  <b>An open benchmark for medical image registration.</b><br>
  Same pairs, same scorer, and every method run the way its authors run it.
</p>

<p align="center">
  <a href="https://github.com/fideus-labs/ImagingBenchmarks/actions/workflows/tests.yml"><img src="https://github.com/fideus-labs/ImagingBenchmarks/actions/workflows/tests.yml/badge.svg" alt="tests"></a>
  <img src="https://img.shields.io/badge/datasets-59-3d6bff" alt="59 datasets">
  <img src="https://img.shields.io/badge/test%20pairs-654-3d6bff" alt="654 test pairs">
  <img src="https://img.shields.io/badge/methods-11-3d6bff" alt="11 methods">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-0e1a42" alt="Apache 2.0"></a>
</p>

---

## Why

Every registration paper builds its own benchmark: its own datasets, its own splits, its own baselines, often run with
weaker settings than the new method. Results stop being comparable, and the field loses track of what actually works
([Jena et al., NeurIPS 2024](https://arxiv.org/abs/2408.05839)). Challenges such as Learn2Reg help, but each task closes
after one round.

ImagingBenchmarks is a shared benchmark that stays open: anyone can run it, check it and extend it.

## What you can trust

- **The same pairs for everyone.** Official splits where they exist, a seeded draw elsewhere, a checksum for every file.
- **Ground truth made by people.** Every main track is scored on labels or landmarks that experts drew, placed or
  checked. Labels produced by a network are ranked separately.
- **One scorer.** It computes the Learn2Reg metrics exactly like the organisers' code, checked against their own
  submissions.
- **Fair baselines.** Each method runs its authors' code at a pinned version, with its published defaults.
- **Every number traceable.** Each result records the method version, the machine and the date.

## The corpus

| Track | Datasets | Ground truth |
|---|---|---|
| Lung CT, same patient | Lung250M-4B, Learn2Reg LungCT, Lung-DIR-QA, POPI, LUNA25 screening rounds, one pig lung at 13 inflations | landmarks |
| Abdomen CT, same patient | Abdominal-DIR-QA, Liver-DIR-QA | landmarks |
| Abdomen CT, two patients | AMOS, Learn2Reg AbdomenCTCT, Pancreas-CT | organ labels |
| Abdomen MR, two patients | AMOS MR | organ labels |
| Chest and body CT, two patients | LCTSC, Pediatric-CT-SEG (children) | organ labels |
| Head, neck and spine, two patients | PDDCA, VerSe, Spine-generic | labels, landmarks |
| Brain MR, two subjects | Mindboggle-101, AFIDs, Learn2Reg Hippocampus, UltraCortex (9.4 T) | labels, landmarks |
| Brain MR, same patient | BraTS-Reg, Baby Open Brains (infants who grow) | landmarks, labels |
| Heart MR, same patient | STACOM 2011 tagged MR, Sunnybrook and ACDC cine MR | landmarks, labels |
| Two modalities, same patient | Learn2Reg AbdomenMRCT and ThoraxCBCT, RESECT, BITE, µ-RegPro, Prostate MR–US biopsy, pancreas CT–CBCT, pelvis CT–CBCT, CHAOS MR T1–T2 | labels, landmarks |
| Repeat scans, same patient | RIDER lung CT, QIN prostate MR | labels |
| Tumours under treatment, same patient | autoPET IV whole-body CT follow-up, HNTS-MRG head and neck MR | lesion centres |
| Learn2Reg validation sets | AbdomenCTCT, AbdomenMRCT, Hippocampus, LungCT, NLST, OASIS, ThoraxCBCT | as released |
| Brain MR, two subjects, ranked apart | LUMIR (Learn2Reg 2024) | labels from a network |
| MR or CBCT to CT, ranked apart | 8 SynthRAD sets | labels from a network |
| Known deformation, ranked apart | Vestibular schwannoma MR, SPIDER spine MR, inner-ear CT to micro-CT, autoPET FDG and PSMA PET to CT | a known warp, exact |
| Same patient, ranked apart | CT colonography prone to supine, UCSD brain metastases, breast MR under chemotherapy | labels from a network |

The images stay with their providers: `imbench build` assembles the corpus from the original downloads and
`imbench verify` checks every file.

## The methods

| Method | Kind | Runs on | Install and run |
|---|---|---|---|
| [ANTs](https://github.com/ANTsX/ANTs) SyN | classical | CPU | [`methods/ants`](methods/ants) |
| [NiftyReg](https://github.com/KCL-BMEIS/niftyreg) | classical | CPU | [`methods/niftyreg`](methods/niftyreg) |
| [deeds](https://github.com/mattiaspaul/deedsBCV) | classical | CPU | [`methods/deeds`](methods/deeds) |
| [greedy](https://github.com/pyushkevich/greedy) | classical | CPU | [`methods/greedy`](methods/greedy) |
| [Demons](https://github.com/InsightSoftwareConsortium/SimpleITK-Notebooks) | classical, one modality | CPU | [`methods/demons`](methods/demons) |
| [corrField](https://github.com/multimodallearning/Lung250M-4B) | classical, lungs | GPU | [`methods/corrfield`](methods/corrfield) |
| [ConvexAdam](https://github.com/multimodallearning/convexAdam) | classical | GPU | [`methods/convexadam_mind`](methods/convexadam_mind) |
| [uniGradICON and multiGradICON](https://github.com/uncbiag/uniGradICON) | learned | GPU | [`methods/unigradicon`](methods/unigradicon) |
| [SynthMorph](https://github.com/freesurfer/freesurfer/tree/dev/mri_synthmorph) | learned, brain MR | GPU | [`methods/synthmorph`](methods/synthmorph) |
| [anatomix](https://github.com/neel-dey/anatomix) + ConvexAdam | learned features | GPU | [`methods/anatomix_convexadam`](methods/anatomix_convexadam) |

Each folder holds everything for one method: `setup.sh` downloads and installs the authors' code at a pinned version
(with the network weights, checked against their hash), `run.sh` registers one pair, `method.json` gives its source,
version, licence and paper, and `NOTES.md` says exactly what runs and how it compares with the official configuration.

## Get involved

- **Bring your method.** Three files and one command put it on every leaderboard it applies to.
  See [CONTRIBUTING.md](CONTRIBUTING.md).
- **Bring a dataset.** A public dataset with a ground truth people made is welcome, especially for anatomies and
  modalities the corpus lacks.
- **Wrote one of these methods?** Check how we run it in `methods/<name>/`. If it differs from how you would run it,
  tell us: we want every baseline at its best.
- **Spotted a problem?** Open an issue. Every number can be traced back, so every number can be questioned.

## Quick start

```bash
git clone https://github.com/fideus-labs/ImagingBenchmarks && cd ImagingBenchmarks
python3 -m venv .venv && .venv/bin/pip install -e .
export IMBENCH_DATA=/path/to/corpus      # built from the original datasets, see CONTRIBUTING.md
imbench verify                           # checks the corpus against the repository's checksums

methods/convexadam_mind/setup.sh          # installs the authors' code at a pinned commit
imbench run convexadam_mind L2R_OASIS    # registers and scores every test pair
imbench table --track lung-ct            # prints a leaderboard
imbench site site/ --serve 8090          # the leaderboards as a website, with an image viewer
```

Already have displacement fields? `imbench score my_method Lung250M --fields /path/to/fields` scores them directly.
The rules behind every number are in [PROTOCOL.md](PROTOCOL.md).

## Acknowledgements

This benchmark stands on the work of the teams who released the datasets and the methods it uses, credited in each
`datasets/<name>/dataset.json` and `methods/<name>/method.json`, and on the Learn2Reg organisers' evaluation code. The
logo draws the lungs of a Lung-DIR-QA scan (CC BY 4.0).

## Status and licence

Private while it is being built, and the numbers are preliminary. The code is released under the
[Apache 2.0](LICENSE) licence; each dataset keeps its own.
