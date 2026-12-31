# Add a dataset

## TLDR

```bash
cd /path/to/the/dataset
# the Hugging Face CLI, and your account for the pull request
curl -LsSf https://hf.co/cli/install.sh | bash
export PATH="$HOME/.local/bin:$PATH"
hf auth login
# fidopt's skills, for your agent (needs Node.js)
npx skills add -y fideus-labs/fidopt
```

Then start your agent there (Claude Code, Codex) and ask:

```text
Use the add-dataset skill to add the dataset in this folder to
fidopt. It comes from <its page>. Check its license first, and
show me the built cases before you open the pull request.
```

## How a dataset joins

A dataset joins fidopt as one folder: its images, the ground truth its results are checked against, and a file that
describes it. You build the folder on your machine, then send it as a pull request on Hugging Face.

## Can it come in?

| | What is needed |
|---|---|
| **Access** | Anyone may download the images: no account, no form to sign. |
| **License** | It lets others use the images and the annotations: read both. One that forbids commercial use is welcome too, and the dataset is then ranked on [the research board](protocol.md#two-boards) only. |
| **Ground truth** | People made it or checked it. |
| **Privacy** | No patient's name in a file, in a header or on an image: a dataset whose files name patients is refused, whatever its license. |
| **New** | It is not there yet under another name, or in a larger collection. Search [the datasets](https://fidopt.io/#/datasets) and the lists of those already left out, with the reason: `screening*.json` in [the corpus](https://huggingface.co/datasets/fideus-labs/fidopt/tree/main). |

2D images are taken as well as 3D ones.

**Images from your hospital, not published yet?** Publish them first where anyone can download them, under a license you
choose: the descriptor names that page. Settle consent, ethics approval and de-identification with your institution
before that. What you send to fidopt is public as soon as the pull request is open.

## How many cases

Methods are tuned on *development cases* and ranked on *test cases*. fidopt chooses them at random, with a seed that
anyone can use again: this is the *draw*.

| Your dataset | Test cases | Development cases |
|---|---|---|
| comes with a test split and its ground truth | that split, whole | 10 to 30 others |
| 40 patients | 10 | 10 |
| 200 patients | 20 | 18 |
| fewer than 20 patients | 10 | the rest |

The rule is 10% of the patients for the test, then 10% of the others for development, each at least 10 and at most 30
([the split](protocol.md#the-split)). One case a patient, and never the same patient on both sides.

## Install

```bash
# Python 3.11 or later. Without a GPU, add:
#   --extra-index-url https://download.pytorch.org/whl/cpu
pip install fidopt
# where the cases are built, and the folder that holds yours
export FIDOPT_DATA=/path/to/corpus FIDOPT_DATASETS=/path/to/datasets
```

## The steps

### 1. Start from a published dataset

Each one is a folder on Hugging Face. Open the one closest to yours, and copy its `dataset.json` and `prepare.py`:

| Yours is | Look at |
|---|---|
| a 2D segmentation | [NuInsSeg](https://huggingface.co/datasets/fideus-labs/fidopt/tree/main/NuInsSeg) |
| a 3D segmentation | [WAWTACE](https://huggingface.co/datasets/fideus-labs/fidopt/tree/main/WAWTACE) |
| a segmentation on several MR sequences | [BraTS2021](https://huggingface.co/datasets/fideus-labs/fidopt-restrictive/tree/main/BraTS2021) |
| a registration with labels | [AMOS_CTCT](https://huggingface.co/datasets/fideus-labs/fidopt/tree/main/AMOS_CTCT) |
| a registration with landmarks | [LiverDIRQA](https://huggingface.co/datasets/fideus-labs/fidopt-restrictive/tree/main/LiverDIRQA) |
| a 2D registration | [COph100](https://huggingface.co/datasets/fideus-labs/fidopt/tree/main/COph100) |
| a synthesis | [SynthRAD_MRCT_Syn](https://huggingface.co/datasets/fideus-labs/fidopt-restrictive/tree/main/SynthRAD_MRCT_Syn) |
| made from another dataset | [RibSeg_Seg](https://huggingface.co/datasets/fideus-labs/fidopt-restrictive/tree/main/RibSeg_Seg) |

### 2. Describe it

Write `$FIDOPT_DATASETS/<name>/dataset.json`, the *descriptor*. The name is the dataset's own, short, letters and digits
(`BUSBRA`); a dataset made from another adds its task (`AMOS_CTCT_Seg`). A whole one, for a 2D segmentation:

```json
{
  "title": "BUS-BRA, breast ultrasound tumors outlined by hand",
  "description": "A 2D breast ultrasound image of a biopsy-proven tumor, outlined by hand: one image a patient.",
  "task": "segmentation",
  "license": "CC-BY-4.0",
  "anatomy": ["breast"],
  "modalities": ["us"],
  "dimension": 2,
  "unit": "px",
  "origin": ["https://zenodo.org/records/8231412", "https://doi.org/10.1002/mp.16812"],
  "credit": "Gómez-Flores et al., BUS-BRA, Medical Physics 2024",
  "split": "30 test patients drawn with seed 2026 among the 1,064, and 30 development patients.",
  "draw": {"seed": 2026, "count": 30},
  "truth": {
    "labels": {"1": "breast_tumour"},
    "labels_about": "the tumor outlined by hand by a senior ultrasonographer",
    "tolerance_mm": 2,
    "quality": {"labels": "expert"}
  },
  "source": {"layout": {"image": "image.nii.gz", "labels": "labels.nii.gz"}},
  "notes": ["Patients. One image a patient, its first view."],
  "tracks": {"seg-breast-tumour-us-2d": {"title": "Breast tumors on ultrasound, 2D segmentation"}},
  "unofficial": true
}
```

`draw` gives the seed, and how many test cases to choose: `fidopt draw` then writes them into the file. `tracks` names
the leaderboard it joins, with other datasets of the same kind. Each label takes the name the corpus already gives the
structure (`fidopt datasets --structure spleen`): one misspelled is scored against nothing. [Every key](files.md).

### 3. Prepare its files

`$FIDOPT_DATASETS/<name>/prepare.py` turns the provider's files into one folder a case, and changes nothing else.
[Its interface](dataset-folder.md#the-preparepy-interface) is the same for every dataset.

### 4. Draw, build and verify

```bash
cd $FIDOPT_DATASETS
# one empty folder a case, to draw from
python <name>/prepare.py --pool /path/to/pool
# the test cases, then the development cases: both written into the descriptor
fidopt draw <name> --from /path/to/pool
fidopt draw <name> --from /path/to/pool --development 10
# the files of the cases drawn
python <name>/prepare.py /path/to/raw /path/to/cases
# the cases as fidopt stores them, and their checksums
fidopt build <name> --from /path/to/cases --record
fidopt build <name> --from /path/to/cases --dev --record
# every file against its checksum
fidopt verify <name> && fidopt verify --dev <name>
```

To take the development cases from the provider's training split, give its folder: `--from /path/to/training
--development 10`. Read each line of the build that starts with `look:`: it is a doubt only you can settle.

### 5. Look at the cases

Open three test cases at least, and check that:

- the annotations are on the right image, left and right where they should be, the values in the stated unit;
- no patient's name is on an image or in a file;
- no annotation is drawn on the image itself: a case that has one is left out.

From a clone of fidopt, `python skills/add-dataset/scripts/view_case.py <name>` opens a case in 3D Slicer, or
writes its files where there is none. `python skills/add-dataset/scripts/thumbs.py <name>` draws the dataset's picture
for the site, from its first test case: again after a new draw.

Where the provider numbers no patient, look at every case drawn on one sheet, test beside development, for one subject
seen twice: no command finds it.

### 6. Measure the floor

A score means something beside what doing nothing gives:

- a registration or a synthesis: `fidopt run identity <name>`, the images left as they are;
- a segmentation: `fidopt run <method> <name> --dev`, with a published method that writes one of its structures, when
  there is one. It needs `fidopt setup` first.

### 7. Send it

```bash
# its LICENSE.md, written from the descriptor, then what the folder lacks: go on until it says "nothing to fix"
fidopt lint --fix <name>
# the built cases go with it
cp -r $FIDOPT_DATA/<name>/test $FIDOPT_DATA/<name>/development <name>/
# a free Hugging Face account; fideus-labs/fidopt-restrictive for a dataset whose license is not open
hf auth login
hf upload fideus-labs/fidopt <name> <name> --repo-type dataset --create-pr --commit-message "Add <name>" \
  --commit-description "$(cat description.md)"
```

A dataset whose license forbids sharing its cases is sent without them: skip the copy.

The description of the pull request says what the dataset is, who made its ground truth and how, its license, and the
track it joins. The maintainers check it, then accept it: [what happens
next](contributing.md#from-a-pull-request-to-the-leaderboards).

## In detail

(on-hugging-face)=
[A dataset's folder](dataset-folder.md) is the reference: [the descriptor](dataset-folder.md#the-descriptor), [derived
datasets](dataset-folder.md#derived-datasets), [the `prepare.py` interface](dataset-folder.md#the-preparepy-interface),
[draw and build](dataset-folder.md#draw-and-build), [storage](dataset-folder.md#storage) and what is [on Hugging
Face](dataset-folder.md#on-hugging-face). The rules behind it are in [the protocol](protocol.md#1-the-corpus).
