"""Multimodal-HC whole-body MR/CT: one folder a subject, from the open release on Hugging Face
(DEPICT-RH/Multimodal-HC, its train split in BIDS NIfTI, not gated, CC BY 4.0), at revision 6b90ade.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The pool is the 60 subjects of train/participants.tsv that MultimodalHC_PETCT_Syn does not hold (its test and
development subjects, read from its descriptor), so that no subject is in both datasets. Sixteen files a subject, and train/participants.tsv once, are downloaded into RAW with huggingface_hub, under the
repository's own names (a file already in RAW is not downloaded again), about 155 MB a subject; no PET file ever is:

    train/<s>/ses-quadra/ct/<s>_ses-quadra_acq-LOWDOSE_ce-none_rec-ac_ct.nii.gz and .json      the CT for attenuation correction
    train/<s>/ses-vida/anat/<s>_ses-vida_task-breathhold_acq-DIXONbodyIN_T1w.nii.gz and .json   the whole-body Dixon in-phase MR
    train/derivatives/totalsegmentator/<s>/ses-quadra/ct/<s>_ses-quadra_acq-LOWDOSE_ce-none_rec-ac_seg-<map>_dseg
    train/derivatives/totalsegmentator/<s>/ses-vida/anat/<s>_ses-vida_task-breathhold_acq-DIXONbodyIN_seg-<map>_dseg
        .nii.gz, .tsv and .json, <map> total and body: the provider's TotalSegmentator maps of each image

The cases are the descriptor's test and development subjects, or the ones named (sub-004). Each is one healthy
volunteer: a PET/CT session on a Siemens Biograph Vision Quadra, then a whole-body MR on a Siemens MAGNETOM Vida in
another room, each image in its own scanner's frame. In each case folder of OUT:

- CT.nii.gz: the CT reconstructed for the attenuation correction, in Hounsfield units as 16-bit integers, cut to the box
  of its body mask and MARGIN voxels around it (the air beside the body and most of the table; the voxels kept and their
  positions untouched). The file stores 16-bit integers under a header scaling set image by image to span its range
  (slope (max - min) / 65535: 0.0568 to 0.0625 on the test and development subjects), so that each value read lies
  within half a step (0.028 to 0.031 HU) of an integer from -1024 to at most 3071: the whole Hounsfield units it was
  made from, which are written back (checked here: every value within 0.05 HU of an integer).
- MR.nii.gz: the Dixon in-phase image, the four breath-hold stations the scanner composed into one volume, copied as
  delivered (16-bit integers, no unit).
- CT_body.nii.gz, MR_body.nii.gz: the provider's TotalSegmentator body (trunk and extremities) of each image, the CT's
  cut like the CT.
- CT_labels.nii.gz, MR_labels.nii.gz: the provider's TotalSegmentator maps (task total on the CT, task total_mr on the
  MR, by their .tsv tables) reduced to the structures both name, in the MR's ids (total_mr's): the CT's lung lobes
  make lung_left and lung_right, its vertebrae_S1 joins its sacrum, as the MR's sacrum holds S1. The MR's vertebrae
  (the vertebral bodies, one label) and intervertebral discs, which the CT's task names otherwise or not at all, and
  the CT's other structures are set to 0, and so is the prostate of the women (participants.tsv, also downloaded),
  where TotalSegmentator finds one in a few, up to 12 mL. The ids kept must be the descriptor's truth.labels (checked
  here).

The pair is not moved here: fidopt build aligns it (dataset.json, "alignment"). No subject is dropped. Needs
SimpleITK, numpy and huggingface_hub.
"""
import json
import shutil
import sys
import urllib.request
from pathlib import Path

import numpy as np
import SimpleITK as sitk

HERE = Path(__file__).resolve().parent
REPOSITORY, REVISION = "DEPICT-RH/Multimodal-HC", "6b90adedb9ed28d766805b4f5553257c0bf58491"
MARGIN = 10
# the CT structures (task total) that make one MR structure (task total_mr); any other MR structure is the CT's of its name
PARTS = {"lung_left": ["lung_upper_lobe_left", "lung_lower_lobe_left"],
         "lung_right": ["lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right"],
         "sacrum": ["sacrum", "vertebrae_S1"],
         "vertebrae": [], "intervertebral_discs": []}  # the MR's vertebral bodies and discs: no CT structure matches, left out


def files(s: str) -> dict[str, str]:
    ct, mr = f"{s}_ses-quadra_acq-LOWDOSE_ce-none_rec-ac", f"{s}_ses-vida_task-breathhold_acq-DIXONbodyIN"
    out = {"ct": f"train/{s}/ses-quadra/ct/{ct}_ct.nii.gz", "ct.json": f"train/{s}/ses-quadra/ct/{ct}_ct.json",
           "mr": f"train/{s}/ses-vida/anat/{mr}_T1w.nii.gz", "mr.json": f"train/{s}/ses-vida/anat/{mr}_T1w.json"}
    for side, folder, stem in (("ct", "ses-quadra/ct", ct), ("mr", "ses-vida/anat", mr)):
        for kind in ("total", "body"):
            for extension in ("nii.gz", "tsv", "json"):
                out[f"{side}_{kind}.{extension}"] = f"train/derivatives/totalsegmentator/{s}/{folder}/{stem}_seg-{kind}_dseg.{extension}"
    return out


def fetch(raw: Path, relative: str) -> Path:
    if not (raw / relative).exists():
        from huggingface_hub import hf_hub_download
        hf_hub_download(REPOSITORY, relative, repo_type="dataset", revision=REVISION, local_dir=raw)
    return raw / relative


def table(path: Path) -> dict[str, int]:
    """A .tsv label table, name to id."""
    rows = [line.split("\t") for line in path.read_text().splitlines()[1:] if line.strip()]
    return {name.strip(): int(index) for index, name in rows}


def renumbered(image: sitk.Image, lookup: np.ndarray) -> sitk.Image:
    out = sitk.GetImageFromArray(lookup[sitk.GetArrayViewFromImage(image)])
    out.CopyInformation(image)
    return out


def prepare(raw: Path, out: Path, names: list[str]) -> None:
    info = json.loads((HERE / "dataset.json").read_text())
    rows = [line.split("\t") for line in fetch(raw, "train/participants.tsv").read_text().splitlines()[1:]]
    women = {row[0] for row in rows if row[1] == "F"}
    for name in names or info["cases"] + info["development"]:
        paths, folder = {k: fetch(raw, v) for k, v in files(name).items()}, out / name
        ct_ids, mr_ids = table(paths["ct_total.tsv"]), table(paths["mr_total.tsv"])
        shared = {n: i for n, i in mr_ids.items() if PARTS.get(n, [n]) and all(p in ct_ids for p in PARTS.get(n, [n]))}
        assert {str(i): n for n, i in shared.items()} == info["truth"]["labels"], name
        ct_lookup, mr_lookup = np.zeros(256, np.uint8), np.zeros(256, np.uint8)
        for n, i in shared.items():
            mr_lookup[i] = i
            ct_lookup[[ct_ids[p] for p in PARTS.get(n, [n])]] = i
        if name in women:  # the "prostate" TotalSegmentator finds in some women is another organ, or nothing
            ct_lookup[ct_ids["prostate"]] = mr_lookup[mr_ids["prostate"]] = 0
        ct = sitk.ReadImage(str(paths["ct"]))
        values = sitk.GetArrayFromImage(ct)
        hu = np.rint(values)
        assert np.abs(values - hu).max() < 0.05 and hu.min() >= -1024 and hu.max() <= 3071, name
        ct16 = sitk.GetImageFromArray(hu.astype(np.int16))
        ct16.CopyInformation(ct)
        body = sitk.ReadImage(str(paths["ct_body.nii.gz"]))
        shape = sitk.LabelShapeStatisticsImageFilter()
        shape.Execute(sitk.Cast(body > 0, sitk.sitkUInt8))
        start, size = np.split(np.array(shape.GetBoundingBox(1)), 2)
        lo, hi = np.maximum(start - MARGIN, 0), np.minimum(start + size + MARGIN, ct.GetSize())
        cut = lambda image: image[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        folder.mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(cut(ct16), str(folder / "CT.nii.gz"), True)
        sitk.WriteImage(cut(body), str(folder / "CT_body.nii.gz"), True)
        sitk.WriteImage(cut(renumbered(sitk.ReadImage(str(paths["ct_total.nii.gz"])), ct_lookup)), str(folder / "CT_labels.nii.gz"), True)
        shutil.copyfile(paths["mr"], folder / "MR.nii.gz")
        shutil.copyfile(paths["mr_body.nii.gz"], folder / "MR_body.nii.gz")
        sitk.WriteImage(renumbered(sitk.ReadImage(str(paths["mr_total.nii.gz"])), mr_lookup), str(folder / "MR_labels.nii.gz"), True)
        print(name, f"CT box {lo.tolist()} to {hi.tolist()} of {list(ct.GetSize())}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--pool":
        url = f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}/train/participants.tsv"
        subjects = {line.split("\t")[0] for line in urllib.request.urlopen(url, timeout=300).read().decode().splitlines()[1:] if line.strip()}
        other = json.loads((HERE.parent / "MultimodalHC_PETCT_Syn" / "dataset.json").read_text())
        for name in sorted(subjects - set(other["cases"] + other["development"])):
            (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
        sys.exit()
    prepare(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:])
