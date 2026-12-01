"""Multimodal-HC whole-body NAC PET to CT: one folder a subject, from the open release on Hugging Face
(DEPICT-RH/Multimodal-HC, its train split in BIDS NIfTI, not gated, CC BY 4.0), at revision 6b90ade.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

Five files a subject are downloaded into RAW with huggingface_hub, under the repository's own names (a file already in
RAW is not downloaded again; the dynamic PET, 2.8 GB a subject, never is):

    train/<s>/ses-quadra/pet/<s>_ses-quadra_trc-18FFDG_rec-nacstatOSEM_pet.nii.gz and .json    the NAC static PET
    train/<s>/ses-quadra/ct/<s>_ses-quadra_acq-LOWDOSE_ce-none_rec-ac_ct.nii.gz and .json      the CT for attenuation correction
    train/derivatives/totalsegmentator/<s>/ses-quadra/ct/<s>_ses-quadra_acq-LOWDOSE_ce-none_rec-ac_seg-body_dseg.nii.gz
                                                                                               the provider's body mask on that CT

A case is a subject (sub-006); the pool is the train split's 80 subjects, listed by the Hugging Face API. Each is one
PET/CT session on one Siemens Biograph Vision Quadra: the two images are in the scanner's frame, as both NIfTI headers
place them (the same 531 slices of 2 mm, the same axes, the grids' centres within half a millimetre; checked here). In
each case folder of OUT, all three on the CT's grid cut to the mask's bounding box and 10 voxels around it (the air
above the head and beside the body; the CT's voxels and their positions untouched):

- CT.nii.gz: the CT reconstructed for the attenuation correction, the target, never resampled, its values as
  delivered: Hounsfield units, its 16-bit integers through the header's scaling, which spans each image's range
  (slope 0.0624857 and intercept 1023.53 on most: -1024 to 3071 HU), each value within half the scaling's step of an
  integer; stored as float32, as SimpleITK reads them.
- PET.nii.gz: the non-attenuation-corrected static PET (rec-nacstatOSEM, 50 to 70 minutes after the injection,
  1.65 x 1.65 x 2 mm) brought onto that grid by linear interpolation in the scanner's frame, 0 past its own grid;
  float32, in the scanner's units (PROPCPS, the sidecar's).
- mask.nii.gz: the provider's TotalSegmentator body (trunk and extremities, on this CT) where the PET holds data: where
  the PET's nearest voxel is not 0. That leaves out the body past the PET's circular field of view (an elbow or a
  hand, about 355 mm from its axis), the edges of the face the provider blanked (-1024 in the CT, 0 in the PET; the
  body mask leaves out the rest of it), and the few voxels where a limb lies, in the CT, in air the PET reads as 0.

No subject is dropped. Needs SimpleITK, numpy and huggingface_hub.
"""
import json
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

HERE = Path(__file__).resolve().parent
REPOSITORY, REVISION = "DEPICT-RH/Multimodal-HC", "6b90adedb9ed28d766805b4f5553257c0bf58491"


def files(s: str) -> dict[str, str]:
    pet, ct = (f"train/{s}/ses-quadra/pet/{s}_ses-quadra_trc-18FFDG_rec-nacstatOSEM_pet",
               f"train/{s}/ses-quadra/ct/{s}_ses-quadra_acq-LOWDOSE_ce-none_rec-ac_ct")
    return {"pet": f"{pet}.nii.gz", "pet.json": f"{pet}.json", "ct": f"{ct}.nii.gz", "ct.json": f"{ct}.json",
            "body": f"train/derivatives/totalsegmentator/{s}/ses-quadra/ct/{s}_ses-quadra_acq-LOWDOSE_ce-none_rec-ac_seg-body_dseg.nii.gz"}


def fetch(raw: Path, relative: str) -> Path:
    if not (raw / relative).exists():
        from huggingface_hub import hf_hub_download
        hf_hub_download(REPOSITORY, relative, repo_type="dataset", revision=REVISION, local_dir=raw)
    return raw / relative


def box(mask: sitk.Image, margin: int = 10) -> tuple[list[int], list[int]]:
    """The mask's bounding box and ``margin`` voxels around it, within the grid: first index, end index."""
    shape = sitk.LabelShapeStatisticsImageFilter()
    shape.Execute(mask)
    start, size = np.split(np.array(shape.GetBoundingBox(1)), 2)
    return np.maximum(start - margin, 0).tolist(), np.minimum(start + size + margin, mask.GetSize()).tolist()


def prepare(raw: Path, out: Path, names: list[str]) -> None:
    info = json.loads((HERE / "dataset.json").read_text())
    for name in names or info["cases"] + info["development"]:
        paths, folder = {k: fetch(raw, v) for k, v in files(name).items()}, out / name
        sidecar = json.loads(paths["pet.json"].read_text())
        assert sidecar["AttenuationCorrection"] == "none" and sidecar["Units"] == "PROPCPS", name
        ct, pet = sitk.ReadImage(str(paths["ct"])), sitk.ReadImage(str(paths["pet"]))
        centre = lambda image: np.array(image.TransformContinuousIndexToPhysicalPoint([(n - 1) / 2 for n in image.GetSize()]))
        assert np.allclose(ct.GetDirection(), pet.GetDirection()) and ct.GetSize()[2] == pet.GetSize()[2], name
        assert np.allclose(ct.GetSpacing()[2], pet.GetSpacing()[2]) and np.abs(centre(ct) - centre(pet)).max() < 0.5, name
        held = sitk.Resample(sitk.Cast(pet != 0, sitk.sitkUInt8), ct, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
        mask = sitk.Cast((sitk.ReadImage(str(paths["body"])) > 0) & held, sitk.sitkUInt8)
        lo, hi = box(mask)
        ct, mask = ct[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        folder.mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(ct, str(folder / "CT.nii.gz"), True)
        sitk.WriteImage(sitk.Resample(pet, ct, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32), str(folder / "PET.nii.gz"), True)
        sitk.WriteImage(mask, str(folder / "mask.nii.gz"), True)
        print(name, f"grid {lo} to {hi}, mask {float(sitk.GetArrayViewFromImage(mask).sum()) * np.prod(ct.GetSpacing()) / 1e6:.1f} L", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--pool":
        from huggingface_hub import HfApi
        for item in HfApi().list_repo_tree(REPOSITORY, "train", repo_type="dataset", revision=REVISION):
            if item.path.startswith("train/sub-"):
                (Path(sys.argv[2]) / item.path.split("/")[1]).mkdir(parents=True, exist_ok=True)
        sys.exit()
    prepare(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:])
