"""Multimodal-HC, Dixon in-phase MR to low-dose CT: one folder a subject, the MR registered onto the CT by the corpus,
from the open release on Hugging Face (DEPICT-RH/Multimodal-HC, its train split in BIDS NIfTI, not gated, CC BY 4.0),
at revision 6b90ade.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

Three files a subject are downloaded into RAW with huggingface_hub, under the repository's own names (a file already
in RAW is not downloaded again), about 90 MB a subject:

    train/<s>/ses-quadra/ct/<s>_ses-quadra_acq-LOWDOSE_ce-none_rec-ac_ct.nii.gz                the CT for attenuation correction
    train/<s>/ses-vida/anat/<s>_ses-vida_task-breathhold_acq-DIXONbodyIN_T1w.nii.gz            the whole-body Dixon in-phase MR
    train/derivatives/totalsegmentator/<s>/ses-quadra/ct/<s>_ses-quadra_acq-LOWDOSE_ce-none_rec-ac_seg-body_dseg.nii.gz
                                                            the provider's TotalSegmentator body (trunk and extremities) of the CT

A case is a subject (sub-014); the pool is the 20 subjects with a transform in transforms/, the descriptor's test and
development subjects: the release's other subjects have no registration made by the corpus. Each transform was made once
by the corpus, the CT fixed and the MR moving, and is applied here, never computed again: transforms/<case>.npz holds
the box of the CT's grid the registration covered (index and size, in voxels) and the transform from a CT point x
(LPS, mm) to its MR point, translation(affine(field(x))):

- translation: the start, a shift (mm);
- affine: the affine part of the registration's field (9 values then a translation, mm);
- field: the rest of it, x + u(x), u as 16-bit integers in tenths of a mm, sampled every 4 mm (field_origin,
  field_spacing, field_direction), read linearly; stored as its differences along its three axes, which three
  cumulative sums give back exactly.

Each case folder gets:

- CT.nii.gz, the target: the CT cut to the box, its voxels untouched, as the whole Hounsfield units the header's
  scaling was made from (16-bit integers; checked here: every value within 0.05 HU of an integer);
- MR.nii.gz, the image: the Dixon in-phase MR resampled onto that box through the transform, linearly, float32, 0 past
  its grid;
- mask.nii.gz: the provider's TotalSegmentator body of the CT (the table left out) without the arms, where the
  transform lands inside the MR's grid. The arms leave the CT's or the MR's field of view and lie otherwise on the two
  tables: they are taken out as in the MR/CT pairs of TotalSynth's paper (arms() below).

Needs SimpleITK, numpy, scipy and huggingface_hub.
"""
import json
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy import ndimage as nd

HERE = Path(__file__).resolve().parent
REPOSITORY, REVISION = "DEPICT-RH/Multimodal-HC", "6b90adedb9ed28d766805b4f5553257c0bf58491"


def files(s: str) -> dict[str, str]:
    ct, mr = f"{s}_ses-quadra_acq-LOWDOSE_ce-none_rec-ac", f"{s}_ses-vida_task-breathhold_acq-DIXONbodyIN"
    return {"ct": f"train/{s}/ses-quadra/ct/{ct}_ct.nii.gz", "mr": f"train/{s}/ses-vida/anat/{mr}_T1w.nii.gz",
            "body": f"train/derivatives/totalsegmentator/{s}/ses-quadra/ct/{ct}_seg-body_dseg.nii.gz"}


def fetch(raw: Path, relative: str) -> Path:
    if not (raw / relative).exists():
        from huggingface_hub import hf_hub_download
        hf_hub_download(REPOSITORY, relative, repo_type="dataset", revision=REVISION, local_dir=raw)
    return raw / relative


def ct_hu(path: Path) -> sitk.Image:
    """The CT as the whole Hounsfield units its header's scaling was made from."""
    ct = sitk.ReadImage(str(path))
    values = sitk.GetArrayFromImage(ct)
    hu = np.rint(values)
    assert np.abs(values - hu).max() < 0.05 and hu.min() >= -1024 and hu.max() <= 3071, path
    out = sitk.GetImageFromArray(hu.astype(np.int16))
    out.CopyInformation(ct)
    return out


def transform(saved) -> sitk.Transform:
    """The saved transform, a CT point x to its MR point."""
    affine = sitk.AffineTransform(3)
    affine.SetMatrix(saved["affine"][:9].tolist()), affine.SetTranslation(saved["affine"][9:].tolist())
    field = saved["field"]
    for axis in range(3):  # the differences back to the field
        field = np.cumsum(field, axis=axis, dtype=np.int16)
    u = sitk.GetImageFromArray(field * 0.1, isVector=True)  # tenths of a mm
    u.SetOrigin(saved["field_origin"].tolist()), u.SetSpacing(saved["field_spacing"].tolist())
    u.SetDirection(saved["field_direction"].tolist())
    steps = [sitk.TranslationTransform(3, saved["translation"].tolist()), affine, sitk.DisplacementFieldTransform(u)]
    return sitk.CompositeTransform(steps)  # the last one first


def arms(seg: np.ndarray, grow: int = 3) -> np.ndarray:
    """The arms in TotalSegmentator's body map (1 = trunk, 2 = extremities, the head included; axis 0 = z, feet first),
    as Valentin Boussot's arms.py for TotalSynth's Multimodal-HC pairs: the head is the extremity component above the
    trunk; above the middle of the trunk every other extremity voxel is an arm; going down, a 2D component meeting the
    arm of the slice above is arm, all of it, or only its part under that arm when it is much larger (a hand on a thigh)."""
    trunk, ext = seg == 1, seg == 2
    tz = np.where(trunk.any((1, 2)))[0]
    parts, _ = nd.label(ext)
    ext &= ~np.isin(parts, np.unique(parts[tz[-1] + 1:])[1:])  # the head: the component above the trunk
    out = np.zeros_like(ext)
    mid = (tz[0] + tz[-1]) // 2
    out[mid:tz[-1] + 1] = ext[mid:tz[-1] + 1]
    for z in range(mid - 1, -1, -1):
        reach = nd.binary_dilation(out[z + 1], iterations=grow)
        lab, n = nd.label(ext[z])
        for k in range(1, n + 1):
            c = lab == k
            if (c & reach).any():
                out[z] |= c if c.sum() <= 1.5 * (out[z + 1] & nd.binary_dilation(c, iterations=grow)).sum() else c & out[z + 1]
    return out


def case(ct: sitk.Image, body: sitk.Image, mr: sitk.Image, saved, out: Path) -> None:
    assert body.GetDirection()[8] > 0, "arms() expects the slices feet first"
    seg = sitk.GetArrayFromImage(body)
    kept = sitk.GetImageFromArray(((seg > 0) & ~arms(seg)).astype(np.uint8))
    kept.CopyInformation(body)
    box = saved["box"].tolist()
    target = sitk.RegionOfInterest(ct, box[3:], box[:3])
    to_mr = transform(saved)
    grid = sitk.Image(mr.GetSize(), sitk.sitkUInt8) + 1
    grid.CopyInformation(mr)
    out.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(target, str(out / "CT.nii.gz"), True)
    sitk.WriteImage(sitk.Resample(mr, target, to_mr, sitk.sitkLinear, 0.0, sitk.sitkFloat32), str(out / "MR.nii.gz"), True)
    reach = sitk.Resample(grid, target, to_mr, sitk.sitkNearestNeighbor, 0)
    inside = sitk.RegionOfInterest(kept, box[3:], box[:3])
    sitk.WriteImage(inside & reach, str(out / "mask.nii.gz"), True)


if __name__ == "__main__":
    if sys.argv[1] == "--pool":
        for path in (HERE / "transforms").glob("*.npz"):
            (Path(sys.argv[2]) / path.stem).mkdir(parents=True, exist_ok=True)
        sys.exit()
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    info = json.loads((HERE / "dataset.json").read_text())
    for name in sys.argv[3:] or info["cases"] + info["development"]:
        paths = {k: fetch(raw, v) for k, v in files(name).items()}
        body = sitk.ReadImage(str(paths["body"]))
        case(ct_hu(paths["ct"]), body, sitk.ReadImage(str(paths["mr"]), sitk.sitkFloat32), np.load(HERE / "transforms" / f"{name}.npz"), out / name)
        print(name, flush=True)
