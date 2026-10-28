"""HaN-Seg, T1 MR to CT (zenodo.org/records/7442914, version 1.0, CC BY-NC-ND 4.0): one folder a patient, its T1 MR
registered onto its planning CT by the corpus.

    HANSEG_TRANSFORMS=transforms python prepare.py OUT [CASE ...]   the cases named, by default every case of TRANSFORMS
    HANSEG_ZIP=HaN-Seg.zip ...    the same from a local copy of the deposit's zip
    HANSEG_DIR=HaN-Seg ...        or from the zip unpacked (the folder that holds set_1)

The deposit is one zip of 4.9 GB (MD5 c3d3070de3034933a63031b73b9cf0fc): HaN-Seg/set_1/case_NN/ holds the planning CT
(case_NN_IMG_CT.nrrd) and the T1 MR (case_NN_IMG_MR_T1.nrrd), each on its own grid and in its own frame: the release
does not register them. Only those two files of a case are read, from the zip by HTTP range requests of 8 MB.

Each transform was made once by the corpus, the CT fixed and the MR moving, and is applied here, never computed again.
The transforms are fields computed from CC BY-NC-ND images: they are kept on the reference machine and not distributed,
so the set builds there only. HANSEG_TRANSFORMS names their folder; TRANSFORMS pins each file's sha256, which the script
checks. <case>.npz holds the box of the CT's grid that was registered (index and size, in voxels)
and the transform from a CT point x to its MR point, translation(field(x)) or translation(matrix(x)):

- translation: minus the start, a shift once added to the MR's origin (mm);
- field: the registration's displacement, its affine stage included, x + u(x), u as 16-bit integers in tenths of a
  mm, sampled every 3 mm from the box's first voxel (field_origin, field_spacing, field_direction), read linearly;
- matrix: instead of the field, a rigid registration (9 values then a translation, mm), for a patient whose
  deformable registration did worse than it (the descriptor's notes).

Each case folder gets:

- CT.nii.gz, the target: the planning CT cut to the box, its voxels untouched (as 16-bit integers, Hounsfield units
  from -1000 to 3000 as the provider clipped them);
- MR.nii.gz, the image: the T1 MR resampled onto that box through the transform, linearly, float32, 0 past its grid;
  its values as delivered, less 32768 where the deposit stores them from 32768 up (its minimum 32768 or more), so that
  every MR's blank is 0;
- mask.nii.gz: the CT's body (above -500 HU, opened by 2 voxels in the slice so that the couch and the thermoplastic mask
  come apart, its largest component, each slice's holes filled) where the MR holds data through the transform: inside
  its grid and off its blank voxels (whole slices and corners at 0; a slice's holes are kept).

Needs SimpleITK, numpy and requests.
"""
import hashlib
import io
import os
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import Remote

DEPOSIT = "https://zenodo.org/api/records/7442914/files/HaN-Seg.zip/content"
SIZE = 4938848306  # the record's file, MD5 c3d3070de3034933a63031b73b9cf0fc; zipfile checks each member's CRC
TRANSFORMS = {  # <case>.npz: its sha256
    "case_01": "c085057b40bcca3395c75a49b5d989959834476c53f8873a4bcf3b965f66796c",
    "case_02": "76f31f1ecf99a4c5e4e13fe172c1616b4ca32b284f89d5a9bea6e04232c781e7",
    "case_03": "999c81b6c75c5d8f65930ef7e13f08dec245bdeb47763cf81c9b9d9ec402dcc2",
    "case_04": "8384be3f49550bf79e04bb08f93cd48ae63b2dcf2681d137c6c541144c869cb7",
    "case_06": "4bf401a1a7973be3119bf44eae390e356f84ffe889635dbf8a7a2b1c1f9a7d0a",
    "case_11": "2cb9eba0e4fcb0e794afb09bd50ed63c78c23a32ecc60d0f2269de5e14ec97fc",
    "case_16": "ea5d97618374031cd3d123a6f05ba4a6c4084303cebb0207b51b408f7ca77af1",
    "case_17": "fb35797ae43eee8bde0e175f431e759cf908953ac9cf0fcd640679b700b49b62",
    "case_18": "a925437892bd560314db923f31d52aa355c3628ce3e70453fd5bc2a1371eb79a",
    "case_19": "2760f706a29e564eff40ac1f9d070420d83bb0e0706e2ebc4554274b9c857740",
    "case_20": "82f59d6b0cd99391dcd24008c7410cba69c8b91e752808a98998296ccf32ac24",
    "case_25": "3049ddd2205d47a605b0de98aa04bf7fea82da7917fca22d5c39d8a5af87e759",
    "case_30": "e5317c0eda778450b6698ac5778fcb101064ad7661c9e2cb3277e6f63d3bc98a",
    "case_31": "53803df644f200189151d779de99101a55aa172526ccf91124c6472c2dc729ec",
    "case_32": "59d7294433f479774efec3eb646084d652d05ab8f14544913235b27605c7fb26",
    "case_33": "392fd4a9e144ce9190e6a12f2b54e99690f0a957ba8652e2e621f3ecbe28ef3b",
    "case_35": "2720cd3194f15e878b38dccb2cd45033978e574929adcb149e32bab3c2a0245a",
    "case_36": "e0bca3d0848412f1620b238667a49b5bbe3a0b456aaec34375c723b5edc77e6e",
    "case_37": "06c985f516c7a08d42c707e2a03dad03bed2a400594561460e0f34f49ff20a35",
    "case_41": "95f1215536f9f583de43e6896a8229f9ebcc761b729660f8acb9abb802131670",
}


def reader():
    """read(member) -> bytes, from HANSEG_DIR, HANSEG_ZIP or the deposit."""
    if folder := os.environ.get("HANSEG_DIR"):
        return lambda member: (Path(folder) / member.removeprefix("HaN-Seg/")).read_bytes()
    if local := os.environ.get("HANSEG_ZIP"):
        assert os.path.getsize(local) == SIZE, "not the deposit's zip"
        return zipfile.ZipFile(local).read
    assert Remote(DEPOSIT).size == SIZE, "the deposit changed"
    return zipfile.ZipFile(io.BufferedReader(Remote(DEPOSIT), 1 << 23)).read


def image(data: bytes, pixel) -> sitk.Image:
    with tempfile.NamedTemporaryFile(suffix=".nrrd") as file:
        file.write(data), file.flush()
        return sitk.ReadImage(file.name, pixel)


def body(ct: sitk.Image) -> sitk.Image:
    mask = sitk.BinaryMorphologicalOpening(ct > -500, [2, 2, 0])
    mask = sitk.RelabelComponent(sitk.ConnectedComponent(mask), sortByObjectSize=True) == 1
    filled = sitk.JoinSeries([sitk.BinaryFillhole(mask[:, :, k]) for k in range(mask.GetSize()[2])])
    filled.CopyInformation(mask)
    return sitk.Cast(filled, sitk.sitkUInt8)


def data(mr: sitk.Image) -> sitk.Image:
    """Where the MR holds data: not 0, each slice's holes filled, so that dark tissue inside stays."""
    held = mr != 0
    filled = sitk.JoinSeries([sitk.BinaryFillhole(held[:, :, k]) for k in range(held.GetSize()[2])])
    filled.CopyInformation(mr)
    return filled


def transform(saved) -> sitk.Transform:
    """The saved transform, a CT point x to its MR point."""
    steps = [sitk.TranslationTransform(3, saved["translation"].tolist())]
    if "field" in saved:
        u = sitk.GetImageFromArray(saved["field"] * 0.1, isVector=True)  # tenths of a mm
        u.SetOrigin(saved["field_origin"].tolist()), u.SetSpacing(saved["field_spacing"].tolist())
        u.SetDirection(saved["field_direction"].tolist())
        steps.append(sitk.DisplacementFieldTransform(u))
    else:
        rigid = sitk.AffineTransform(3)
        rigid.SetMatrix(saved["matrix"][:9].tolist()), rigid.SetTranslation(saved["matrix"][9:].tolist())
        steps.append(rigid)
    return sitk.CompositeTransform(steps)  # the last one first


def case(ct: sitk.Image, mr: sitk.Image, saved, out: Path) -> None:
    box = saved["box"].tolist()
    target = sitk.RegionOfInterest(ct, box[3:], box[:3])
    to_mr = transform(saved)
    if sitk.GetArrayViewFromImage(mr).min() >= 32768:  # stored from 32768 up: the offset taken out
        mr = mr - 32768
    out.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(target, str(out / "CT.nii.gz"), True)
    sitk.WriteImage(sitk.Resample(mr, target, to_mr, sitk.sitkLinear, 0.0, sitk.sitkFloat32), str(out / "MR.nii.gz"), True)
    held = sitk.Resample(data(mr), target, to_mr, sitk.sitkNearestNeighbor, 0)
    sitk.WriteImage(body(target) & held, str(out / "mask.nii.gz"), True)


if __name__ == "__main__":
    out, read, folder = Path(sys.argv[1]), reader(), Path(os.environ["HANSEG_TRANSFORMS"])
    for name in sys.argv[2:] or sorted(TRANSFORMS):
        stored = (folder / f"{name}.npz").read_bytes()
        assert hashlib.sha256(stored).hexdigest() == TRANSFORMS[name], f"{name}: not the corpus's transform"
        member = f"HaN-Seg/set_1/{name}/{name}"
        ct = image(read(f"{member}_IMG_CT.nrrd"), sitk.sitkInt16)  # -1000 to 3000: 16 bits hold every value
        mr = image(read(f"{member}_IMG_MR_T1.nrrd"), sitk.sitkFloat32)
        case(ct, mr, np.load(io.BytesIO(stored)), out / name)
        print(name, flush=True)
