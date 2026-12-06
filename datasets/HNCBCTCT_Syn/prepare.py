"""Head Neck CBCT CT (HUST), CBCT to CT: one folder a patient, from the dataset's archive (Head-Neck-CBCT-CT.rar,
406 MB, of zenodo.org/records/13231287).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The archive holds ct/<n>.nii.gz and cbct/<n>.nii.gz for 190 patients, n from 0 to 195 (52, 60, 76, 99, 120 and 149 are
missing from both). Patient n is the case case<nnn>; the pool is the 190, as ../HNCBCTCT/source.json lists them. A case
needs its transform in transforms/, which the descriptor's test and development cases have. A RAR cannot be read by
ranges: the archive is downloaded whole to RAW/Head-Neck-CBCT-CT.rar when it is not there and checked against its MD5
either way, and each member read against its size and sha256 (../HNCBCTCT/source.json). Each folder holds:

- ct.nii.gz, the planning CT, copied byte for byte: the target, never resampled.
- cbct.nii.gz, the first-day CBCT resampled onto the CT's grid through transforms/<case>.tfm.gz, by linear
  interpolation, as float32, 0 (the provider's air and background) where the transform leaves the CBCT's grid.
- mask.nii.gz, the CT's body inside the CBCT's field of view: the CT's voxels above 0 (the provider set the
  background and the air to 0), the largest connected part, its holes (airways, sinuses) filled slice by slice; then
  only where the transform lands inside the CBCT's grid.

A transform maps a point of the CT to the matching point of the CBCT (ITK's convention). It is a saved, gzipped ITK
composite from IMPACT-Reg's Elastix_IMPACT_Jacobian preset. The original 20 transforms contain an Euler rigid stage
and a cubic B-spline; the nine added transforms contain the B-spline, and three also contain a translation to undo a
temporary centre-aligned CBCT header used for intensity-only initialisation. The registration used copies of the
images rescaled towards Hounsfield units; the case keeps the provider's values. Registration is not run again here.

Needs unrar-cffi (pip install unrar-cffi), SimpleITK and numpy.
"""
import gzip
import hashlib
import json
import re
import sys
import tempfile
from pathlib import Path

import SimpleITK as sitk

HERE = Path(__file__).resolve().parent


def body(ct: sitk.Image) -> sitk.Image:
    """The CT's voxels above 0, their largest connected part, its holes filled on each axial slice."""
    part = sitk.RelabelComponent(sitk.ConnectedComponent(ct > 0)) == 1
    filled = sitk.JoinSeries([sitk.BinaryFillhole(part[:, :, k]) for k in range(part.GetSize()[2])])
    filled.CopyInformation(ct)
    return filled


def case(ct_bytes: bytes, cbct_bytes: bytes, transform_file: Path, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "ct.nii.gz").write_bytes(ct_bytes)
    with tempfile.TemporaryDirectory() as work:
        (Path(work) / "cbct.nii.gz").write_bytes(cbct_bytes)
        (Path(work) / "transform.tfm").write_bytes(gzip.decompress(transform_file.read_bytes()))
        cbct, transform = sitk.ReadImage(f"{work}/cbct.nii.gz"), sitk.ReadTransform(f"{work}/transform.tfm")
    ct = sitk.ReadImage(str(folder / "ct.nii.gz"))
    sitk.WriteImage(sitk.Resample(cbct, ct, transform, sitk.sitkLinear, 0.0, sitk.sitkFloat32), str(folder / "cbct.nii.gz"), True)
    grid = sitk.Image(cbct.GetSize(), sitk.sitkUInt8) + 1
    grid.CopyInformation(cbct)
    view = sitk.Resample(grid, ct, transform, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    sitk.WriteImage(sitk.And(body(ct), view), str(folder / "mask.nii.gz"), True)


if __name__ == "__main__":
    source = json.loads((HERE.parent / "HNCBCTCT" / "source.json").read_text())
    if sys.argv[1] == "--pool":
        for name in source["files"]:
            (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
        sys.exit()
    from unrar.cffi import rarfile
    sys.path.insert(0, str(HERE.parent))
    from fetch import download_file
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    path = download_file(raw / "Head-Neck-CBCT-CT.rar", source["archive"]["url"], source["archive"]["md5"])
    archive = rarfile.RarFile(str(path))
    info = json.loads((HERE / "dataset.json").read_text())
    wanted = set(sys.argv[3:] or info["cases"] + info["development"])
    files = {}
    for item in archive.namelist():
        match = re.fullmatch(r"Head-Neck-CBCT-CT/(ct|cbct)/(\d+)\.nii\.gz", item)
        if match and f"case{int(match[2]):03d}" in wanted:
            files.setdefault(f"case{int(match[2]):03d}", {})[match[1]] = item
    for name in sorted(wanted):
        if set(files.get(name, {})) != {"ct", "cbct"}:
            raise SystemExit(f"{name}: not in the archive with both images")
        images = {}
        for side in ("ct", "cbct"):
            pin = source["files"][name][side]
            data = archive.read(files[name][side])
            if files[name][side] != pin["member"] or len(data) != pin["size"] or hashlib.sha256(data).hexdigest() != pin["sha256"]:
                raise ValueError(f"HNCBCTCT source member differs from pin: {files[name][side]}")
            images[side] = data
        case(images["ct"], images["cbct"], HERE / "transforms" / f"{name}.tfm.gz", out / name)
        print(name, flush=True)
