"""UMD, the Uterine Myoma MRI Dataset: one folder a patient, from UMD.zip of figshare (doi.org/10.6084/m9.figshare.23541312.v3).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

UMD.zip (4,759,295,077 bytes, https://ndownloader.figshare.com/files/44111183) is read from figshare by HTTP range
requests, without an account, only the cases asked for, nothing to RAW: its size is checked against the one pinned and
zipfile checks each member's CRC. A case is named as the archive names its folder, UMD_221129_<nnn>; the pool is the
267 the corpus draws from (see below).

Each folder holds the patient's sagittal T2-weighted image as NIfTI (UMD_221129_<nnn>_t2.nii.gz), its DICOM slices
(not used) and its label map, drawn in ITK-SNAP: 1 uterine wall, 2 uterine cavity, 3 myoma, 4 nabothian cyst. The
image is copied as it is (T2.nii.gz). The label map (labels.nii.gz) is the folder's other NIfTI file, whatever its
name: <case>_seg.nii.gz for 266 cases, UMD_2221129_037_seg.nii.gz for one, <case>_seq.nii.gz for 33. A map that is
gzip-compressed and on its image's grid, as ITK-SNAP saves it, is copied as it is; any other is written with its
image's geometry, compressed, its values unchanged (037's is not compressed despite its name).

The 33 cases of a _seq map are left out. Those maps are not compressed either, carry no geometry (an identity header:
1 mm voxels at the origin, though their arrays have the image's size), and hold marks no review would pass: 30 have
labelled voxels apart from the uterus (0.02 to 14 ml), 26 of them on slices beyond the uterus, up to 8 slices (44 mm)
away, and 25 have empty slices inside the labelled range. Of the 267 other maps none has an empty slice, and 15 have a
few stray voxels (0.03 ml at most, 0.5 ml in 037). Asked for by name, a _seq case is written with its image's
geometry: its array lies on the image voxel for voxel (on 045, 061 and 085 the outline of the labels follows the
image's edges better as stored than in any of the 15 other flips and transposes of the array).
Needs SimpleITK and requests.
"""
import json
import sys
import tempfile
from pathlib import Path

import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

URL, SIZE = "https://ndownloader.figshare.com/files/44111183", 4759295077


def geometry(path: Path) -> tuple:
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(path))
    reader.ReadImageInformation()
    return reader.GetSize(), reader.GetOrigin(), reader.GetSpacing(), reader.GetDirection()


archive = open_zip(URL, expires=5)  # figshare's signed links last 10 s
if archive.fp.raw.size != SIZE:
    raise SystemExit("UMD.zip is not the archive pinned")
names = [n for n in archive.namelist() if n.startswith("UMD/UMD_221129_") and n.endswith(".nii.gz")]
left_out = {n.split("/")[1] for n in names if n.endswith("_seq.nii.gz")}
if sys.argv[1] == "--pool":
    for case in {n.split("/")[1] for n in names} - left_out:
        (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
    sys.exit()

out = Path(sys.argv[2])
info = json.loads(Path(__file__).with_name("dataset.json").read_text())
with tempfile.TemporaryDirectory() as work:
    for case in sys.argv[3:] or info["cases"] + info["development"]:
        folder = out / case
        folder.mkdir(parents=True, exist_ok=True)
        image = f"UMD/{case}/{case}_t2.nii.gz"
        (labels,) = [n for n in names if n.startswith(f"UMD/{case}/") and n != image]
        (folder / "T2.nii.gz").write_bytes(archive.read(image))
        data, grid = archive.read(labels), geometry(folder / "T2.nii.gz")
        raw = Path(work) / ("labels.nii.gz" if data[:2] == b"\x1f\x8b" else "labels.nii")  # named by what it holds
        raw.write_bytes(data)
        if raw.suffix == ".gz" and geometry(raw) == grid:
            (folder / "labels.nii.gz").write_bytes(data)
            how = "copied"
        else:
            label_map = sitk.ReadImage(str(raw))
            assert label_map.GetSize() == grid[0], f"{case}: the label map is not on its image's grid"
            label_map.SetOrigin(grid[1]), label_map.SetSpacing(grid[2]), label_map.SetDirection(grid[3])
            sitk.WriteImage(label_map, str(folder / "labels.nii.gz"), True)
            how = "written with the image's geometry"
        raw.unlink()
        print(case, labels.split("/")[-1], how, flush=True)
