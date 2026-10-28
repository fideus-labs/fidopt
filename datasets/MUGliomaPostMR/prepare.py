"""MU-Glioma-Post: one folder a case, a patient's earliest timepoint with a tumour mask, from TCIA (doi.org/10.7937/7k9k-3c83).

    python prepare.py RAW OUT [PatientID_nnnn_Timepoint_N ...]

RAW holds the collection's NIfTI files, PatientID_nnnn_Timepoint_N_<file>.nii.gz, at any depth: "Download" on the
collection page (Images (skull-stripped) and Segmentations, version 1 of 2025-03-21) is an IBM Aspera faspex public
link, no account, to one package of 11.9 GB (MU-Glioma-Post/PatientID_nnnn/Timepoint_N/), which Aspera Connect, IBM's
free ascp or IBM's aspera-cli receives whole or one file at a time (ascli faspex5 packages receive --url=<link> 1030
<path> ... --to-folder=RAW). A timepoint has five files: the T1 before contrast (brain_t1n), the post-contrast T1
(brain_t1c), the T2 (brain_t2w), the FLAIR (brain_t2f) and the tumour mask (tumorMask); two of the 596 timepoints have
no mask (PatientID_0187's third, PatientID_0191's first), and every timepoint has the four sequences.

A case is named after its patient and timepoint. Without names, every patient whose files RAW holds gives one case, its
earliest timepoint with the mask and the four sequences (Timepoint_1 for 187 of the 203 patients, a later one for 16
whose numbering starts later or whose first timepoint has no mask); the names given are prepared as they are.
OUT/<case> receives image.nii, the four sequences as one image of four components a voxel in the order T1, T1Gd, T2,
FLAIR (brain_t1n, brain_t1c, brain_t2w, brain_t2f), their values and pixel type untouched, and seg.nii.gz, the mask
copied byte for byte. The provider registered every series to the SRI24 atlas, resampled it to 1 mm and skull-stripped
it, so the four sequences and the mask lie on one grid (240 x 240 x 155) under one header, which the script checks. A
case whose mask holds no tumour would be left out; none of the 203 is. image.nii is written uncompressed: fidopt build
compresses it the same way every time.

Needs SimpleITK.
"""
import shutil
import sys
from pathlib import Path

import SimpleITK as sitk

SEQUENCES = ("brain_t1n", "brain_t1c", "brain_t2w", "brain_t2f")  # the channels, in this order

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
files = {p.name: p for p in raw.rglob("PatientID_*.nii.gz")}
complete = [name[:-len("_tumorMask.nii.gz")] for name in files if name.endswith("_tumorMask.nii.gz")]
complete = [case for case in complete if all(f"{case}_{q}.nii.gz" in files for q in SEQUENCES)]
first = {}
for case in sorted(complete, key=lambda c: (c.rsplit("_Timepoint_", 1)[0], int(c.rsplit("_", 1)[1]))):
    first.setdefault(case.rsplit("_Timepoint_", 1)[0], case)
for case in sys.argv[3:] or sorted(first.values()):
    images = [sitk.ReadImage(str(files[f"{case}_{q}.nii.gz"])) for q in SEQUENCES]
    labels = sitk.ReadImage(str(files[f"{case}_tumorMask.nii.gz"]))
    assert all(i.IsSameImageGeometryAs(labels) and i.GetPixelID() == images[0].GetPixelID() for i in images), \
        f"{case}: the sequences and the mask are not on one grid, or not of one pixel type"
    if not sitk.GetArrayViewFromImage(labels).any():
        print(case, "left out: no tumour in its mask", flush=True)
        continue
    (out / case).mkdir(parents=True, exist_ok=True)
    image = sitk.Compose(images)
    image.CopyInformation(images[0])
    sitk.WriteImage(image, str(out / case / "image.nii"))
    shutil.copyfile(files[f"{case}_tumorMask.nii.gz"], out / case / "seg.nii.gz")
    print(case, flush=True)
