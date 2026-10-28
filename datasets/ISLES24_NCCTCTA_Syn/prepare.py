"""ISLES'24, non-contrast CT to CT angiography: one folder a patient, from the challenge's training archive (train.7z,
99 GB, of zenodo.org/records/17652035, MD5 4959a5dd2438d53e3c86d6858484e781).

    python prepare.py https://zenodo.org/api/records/17652035/files/train.7z/content OUT [CASE ...]
    python prepare.py train.7z OUT [CASE ...]

The archive is one solid 7z, so it is fetched whole (into OUT/../raw/ when given its URL); a local archive is checked
against the record's MD5. Only the members of the cases written are unpacked, into a temporary folder in OUT. A case
is a patient, named as the archive names it without "sub-" (stroke0001). By default, the descriptor's test and
development cases. Needs py7zr (pip install py7zr), SimpleITK and numpy.

Each folder holds:

- ncct.nii.gz, the admission non-contrast CT (raw_data/sub-<case>/ses-01/sub-<case>_ses-01_ncct.nii.gz): the source,
  in Hounsfield units, defaced by the provider, its voxels as delivered.
- cta.nii.gz, the CT angiography of the same admission as the provider registered it onto the NCCT (rigid, elastix or
  NiftyReg) and resampled it onto its grid (derivatives/sub-<case>/ses-01/sub-<case>_ses-01_space-ncct_cta.nii.gz):
  the target, its voxels as delivered, under the NCCT's header. The script checks that the two headers agree; they
  differ by up to 3e-6 in their direction cosines on tilted grids, the float precision of the provider's files, so the
  three files are written by one writer from the NCCT's geometry.
- mask.nii.gz, where both scans hold the head: on each, the voxels above -500 HU, opened by one in-plane voxel, the
  largest connected part, its holes filled slice by slice; then the two intersected. It leaves out the air around the
  head, what one scan's field of view or defacing removed and the other kept, and the couch.

Left out: the CT perfusion and its maps, the follow-up MR, the vessel masks and the clinical tables.
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import py7zr
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import download_file

URL = "https://zenodo.org/api/records/17652035/files/train.7z/content"
MD5 = "4959a5dd2438d53e3c86d6858484e781"
FILES = {"ncct.nii.gz": "train/raw_data/sub-{0}/ses-01/sub-{0}_ses-01_ncct.nii.gz",
         "cta.nii.gz": "train/derivatives/sub-{0}/ses-01/sub-{0}_ses-01_space-ncct_cta.nii.gz"}


def head(ct: sitk.Image) -> sitk.Image:
    """The voxels above -500 HU, opened by one in-plane voxel, the largest connected part, its holes filled slice by slice."""
    mask = sitk.BinaryMorphologicalOpening(ct > -500, [1, 1, 0])
    mask = sitk.RelabelComponent(sitk.ConnectedComponent(mask), sortByObjectSize=True) == 1
    # slice by slice through the arrays: a tilted gantry gives each 2D slice its own origin
    filled = sitk.GetImageFromArray(np.stack([sitk.GetArrayFromImage(sitk.BinaryFillhole(mask[:, :, k]))
                                              for k in range(mask.GetSize()[2])]).astype(np.uint8))
    filled.CopyInformation(mask)
    return filled


source, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
info = json.loads(Path(__file__).with_name("dataset.json").read_text())
cases = sys.argv[3:] or info["cases"] + info["development"]
archive = download_file(out.parent / "raw" / "train.7z" if source.startswith("https://") else Path(source), URL, MD5)
unpacked = Path(tempfile.mkdtemp(dir=out))
with py7zr.SevenZipFile(archive) as z:
    z.extract(unpacked, targets=[member.format(case) for case in cases for member in FILES.values()])
for case in cases:
    folder = out / case
    folder.mkdir(exist_ok=True)
    ncct, cta = (sitk.ReadImage(str(unpacked / FILES[name].format(case))) for name in FILES)
    assert cta.GetSize() == ncct.GetSize() and np.allclose(cta.GetOrigin(), ncct.GetOrigin(), atol=0.01) and \
        np.allclose(cta.GetSpacing(), ncct.GetSpacing(), atol=1e-4) and \
        np.allclose(cta.GetDirection(), ncct.GetDirection(), atol=1e-4), f"{case}: the CTA is not on the NCCT's grid"
    cta.CopyInformation(ncct)
    sitk.WriteImage(ncct, str(folder / "ncct.nii.gz"), True)
    sitk.WriteImage(cta, str(folder / "cta.nii.gz"), True)
    mask = head(ncct) & head(cta)
    sitk.WriteImage(mask, str(folder / "mask.nii.gz"), True)
    print(case, flush=True)
shutil.rmtree(unpacked)
