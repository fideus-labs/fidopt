"""ISLES'24: one folder a patient, from the challenge's training archive (train.7z, 99 GB, of zenodo.org/records/17652035,
MD5 4959a5dd2438d53e3c86d6858484e781).

    python prepare.py https://zenodo.org/api/records/17652035/files/train.7z/content OUT [CASE ...]
    python prepare.py train.7z OUT [CASE ...]

The archive is one solid 7z, so it is fetched whole (into OUT/../raw/ when given its URL); a local archive is checked
against the record's MD5. Only the members of the cases written are unpacked, into a temporary folder in OUT. A case
is a patient, named as the archive names it without "sub-" (stroke0001). By default, the descriptor's test and
development cases. Needs py7zr (pip install py7zr), SimpleITK and numpy.

image.nii.gz holds the follow-up diffusion images of the patient, 2 to 9 days after the admission CT, as one image of
two components a voxel, in the order of "channels": the DWI trace image, then the ADC map
(derivatives/sub-<case>/ses-02/sub-<case>_ses-02_space-ncct_dwi.nii.gz and ..._adc.nii.gz). The provider registered
them onto the admission NCCT (affine, elastix or NiftyReg), resampled them onto its grid and skull-stripped them (HD-BET); they
come as 64-bit floats and are written as 32-bit floats, under the DWI's header. lesion.nii.gz is the provider's mask
of the final infarct on that grid (..._space-ncct_lesion-msk.nii.gz, values 0 and 1 stored as floats), written 1
inside as 8-bit integers. The script checks that the three files share one grid.

Left out: the admission CT (NCCT, CTA, CTP and perfusion maps), the vessel masks and the clinical tables.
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
FILES = {"dwi": "train/derivatives/sub-{0}/ses-02/sub-{0}_ses-02_space-ncct_dwi.nii.gz",
         "adc": "train/derivatives/sub-{0}/ses-02/sub-{0}_ses-02_space-ncct_adc.nii.gz",
         "mask": "train/derivatives/sub-{0}/ses-02/sub-{0}_ses-02_space-ncct_lesion-msk.nii.gz"}


source, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
info = json.loads(Path(__file__).with_name("dataset.json").read_text())
cases = sys.argv[3:] or info["cases"] + info["development"]
archive = download_file(out.parent / "raw" / "train.7z" if source.startswith("https://") else Path(source), URL, MD5)
unpacked = Path(tempfile.mkdtemp(dir=out))
with py7zr.SevenZipFile(archive) as z:
    z.extract(unpacked, targets=[member.format(case) for case in cases for member in FILES.values()])
for case in cases:
    dwi, adc, mask = (sitk.ReadImage(str(unpacked / FILES[name].format(case))) for name in FILES)
    for name, other in (("ADC map", adc), ("mask", mask)):
        assert other.GetSize() == dwi.GetSize() and np.allclose(other.GetOrigin(), dwi.GetOrigin(), atol=0.01) and \
            np.allclose(other.GetSpacing(), dwi.GetSpacing(), atol=1e-4) and \
            np.allclose(other.GetDirection(), dwi.GetDirection(), atol=1e-4), f"{case}: the {name} is not on the DWI's grid"
    values = np.unique(sitk.GetArrayViewFromImage(mask))
    assert set(values) <= {0, 1} and 1 in values, f"{case}: a mask holding {values}"
    folder = out / case
    folder.mkdir(exist_ok=True)
    image = sitk.Compose([sitk.Cast(dwi, sitk.sitkFloat32), sitk.Cast(adc, sitk.sitkFloat32)])
    image.CopyInformation(dwi)
    sitk.WriteImage(image, str(folder / "image.nii.gz"), True)
    lesion = sitk.Cast(mask != 0, sitk.sitkUInt8)
    lesion.CopyInformation(dwi)
    sitk.WriteImage(lesion, str(folder / "lesion.nii.gz"), True)
    print(case, flush=True)
shutil.rmtree(unpacked)
