"""MRBrainS18 (doi:10.34894/E0U32Q, DataverseNL version 1.0, UMC Utrecht Data Access License): one folder a subject,
its three aligned MR sequences as one image, the manual labels and the region the challenge leaves unscored.

    python prepare.py --pool OUT          OUT/test/<case> and OUT/training/<case>, empty, for fidopt draw
    python prepare.py OUT [CASE ...]      the cases named, by default the descriptor's test and development cases

The record holds training.zip (7 subjects) and test.zip (23), each training/<n>/ or test/<n>/ with orig/ (as
acquired), pre/ (bias corrected with N4ITK) and segm.nii.gz, the reference on the FLAIR's grid. A case is subject n,
named subject_<n>. The record is checked to list the archives pinned below (SHA-1), then only pre/reg_T1, pre/reg_IR,
pre/FLAIR and segm of a case are read, by HTTP range requests on DataverseNL's access API, which needs no account
(downloading the files implies acceptance of the UMC Utrecht terms, which the owner of the benchmark has accepted).

- image.nii: the T1 and the T1 inversion recovery registered to the FLAIR by the provider, and the FLAIR, as one
  vector image on the FLAIR's grid, channels t1, t1ir, flair, as delivered (32-bit floats).
- labels.nii.gz: segm's labels 1 to 8; its labels 9 (infarction) and 10 (other) set to 0.
- ignore.nii.gz: 1 where segm is 9 or 10, the region the challenge's evaluation takes out of both maps.

Every file is written under the FLAIR's header; their own differ from it by rounding at most (1.2e-4 in the direction of
subject_15's segm).

Needs SimpleITK, numpy and requests.
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import _session, open_zip

RECORD = "https://dataverse.nl/api/datasets/:persistentId/?persistentId=doi:10.34894/E0U32Q"
ACCESS = "https://dataverse.nl/api/access/datafile/{}"
ARCHIVES = {"training.zip": (402709, "1620779edc3f87bcc489e27daef6a5f3f2fbb67c"),
            "test.zip": (402708, "15cd89cd8ff8c06be1fd93197d8f9ff96d7674a3")}
SEQUENCES = ("pre/reg_T1", "pre/reg_IR", "pre/FLAIR")  # the channels t1, t1ir, flair

listed = {f["dataFile"]["id"]: f["dataFile"]["checksum"]["value"]
          for f in _session().get(RECORD, timeout=300).json()["data"]["latestVersion"]["files"]}
assert all(listed.get(i) == sha1 for i, sha1 in ARCHIVES.values()), "the record changed"
subjects = {}  # case: its archive and its folder in it
for name, (i, _) in ARCHIVES.items():
    archive = open_zip(ACCESS.format(i), expires=1800)  # each read asks a fresh signed link once the last is old
    for member in archive.namelist():
        parts = member.split("/")
        if len(parts) == 3 and parts[2] == "segm.nii.gz":
            subjects[f"subject_{parts[1]}"] = (archive, f"{parts[0]}/{parts[1]}")
assert len(subjects) == 30, "the archives changed"

if sys.argv[1] == "--pool":
    for case, (_, folder) in subjects.items():
        (Path(sys.argv[2]) / folder.split("/")[0] / case).mkdir(parents=True, exist_ok=True)
    sys.exit()


def read(archive, member: str) -> sitk.Image:
    with tempfile.NamedTemporaryFile(suffix=".nii.gz") as file:
        file.write(archive.read(member)), file.flush()
        return sitk.ReadImage(file.name)


info = json.loads((Path(__file__).parent / "dataset.json").read_text())
for case in sys.argv[2:] or info["cases"] + info["development"]:
    archive, source = subjects[case]
    folder = Path(sys.argv[1]) / case
    folder.mkdir(parents=True, exist_ok=True)
    images = [read(archive, f"{source}/{s}.nii.gz") for s in SEQUENCES]
    segm = read(archive, f"{source}/segm.nii.gz")
    flair = images[-1]
    for image in images + [segm]:
        assert image.GetSize() == flair.GetSize() and np.allclose(image.GetOrigin(), flair.GetOrigin(), atol=1e-3) and \
            np.allclose(image.GetDirection(), flair.GetDirection(), atol=1e-3), case
        image.CopyInformation(flair)
    sitk.WriteImage(sitk.Compose([sitk.Cast(i, sitk.sitkFloat32) for i in images]), str(folder / "image.nii"))
    s = sitk.GetArrayFromImage(segm)
    for name, array in (("labels", np.where(s <= 8, s, 0)), ("ignore", np.isin(s, (9, 10)))):
        out = sitk.GetImageFromArray(array.astype(np.uint8))
        out.CopyInformation(flair)
        sitk.WriteImage(out, str(folder / f"{name}.nii.gz"), True)
    print(case, flair.GetSize(), np.unique(s).tolist(), f"{np.isin(s, (9, 10)).sum()} voxels ignored", flush=True)
