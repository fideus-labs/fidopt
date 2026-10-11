"""TopBrain 2025/2026: one folder a patient, from the data release (TopBrain_Data_Release_Batches1n2nTA36_081726.zip of
zenodo.org/records/21972006).

    python prepare.py TopBrain_Data_Release_Batches1n2nTA36_081726.zip OUT [CASE ...]

The archive (2.0 GB), or its URL
(https://zenodo.org/api/records/21972006/files/TopBrain_Data_Release_Batches1n2nTA36_081726.zip/content), from which
remotezip reads only the cases asked for (the 20 below by default). A case is named topcow_<patient id>, as the release
names its files: its images are the TopCoW 2024 images of the same patients, byte for byte (same names, sizes and
CRC-32 in the two archives). Uses nibabel, SimpleITK and imbench, and remotezip for the URL.

The release holds 25 patients (001 to 027, without 009 and 019). Five of them are in datasets/TopCoW: 001, 002, 003
and 014 among its development cases, 008 among its test cases. They stay there, so that no image is in two datasets,
and this dataset holds the 20 others.

The MRA is the fixed image, the CTA the moving one, copied as they are, and so is each image's 2025 label map
(labelsTr_topbrain_v1_mr and _ct: fixed_topbrain.nii.gz, moving_topbrain.nii.gz). Classes 1 to 34 name the same
arteries on both maps; above 34 the two maps reuse the same values for different vessels (the CTA's veins, the MRA's
external carotid branches), so those are set to 0. The internal carotid (4, 6) and ophthalmic (33, 34) arteries are
labelled over different lengths on the two images (the paper's Table 1): each map is split in two, the other 30
classes (fixed_labels.nii.gz, moving_labels.nii.gz) and those four alone (fixed_partial.nii.gz, moving_partial.nii.gz:
the other label set "partial", shown and never ranked). The 2026 maps (labelsTr_topbrain_v2_topaneu36class) are left
out. No patient is dropped: all 20 have both images and both label maps.

Each case's alignment is written next to this file, alignment/<case>.tfm, when the repository does not hold it: the
least-squares rigid on the centres of the circle of Willis classes both maps hold (imbench's rule for "labels", on
TopCoW's eleven classes only), as TopCoW aligns the same images. The other branches are labelled as far as each image
shows them, so their centres do not match and pull the fit off. imbench build would compute a missing transform from
all 30 classes: these files are part of the repository.
"""
import re
import shutil
import sys
import zipfile
from pathlib import Path

import nibabel
import numpy as np
import SimpleITK as sitk

NAMES = {("imagesTr_topbrain", "mr"): "fixed_MRA", ("imagesTr_topbrain", "ct"): "moving_CTA",
         ("labelsTr_topbrain_v1_mr", "mr"): "fixed_topbrain", ("labelsTr_topbrain_v1_ct", "ct"): "moving_topbrain"}
IN_TOPCOW = {"001", "002", "003", "008", "014"}
SHARED = 34
PARTIAL = (4, 6, 33, 34)
COW = {1, 2, 3, 5, 7, 8, 9, 10, 11, 12, 15}  # basilar, P1-P2, M1, communicating, A1-A2 and third A2: TopCoW's classes


def alignment(folder: Path) -> sitk.Transform:
    """The least-squares rigid on the centres of the circle of Willis classes both label maps hold."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from imbench.build import _centroids, least_squares
    x, y = (_centroids(folder / f"{side}_labels.nii.gz") for side in ("fixed", "moving"))
    both = sorted(x.keys() & y.keys() & COW)
    return least_squares(np.array([x[k] for k in both]), np.array([y[k] for k in both]))


if __name__ == "__main__":
    source, out, wanted = sys.argv[1], Path(sys.argv[2]), set(sys.argv[3:])
    if source.startswith("http"):
        from remotezip import RemoteZip
        archive = RemoteZip(source, timeout=120)
    else:
        archive = zipfile.ZipFile(source)
    cases = set()
    for item in archive.namelist():
        match = re.fullmatch(r"TopBrain_Data_Release_\w+/(imagesTr_topbrain|labelsTr_topbrain_v1_mr|labelsTr_topbrain_v1_ct)/"
                             r"topcow_(mr|ct)_(\d+)(_0000)?\.nii\.gz", item)
        case = match and f"topcow_{match[3]}"
        if not match or match[3] in IN_TOPCOW or (wanted and case not in wanted):
            continue
        folder, name = out / case, NAMES[match[1], match[2]]
        folder.mkdir(parents=True, exist_ok=True)
        with archive.open(item) as stream, open(folder / f"{name}.nii.gz", "wb") as target:
            shutil.copyfileobj(stream, target, 1 << 24)
        if name.endswith("_topbrain"):
            image = nibabel.load(folder / f"{name}.nii.gz")
            labels = np.asanyarray(image.dataobj)
            labels = np.where(labels > SHARED, 0, labels).astype(labels.dtype)
            partial = np.isin(labels, PARTIAL)
            for kept, file in ((~partial, "labels"), (partial, "partial")):  # the provider's header, only the values change
                nibabel.Nifti1Image(np.where(kept, labels, 0).astype(labels.dtype), image.affine, image.header).to_filename(
                    folder / f"{name[:-9]}_{file}.nii.gz")
            cases.add(case)
    for case in sorted(cases):
        path = Path(__file__).resolve().parent / "alignment" / f"{case}.tfm"
        if not path.exists():
            path.parent.mkdir(exist_ok=True)
            sitk.WriteTransform(alignment(out / case), str(path))
            print(case, "aligned", flush=True)
