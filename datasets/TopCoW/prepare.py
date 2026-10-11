"""TopCoW 2024: one folder a patient, from the training release (TopCoW2024_Data_Release.zip of
zenodo.org/records/15692630).

    python prepare.py TopCoW2024_Data_Release.zip OUT [CASE ...]

The archive (10.5 GB), or its URL (https://zenodo.org/records/15692630/files/TopCoW2024_Data_Release.zip?download=1),
from which remotezip reads only the cases asked for (all 125 by default). A case is named topcow_<patient id>, as the
release numbers its patients (001 to 090, 131 to 165). Uses nibabel, and remotezip for the URL.

The MRA is the fixed image, the CTA the moving one, copied as they are, and so is each image's label map of the
circle of Willis (fixed_cow.nii.gz, moving_cow.nii.gz). The two internal carotid arteries (labels 4 and 6) do not
cover the same length on the two images: the annotators followed the ICA through the skull base on the MRA, and only
from its last (C7) segment on the CTA. Each map is therefore split in two: the other eleven classes
(fixed_labels.nii.gz, moving_labels.nii.gz, the ICAs set to 0), and the two ICAs alone (fixed_ICA.nii.gz,
moving_ICA.nii.gz: the other label set "ica", shown and never ranked). The ROI boxes, the variant graphs and the 5
validation pairs without labels are left out. No patient is dropped: all 125 have both images and both label maps.
"""
import re
import shutil
import sys
import zipfile
from pathlib import Path

import nibabel
import numpy as np

NAMES = {("imagesTr", "mr"): "fixed_MRA", ("imagesTr", "ct"): "moving_CTA",
         ("cow_seg_labelsTr", "mr"): "fixed_cow", ("cow_seg_labelsTr", "ct"): "moving_cow"}
ICA = (4, 6)

source, out, wanted = sys.argv[1], Path(sys.argv[2]), set(sys.argv[3:])
if source.startswith("http"):
    from remotezip import RemoteZip
    archive = RemoteZip(source)
else:
    archive = zipfile.ZipFile(source)
for item in archive.namelist():
    match = re.fullmatch(r"TopCoW2024_Data_Release/(imagesTr|cow_seg_labelsTr)/topcow_(mr|ct)_(\d+)(_0000)?\.nii\.gz", item)
    case = match and f"topcow_{match[3]}"
    if not match or (wanted and case not in wanted):
        continue
    folder, name = out / case, NAMES[match[1], match[2]]
    folder.mkdir(parents=True, exist_ok=True)
    with archive.open(item) as stream, open(folder / f"{name}.nii.gz", "wb") as target:
        shutil.copyfileobj(stream, target, 1 << 24)
    if name.endswith("_cow"):
        cow = nibabel.load(folder / f"{name}.nii.gz")
        labels = np.asanyarray(cow.dataobj)
        ica = np.isin(labels, ICA)
        for kept, file in ((~ica, "labels"), (ica, "ICA")):  # the provider's header, only the values change
            nibabel.Nifti1Image(np.where(kept, labels, 0).astype(labels.dtype), cow.affine, cow.header).to_filename(folder / f"{name[:-4]}_{file}.nii.gz")
