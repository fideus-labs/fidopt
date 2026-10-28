"""TopCoW 2024: one folder a patient, from the training release (TopCoW2024_Data_Release.zip of
zenodo.org/records/15692630).

    python prepare.py TopCoW2024_Data_Release.zip OUT [CASE ...]

The archive (10.5 GB), or its pinned URL (https://zenodo.org/api/records/15692630/files/TopCoW2024_Data_Release.zip/content),
from which only the cases asked for are read (the 20 reserved cases by default). A case is named topcow_<patient id>, as the
release numbers its patients (001 to 090, 131 to 165). Uses nibabel, and requests for the URL.

The MRA is the fixed image, the CTA the moving one, copied as they are, and so is each image's label map of the
circle of Willis (fixed_cow.nii.gz, moving_cow.nii.gz). The two internal carotid arteries (labels 4 and 6) do not
cover the same length on the two images: the annotators followed the ICA through the skull base on the MRA, and only
from its last (C7) segment on the CTA. Each map is therefore split in two: the other eleven classes
(fixed_labels.nii.gz, moving_labels.nii.gz, the ICAs set to 0), and the two ICAs alone (fixed_ICA.nii.gz,
moving_ICA.nii.gz: the other label set "ica", shown and never ranked). The ROI boxes, the variant graphs and the 5
validation pairs without labels are left out. No patient is dropped: all 125 have both images and both label maps.
"""
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

import nibabel
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

NAMES = {("imagesTr", "mr"): "fixed_MRA", ("imagesTr", "ct"): "moving_CTA",
         ("cow_seg_labelsTr", "mr"): "fixed_cow", ("cow_seg_labelsTr", "ct"): "moving_cow"}
ICA = (4, 6)
MEMBER = r"TopCoW2024_Data_Release/(imagesTr|cow_seg_labelsTr)/topcow_(mr|ct)_(\d+)(_0000)?\.nii\.gz"

source, out = sys.argv[1], Path(sys.argv[2])
pin = json.loads((Path(__file__).parent / "source.json").read_text())
wanted = set(sys.argv[3:] or pin["cases"])
if not wanted <= set(pin["cases"]):
    raise SystemExit(f"Unpinned cases: {sorted(wanted - set(pin['cases']))}")
if source.startswith(("http://", "https://")) and source != pin["archive"]["url"]:
    raise SystemExit("The source URL is not the pinned Zenodo release")
archive = open_zip(source)
archive_size = archive.fp.raw.size if source.startswith(("http://", "https://")) else Path(source).stat().st_size
if archive_size != pin["archive"]["size"]:
    raise OSError("The source archive size differs from the pinned release")
seen = set()
for item in archive.namelist():
    match = re.fullmatch(MEMBER, item)
    case = match and f"topcow_{match[3]}"
    if not match or (wanted and case not in wanted):
        continue
    if item not in pin["members"]:
        raise OSError(f"{item}: no pinned source member")
    expected, member = pin["members"][item], archive.getinfo(item)
    if (member.file_size, member.CRC) != (expected["size"], expected["crc"]):
        raise OSError(f"{item}: source member metadata changed")
    folder, name = out / case, NAMES[match[1], match[2]]
    folder.mkdir(parents=True, exist_ok=True)
    with archive.open(item) as stream, open(folder / f"{name}.nii.gz", "wb") as target:
        shutil.copyfileobj(stream, target, 1 << 24)
    with open(folder / f"{name}.nii.gz", "rb") as copied:
        if hashlib.file_digest(copied, "sha256").hexdigest() != expected["sha256"]:
            (folder / f"{name}.nii.gz").unlink()
            raise OSError(f"{item}: source bytes changed")
    seen.add(item)
    if name.endswith("_cow"):
        cow = nibabel.load(folder / f"{name}.nii.gz")
        labels = np.asanyarray(cow.dataobj)
        ica = np.isin(labels, ICA)
        for kept, file in ((~ica, "labels"), (ica, "ICA")):  # the provider's header, only the values change
            nibabel.Nifti1Image(np.where(kept, labels, 0).astype(labels.dtype), cow.affine, cow.header).to_filename(folder / f"{name[:-4]}_{file}.nii.gz")
expected_names = {item for item in pin["members"] if (match := re.fullmatch(MEMBER, item))
                  and f"topcow_{match[3]}" in wanted}
if seen != expected_names or len(seen) != 4 * len(wanted):
    raise OSError(f"Expected four pinned source files per case; saw {len(seen)} for {len(wanted)} cases")
