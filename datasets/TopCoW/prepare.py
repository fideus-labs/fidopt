"""TopCoW 2024: one folder a patient, from the training release (TopCoW2024_Data_Release.zip of
zenodo.org/records/15692630).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The archive (10.5 GB) is read by HTTP ranges at the URL source.json pins with its size: only the members of the cases
asked for are downloaded, nothing to RAW. A case is named topcow_<patient id>, as the release numbers its patients (001
to 090, 131 to 165). The pool is those 125 patients but the 20 TopBrain holds (IN_TOPBRAIN), listed from the archive's
members. source.json pins the size, CRC-32 and SHA-256 of each member of the descriptor's cases; a case drawn later
from the pool is checked by its CRC-32 alone. Uses nibabel and numpy, and requests.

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
# TopBrain's 20 patients, whose images are these: no image in two datasets
IN_TOPBRAIN = {"004", "005", "006", "007", "010", "011", "012", "013", "015", "016", "017", "018", "020", "021", "022",
               "023", "024", "025", "026", "027"}

pin = json.loads((Path(__file__).parent / "source.json").read_text())
archive = open_zip(pin["archive"]["url"])
if archive.fp.raw.size != pin["archive"]["size"]:
    raise OSError("The source archive size differs from the pinned release")
if sys.argv[1] == "--pool":
    for item in archive.namelist():
        match = re.fullmatch(MEMBER, item)
        if match and match[3] not in IN_TOPBRAIN:
            (Path(sys.argv[2]) / f"topcow_{match[3]}").mkdir(parents=True, exist_ok=True)
    sys.exit()
out = Path(sys.argv[2])
info = json.loads((Path(__file__).parent / "dataset.json").read_text())
wanted = set(sys.argv[3:] or info["cases"] + info["development"])
seen = set()
for item in archive.namelist():
    match = re.fullmatch(MEMBER, item)
    case = match and f"topcow_{match[3]}"
    if not match or match[3] in IN_TOPBRAIN or case not in wanted:
        continue
    expected, member = pin["members"].get(item), archive.getinfo(item)
    if expected and (member.file_size, member.CRC) != (expected["size"], expected["crc"]):
        raise OSError(f"{item}: source member metadata changed")
    folder, name = out / case, NAMES[match[1], match[2]]
    folder.mkdir(parents=True, exist_ok=True)
    with archive.open(item) as stream, open(folder / f"{name}.nii.gz", "wb") as target:
        shutil.copyfileobj(stream, target, 1 << 24)
    with open(folder / f"{name}.nii.gz", "rb") as copied:
        if expected and hashlib.file_digest(copied, "sha256").hexdigest() != expected["sha256"]:
            (folder / f"{name}.nii.gz").unlink()
            raise OSError(f"{item}: source bytes changed")
    seen.add(item)
    if name.endswith("_cow"):
        cow = nibabel.load(folder / f"{name}.nii.gz")
        labels = np.asanyarray(cow.dataobj)
        ica = np.isin(labels, ICA)
        for kept, file in ((~ica, "labels"), (ica, "ICA")):  # the provider's header, only the values change
            nibabel.Nifti1Image(np.where(kept, labels, 0).astype(labels.dtype), cow.affine, cow.header).to_filename(folder / f"{name[:-4]}_{file}.nii.gz")
pinned = {item for item in pin["members"] if (match := re.fullmatch(MEMBER, item)) and f"topcow_{match[3]}" in wanted}
if not pinned <= seen or len(seen) != 4 * len(wanted):
    raise OSError(f"Expected four source files per case; saw {len(seen)} for {len(wanted)} cases")
