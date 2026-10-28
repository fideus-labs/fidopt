"""HVSMR-2.0: one folder a scan, from the provider's cropped release (figshare item 25226366, cropped.zip,
462,255,997 bytes, md5 9bae3a69eaea7fdcdac253cd5dc324e2, https://ndownloader.figshare.com/files/44561792).

    python prepare.py CROPPED OUT      CROPPED is the unpacked cropped/ folder of cropped.zip, or any folder of its files

Each scan pat<n> gives pat<n>/image.nii.gz (pat<n>_cropped.nii.gz, the image cropped around the heart, not
normalised), pat<n>/labels.nii.gz (pat<n>_cropped_seg.nii.gz, the eight structures) and pat<n>/ignore.nii.gz
(pat<n>_cropped_seg_endpoints.nii.gz), copied byte for byte. The endpoints file is nonzero on the optional zones of
the vessels only, each voxel the label of the structure whose zone it is: it holds 3, 5, 6, 7 and 8 (left atrium,
aorta, pulmonary artery, venae cavae), never the ventricles or the right atrium, which have no optional zone; each
value lies at the ends of its own structure (the aorta's below its lowest slice, the superior vena cava's over its
top quarter, the pulmonary veins' inside the left atrium) and never on another structure's label, on its image's
grid. As it is, it is the region the provider's protocol takes out of both maps before scoring.

The zip holds the three files of all 60 scans, one scan a patient; none is dropped. The members of the cases drawn
can be read from the zip by HTTP ranges, without the whole archive.
"""
import re
import shutil
import sys
from pathlib import Path

NAMES = {"cropped": "image.nii.gz", "cropped_seg": "labels.nii.gz", "cropped_seg_endpoints": "ignore.nii.gz"}

source, out = Path(sys.argv[1]), Path(sys.argv[2])
for path in sorted(source.glob("pat*_cropped*.nii.gz")):
    match = re.fullmatch(r"(pat\d+)_(cropped(?:_seg(?:_endpoints)?)?)\.nii\.gz", path.name)
    if match:
        (out / match[1]).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, out / match[1] / NAMES[match[2]])
