"""AIMOS light-sheet: one folder a pair of mice, from the archive of Harvard Dataverse doi:10.7910/DVN/LL3C1R (version 1.1).

    python prepare.py FOLDER OUT      FOLDER holds the archive AIMOS_LSFM.tar.gz unpacked (378 MB, md5
                                      16ce14471ceed7e3af934f3e4670e5c1), served without an account at
                                      https://dataverse.harvard.edu/api/access/datafile/3796610

The archive holds mouse_1 to mouse_15, one whole-body light-sheet scan of one cleared mouse each, cropped from the head
to the hips: scan_native.nii.gz (the tissue's auto-fluorescence), scan_pi.nii.gz (propidium iodide, the cell nuclei,
the same scan at another wavelength), GT.nii.gz (the six organs drawn by hand, labels.txt: brain 1, heart 2, lung 3,
liver 4, kidney 5, spleen 6) and preview.png. A mouse's image is its native scan, its labels GT.nii.gz, both as stored;
the PI scan and the preview are not used.

The files give no voxel size (1 x 1 x 1, no unit). The spacing is set to 0.12 mm: the finest of the resolutions at
which the paper processes the light-sheet scans (its source data for Supplementary Fig. 1a: 120, 240, 480 and 960 µm a
voxel; dataset.json says why). Nothing else is changed: the values, the grid and its axes are the files'.

The mice are put in the order of sha256("2026:AIMOSLightSheet:<mouse>") and paired two by two in that order, the first
fixed; the fifteenth mouse is left out.
"""
import hashlib
import sys
from pathlib import Path

import SimpleITK as sitk

SPACING = (0.12, 0.12, 0.12)  # mm

source, out = Path(sys.argv[1]), Path(sys.argv[2])
mice = sorted((p.name for p in source.glob("mouse_*")), key=lambda m: hashlib.sha256(f"2026:AIMOSLightSheet:{m}".encode()).hexdigest())
assert len(mice) == 15, mice
for fixed, moving in zip(mice[::2], mice[1::2]):
    folder = out / f"{fixed}_{moving}"
    folder.mkdir(parents=True, exist_ok=True)
    for side, mouse in (("fixed", fixed), ("moving", moving)):
        for name, file in (("native", "scan_native.nii.gz"), ("labels", "GT.nii.gz")):
            image = sitk.ReadImage(str(source / mouse / file))
            image.SetSpacing(SPACING)
            sitk.WriteImage(image, str(folder / f"{side}_{name}.nii.gz"), True)
    print(folder.name, flush=True)
