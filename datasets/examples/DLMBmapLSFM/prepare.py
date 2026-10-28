"""D-LMBmap, Extended Data Fig. 9d (zenodo.org/records/8123585, CC BY 4.0): the one light-sheet brain and the Allen
atlas the figure pairs, with the landmarks it measures.

    python prepare.py OUT [--raw DIR]     one folder, OUT/figure9d

The four files are read from "Extended Data Figure Source Data.zip" of the record by HTTP range requests (115 MB of its
3.5 GB), or from DIR when it holds them already, and checked against source_checksums.json. Nothing is changed but:

- fixed.nii.gz, moving.nii.gz: the atlas and the brain as TIFF stacks of 528 x 456 x 320 voxels with no calibration,
  given the 25 micrometres of the atlas grid the paper resizes both to;
- fixed_points.txt, moving_points.txt: the Vaa3D markers (x, y, z, first index 1) less row 4, whose two points lie in
  opposite hemispheres (atlas y 324, brain y 130, mirror images across the midline y 227.5), as zero-based voxels.

Needs SimpleITK, numpy and requests.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fetch import open_zip

ZIP = "https://zenodo.org/api/records/8123585/files/Extended%20Data%20Figure%20Source%20Data.zip/content"
FOLDER = "Extended Data Figure Source Data/Extended Data Fig.9/"
DROPPED = 3  # row 4
SOURCES = json.loads((Path(__file__).parent / "source_checksums.json").read_text())

out = Path(sys.argv[1]) / "figure9d"
raw = Path(sys.argv[sys.argv.index("--raw") + 1]) if "--raw" in sys.argv else None
archive = None if raw else open_zip(ZIP)
out.mkdir(parents=True, exist_ok=True)
files = {}
for name, digest in SOURCES.items():
    files[name] = (raw / name).read_bytes() if raw else archive.read(FOLDER + name)
    assert hashlib.sha256(files[name]).hexdigest() == digest, f"{name} changed"
for side, source in (("fixed", "Allen atlas"), ("moving", "LSFM brain")):
    tiff = out / f"{side}.tiff"
    tiff.write_bytes(files[f"Extended Data Fig.9d-{source}.tiff"])
    image = sitk.ReadImage(str(tiff))
    tiff.unlink()
    assert image.GetSize() == (528, 456, 320)
    image.SetSpacing((25.0,) * 3)
    image.SetOrigin((0.0,) * 3)
    image.SetDirection(np.eye(3).ravel().tolist())
    sitk.WriteImage(image, str(out / f"{side}.nii.gz"), True)
    rows = [line.split(",")[:3] for line in files[f"Extended Data Fig.9d-{source} landmarks.marker"].decode().splitlines()
            if line.strip() and not line.startswith("#")]
    points = np.array(rows, float)
    assert points.shape == (18, 3)
    np.savetxt(out / f"{side}_points.txt", np.delete(points, DROPPED, axis=0) - 1, fmt="%.9g")
print(out)
