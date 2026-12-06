"""LASC 2013 MRI: one folder a scan, from the challenge's zips on figshare (CC BY 4.0), one zip a scan: aNNN.zip of
the training set (doi.org/10.6084/m9.figshare.1492978), bNNN.zip of the test set (doi.org/10.6084/m9.figshare.1492989).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

A scan's zip (10 to 46 MB) is downloaded whole to RAW/<scan>.zip when it is not there, and checked against the MD5
figshare gives (FILES). The pool is the challenge's 30 scans but b005.

The test scan b005 is the training scan a006, voxel for voxel, under another reference: b005 is left out, so that no
image is in the corpus twice and no test case is a scan the challenge gave for training; a006 stands for it.

Each folder gets image.nii.gz, the image's voxels as delivered (float32), and labels.nii.gz, the reference as one
label (1): gt_binary of a training scan, the single-valued mask the participants were given; of a test scan the union
of the six labels of gt_noclip (the atrial body, the appendage, the four veins), as drawn, before the challenge clips it
at the mitral plane and 10 mm along each vein (gt_std).

The headers are wrong, and are corrected here. They say axial (an identity matrix, or the first two axes reversed
around a centred origin), but the volumes are sagittal: x runs from anterior to posterior, y from superior to inferior,
z towards the patient's right (the descending aorta lies beside the spine on the side of the first slices, the liver
on the side of the last, on each of the 20 scans of the corpus). Each image gets that direction and its origin at zero
(the files keep no scanner position), and each label map its image's geometry: the label map of b018 carries the other
kind of header than its image, on the same voxels.
"""
import json
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import download_file

SAGITTAL = (0, 0, -1, 1, 0, 0, 0, -1, 0)  # LPS direction cosines: x posterior, y inferior, z to the patient's right
LABELS = {"gt_binary": {0, 1}, "gt_noclip": {0, 36, 37, 76, 77, 78, 79}}  # body 36, appendage 37, veins 76 to 79
URL = "https://ndownloader.figshare.com/files/{}"
FILES = {"a001": (3376934, "c15ef0fc532bc5835ce650435a801223"), "a002": (3376937, "f05f58912ab9888712f5e09d8edbe05c"),
         "a003": (2188114, "252a17aa8fb6bf55a6020f732f3a821e"), "a004": (2188115, "da270d8d6de50e845615063f4296a773"),
         "a005": (2188116, "4df4d9d797d4042c1ac3d0eda394c75b"), "a006": (2188119, "18363c1dc7e2abcefa6ab569af46e605"),
         "a007": (2188124, "25b31be5929a39bb76a8adce7b454387"), "a008": (2188126, "90af7975f2f0ce9997c75e8c27685bf8"),
         "a009": (2188128, "4a5b6960dc76a395f2f8db95d2ec1434"), "a010": (2188132, "ab8b279041512723d7c2123335cf82d6"),
         "b001": (3376958, "6730dc978d07a7d8564bbf4903847b72"), "b002": (2188113, "4c73d807b8377f7579a0ae54674b048b"),
         "b003": (2188117, "9ecb716cde54b1e8040b36ad052b97b5"), "b004": (2188120, "87a4c41c228e4ef33370ce059a1774c6"),
         "b006": (2188133, "07e79521e23459aef25d7e834dc71d6a"), "b007": (2188135, "cf637d4589a85194cf38045c49329613"),
         "b008": (2188136, "8ade3760fb9e42b4608070fe664094c6"), "b009": (2188137, "9814f15c38c63ed5bddd40136ea5cb04"),
         "b010": (2188139, "7c5d4ec2f4e55da41d57d65112235bd5"), "b011": (2188138, "39dd8770ce20689a7b38e6ac61169b6a"),
         "b012": (2188140, "f86864c9ba0b12a3bf45be1a0eca5a3d"), "b013": (2188141, "69499376b4b364aaa64325d272c4cd8c"),
         "b014": (2188145, "c01fbbdd1c7e01899ad2f0835d622396"), "b015": (2188142, "c0f91e4dcd547dc92ee79003381ab771"),
         "b016": (2188143, "2908f509615bd5b9579129c620416736"), "b017": (2188146, "12640001d3893094ddc2bba3e20faf6d"),
         "b018": (2188144, "48391493bf16071fe0ee9ff9b30fa4ff"), "b019": (2188147, "50daeb71d50f34fe5acd7b4508b37a16"),
         "b020": (2188148, "35e99be960e2fc8b060c1e2b547afd12")}  # scan: (figshare file id, MD5); b005 is a006 again

if sys.argv[1] == "--pool":
    for case in FILES:
        (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
    sys.exit()

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads((Path(__file__).parent / "dataset.json").read_text())
for case in sys.argv[3:] or info["cases"] + info["development"]:
    if case not in FILES:
        raise SystemExit(f"{case}: not a scan of the pool (b005 is a006)")
    reference = "gt_binary" if case.startswith("a") else "gt_noclip"
    path = download_file(raw / f"{case}.zip", URL.format(FILES[case][0]), FILES[case][1])
    with zipfile.ZipFile(path) as archive, tempfile.TemporaryDirectory(dir=raw) as work:
        archive.extractall(work, [m for m in archive.namelist() if m.split(".")[0] in ("image", reference)])
        image, labels = sitk.ReadImage(f"{work}/image.mhd"), sitk.ReadImage(f"{work}/{reference}.mhd")
    assert image.GetSize() == labels.GetSize(), case
    assert set(np.unique(sitk.GetArrayViewFromImage(labels)).tolist()) <= LABELS[reference], case
    image.SetDirection(SAGITTAL)
    image.SetOrigin((0, 0, 0))
    labels = sitk.Cast(labels > 0, sitk.sitkUInt8)
    labels.CopyInformation(image)
    (out / case).mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(image, str(out / case / "image.nii.gz"), True)
    sitk.WriteImage(labels, str(out / case / "labels.nii.gz"), True)
    print(case, image.GetSize(), image.GetSpacing(), flush=True)
