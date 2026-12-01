"""STACOM 2011 cardiac motion: one folder a volunteer, from the challenge's archives
(https://www.cardiacatlas.org/motion-tracking-2011-challenge/: v<N>.zip a volunteer, and the ground truth cMac.zip).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The pool is the 15 volunteers, v1 to v16 without v3; the phantom is left out. The ground truth cMac.zip and the
volunteer's zip are downloaded whole to RAW, once, from the challenge page's links (its file server answers no range
request), and checked against the MD5 pinned in ARCHIVES. The fixed image is the first frame of the fused 3D tagged MR
sequence (NIFTI00.nii, end diastole), the moving image its end-systolic frame, as the challenge's readme numbers it
(3DTAG_es). Both are copied as they are.

The landmarks are the 12 that two observers tracked by hand, in the frame of those volumes (LMKS/VTK_COORDINATES, in
mm): the mean of the two observers, or observer 1 alone where the readme's table excludes observer 2's track.
Needs numpy and requests.
"""
import json
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import download_file

VOLUNTEERS = ["v1", "v2", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16"]
END_SYSTOLE = dict(zip(VOLUNTEERS, [10, 10, 10, 10, 10, 11, 10, 10, 10, 11, 10, 10, 11, 8, 9]))
EXCLUDED = {"v7": [2], "v10": [6, 10], "v11": [6], "v12": [6, 9], "v13": [6, 11]}  # observer 2's, numbered from 1
URL = "https://www.cardiacatlas.org/share/download.php?id={}&token={}&download"
#: archive -> the challenge page's link to it (file id, public token) and its MD5, read on 2026-11-10
ARCHIVES = {"cMac.zip": (116, "v16p2vUzFJeqOpTAoHaTswnvykG6gomm", "46745f73a86e7fc4da6940845e7e0b85"),
            "v1.zip": (118, "90lrFqyfrsJ3xPSntyL9wnMCL76NrhZW", "cc43254ed708bcd4fa6a104652adf7ab"),
            "v2.zip": (119, "dtuvGvKmCD1PdIMoc07qbIkCnQUXKbx5", "bdfe806c3929f1cfb2132e2da41a614a"),
            "v4.zip": (120, "NiH2rYuGBUPOSLTF0eSJp8PCwzIi0zpE", "070787734e6b56bbe7c470ea2f0023d8"),
            "v5.zip": (121, "a2XtYXJRBFclRPzP4gjj1lyzZVCwmVMT", "74eaa31e95c96b5dc1b3c17a4cb65a87"),
            "v6.zip": (122, "ri6AHNotYbdMQARBFQpS9FLbCS7IESV7", "4c26e24793fe88bcb2e963b01694caa6"),
            "v7.zip": (123, "4BCAmsaWlwouxndQvovP4cyH2t8xV3Qk", "7fc921c60e98e08e1f56bf197a94cde4"),
            "v8.zip": (124, "H4XCAlC7oXIuPCu8q2xOa3BDCjWFrghX", "501703cc29dc336ef94fadc13fe74ab0"),
            "v9.zip": (125, "2vojC7hH44ujHDSd6vBsA58otSWgMHQY", "399fc1c31d31f0eda5d3632cb4b271dd"),
            "v10.zip": (126, "Kf7V5f88LSKBf0aIOPgwRQl7rJtZRqzv", "fcd7af3766ce75a1c7d52962877a5ada"),
            "v11.zip": (127, "gYNSU1MdJm9rLYVK2JEJOok7nlgoqx63", "5aa2fa77ba73943b72fa54b28c1dd658"),
            "v12.zip": (128, "ZKcY42rDUsbnCGQsNDKphR0FPiSHb6uj", "882c17843caef3d605f678de36de828f"),
            "v13.zip": (129, "7Aob1ZlcXLpT7eKJFeHuJV4dZsJhbome", "69fa9cb76c03385269fbf5514cad54e8"),
            "v14.zip": (130, "IrXJQUVm15x4LiJ2pI0Wet8QuYGH725l", "3ed2afd5aced6df7b143b362c5595d71"),
            "v15.zip": (131, "yO5EojCxAYkSIBXb9Y0nryBb2Ux3UEWp", "6e0a2c0c69b66b6f1685c212e43d5ea8"),
            "v16.zip": (132, "VXUg7uGf1OSoUsUevmM7B4HUaFODypo2", "798e1ee58f2ac5e9efd381a89c9835fb")}

if sys.argv[1] == "--pool":
    for name in VOLUNTEERS:
        (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
    sys.exit()
raw, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads(Path(__file__).with_name("dataset.json").read_text())


def archive(name: str) -> Path:
    file, token, md5 = ARCHIVES[name]
    return download_file(raw / name, URL.format(file, token), md5)


truth = zipfile.ZipFile(archive("cMac.zip"))


def points(volunteer: str, observer: int, frame: int) -> np.ndarray:
    text = truth.read(f"cMAC/GT/3DTAG/{volunteer}/LMKS/VTK_COORDINATES/obs{observer}_groundTruth{frame:02d}.vtk")
    return np.array(text.decode().split("float", 1)[1].split(), float).reshape(12, 3)


for volunteer in sys.argv[3:] or info["cases"] + info["development"]:
    folder = out / volunteer
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive(f"{volunteer}.zip")) as images:
        for side, frame in (("fixed", 0), ("moving", END_SYSTOLE[volunteer])):
            with images.open(f"{volunteer}/3DTAG/NIFTI/NIFTI{frame:02d}.nii") as source, open(folder / f"{side}_MR.nii", "wb") as target:
                shutil.copyfileobj(source, target, 1 << 24)
            one, two = points(volunteer, 1, frame), points(volunteer, 2, frame)
            excluded = [k - 1 for k in EXCLUDED.get(volunteer, [])]
            two[excluded] = one[excluded]
            np.savetxt(folder / f"{side}_landmarks.txt", (one + two) / 2, fmt="%.6f")
