"""Light My Cells (BioImage Archive S-BIAD1047, the database of the ISBI 2024 challenge): one folder a cell sample, one
field of it in 2D: the transmitted-light image (bright field, phase contrast or DIC) at the plane where the nucleus stain
is in focus (the source) and that nucleus fluorescence image (the target), taken on one microscope with one camera.

    python prepare.py --pin                   writes source.json from the deposit's file lists and file headers
    python prepare.py --pool OUT              one empty folder a sample, for fidopt draw
    python prepare.py RAW OUT [CASE ...]      the cases named, by default the descriptor's test and development cases

A case is one Biosample of the deposit, a cell culture that several of its 30 studies may image with other objectives
or modalities (SAMPLES). Its field is the acquisition set source.json pins: among the sample's sets that hold a Nucleus
image, in the order of sha256("2026:LightMyCells_Nucleus_Syn:<case>:image_<n>"), the first whose transmitted-light
stack holds the plane the nucleus image was taken at (the OME Plane's TheZ, an index into that stack) on the same grid,
with the stage positions, where the files give them, within 0.05 µm in z and 0.5 µm in x and y. The two files are read
whole, checked against the ETags pinned (If-Match: the server refuses a file that changed), kept in RAW under their
path in the deposit and read from there next time. For each case:

- transmitted.nii.gz: the transmitted-light plane as delivered, uint16.
- nucleus.nii.gz: the nucleus image as the challenge's evaluation scales it (metrics.py, percentile_normalization): its
  2nd percentile to 0 and its 99.8th to 1, float32, not clipped.
- mask.nii.gz: the whole field, as the challenge scores it.

The pixel size is the OME-XML's PhysicalSizeX and PhysicalSizeY, in micrometres written as if millimetres. Needs
SimpleITK, numpy, requests and tifffile.
"""
import hashlib
import json
import math
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fetch

DEPOSIT = "https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/047/S-BIAD1047/Files/"
OME = "{http://www.openmicroscopy.org/Schemas/OME/2016-06}"
NAME = re.compile(r"Images/Study_\d+/image_(\d+)_(BF|PC|DIC|Nucleus|Mitochondria|Tubulin|Actin)(?:_z(\d+))?\.ome\.tiff")
#: case -> the deposit's studies of that Biosample (S-BIAD1047.json, each Study Component's association). U2OS IGH
#: (29, 30) joins U2OS H2B GFP (19, 21, 23): one facility, one description of the cells, one specimen named
#: "st21_29_30". HeLa Schaffner (16) has no nucleus image.
SAMPLES = {
    "u2os": [1], "fibroblast_crsa": [2], "myoblast_genethon": [3], "hela_roussy": [4], "human_muscle_amu": [5, 6],
    "human_intestine_amu": [7], "human_liver_carcinoma": [8, 14, 15], "urinary_bladder_carcinoma": [9, 10, 13],
    "human_prostate_cancer": [11, 12], "hela_vienna": [17], "cocker": [18, 20, 22, 24],
    "u2os_h2b_gfp": [19, 21, 23, 29, 30], "hela_igh": [25, 26, 27], "scan_hela_h2b_gfp": [28],
}
TOLERANCE = (0.5, 0.5, 0.05)  # µm, stage x, y, z
here = Path(__file__).parent
SOURCE = here / "source.json"


def plane(xml: str | bytes) -> dict:
    """What pairs two files: their grid, the plane's index in its stack and the stage position (None when not given)."""
    root = ET.fromstring(xml)
    pixels, at = root.find(f".//{OME}Pixels"), root.find(f".//{OME}Plane")
    return {"size": (int(pixels.get("SizeX")), int(pixels.get("SizeY"))),
            "spacing": (float(pixels.get("PhysicalSizeX")), float(pixels.get("PhysicalSizeY"))), "z": int(at.get("TheZ")),
            "position": [None if at.get(k) is None else float(at.get(k)) for k in ("PositionX", "PositionY", "PositionZ")]}


def paired(a: dict, b: dict) -> bool:
    return (a["size"] == b["size"] and all(math.isclose(x, y, rel_tol=1e-6) for x, y in zip(a["spacing"], b["spacing"]))
            and a["z"] == b["z"] and all(x is None or y is None or abs(x - y) <= t for x, y, t in zip(a["position"], b["position"], TOLERANCE)))


def header(session, path: str) -> tuple[dict, str]:
    """A file's plane, from the OME-XML in its first 16 KB, and its ETag."""
    reply = session.get(DEPOSIT + path, headers={"Range": "bytes=0-16383"}, timeout=300)
    reply.raise_for_status()
    data = reply.content
    return plane(data[data.find(b"<OME"):data.find(b"</OME>") + 6]), reply.headers["ETag"]


def pin() -> None:
    session, pinned = fetch._session(), {}
    for case, studies in SAMPLES.items():
        sets = {}
        for study in studies:
            for item in session.get(f"{DEPOSIT}FileList/Study_{study}.json", timeout=300).json():
                n, kind, z = NAME.fullmatch(item["path"]).groups()
                entry = sets.setdefault(n, {"study": study, "planes": {}})
                if z is None:
                    entry[kind] = item["path"]
                else:
                    entry["planes"][int(z)], entry["modality"] = item["path"], kind
        order = sorted((n for n in sets if "Nucleus" in sets[n]), key=lambda n: hashlib.sha256(f"2026:{here.name}:{case}:image_{n}".encode()).hexdigest())
        for n in order:
            entry = sets[n]
            target, target_etag = header(session, entry["Nucleus"])
            if target["z"] not in entry["planes"]:
                print(case, f"image_{n}: no transmitted-light plane {target['z']}", flush=True)
                continue
            image, image_etag = header(session, entry["planes"][target["z"]])
            if not paired(image, target):
                print(case, f"image_{n}: not paired", image, target, flush=True)
                continue
            pinned[case] = {"study": entry["study"], "set": int(n), "modality": entry["modality"], "image": entry["planes"][target["z"]],
                            "image_etag": image_etag, "target": entry["Nucleus"], "target_etag": target_etag}
            print(case, pinned[case], flush=True)
            break
    SOURCE.write_text(json.dumps(pinned, indent=1) + "\n")


def read(raw: Path, path: str, etag: str) -> tuple[np.ndarray, dict]:
    file = raw / path
    if not file.exists():
        reply = fetch._session().get(DEPOSIT + path, headers={"If-Match": etag}, timeout=600)
        reply.raise_for_status()  # 412: not the file pinned
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(reply.content)
    with tifffile.TiffFile(file) as tif:
        return tif.asarray(), plane(tif.ome_metadata)


def main() -> None:
    if sys.argv[1] == "--pin":
        return pin()
    source = json.loads(SOURCE.read_text())
    if sys.argv[1] == "--pool":
        for case in source:
            (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
        return
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    info = json.loads((here / "dataset.json").read_text())
    for case in sys.argv[3:] or info["cases"] + info["development"]:
        pin_ = source[case]
        (light, a), (nucleus, b) = (read(raw, pin_[key], pin_[f"{key}_etag"]) for key in ("image", "target"))
        assert light.ndim == 2 and light.shape == nucleus.shape == a["size"][::-1] and light.dtype == nucleus.dtype == np.uint16 and paired(a, b), case
        low, high = np.percentile(nucleus, (2, 99.8))
        folder = out / case
        folder.mkdir(parents=True, exist_ok=True)
        for values, name in ((light, "transmitted"), (((nucleus - low) / (high - low)).astype(np.float32), "nucleus"), (np.ones(light.shape, np.uint8), "mask")):
            image = sitk.GetImageFromArray(values)
            image.SetSpacing(a["spacing"])
            sitk.WriteImage(image, str(folder / f"{name}.nii.gz"), True)
        print(case, pin_["modality"], light.shape, f"{a['spacing'][0]:.4f} µm;", f"nucleus 2nd and 99.8th percentiles {low:.0f}, {high:.0f}", flush=True)


if __name__ == "__main__":
    main()
