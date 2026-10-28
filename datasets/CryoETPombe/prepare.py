"""The DeePiCt tomograms of the CryoET Data Portal (deposition 10000, datasets 10000 and 10001): cryo-electron tomograms
of FIB-milled lamellae of S. pombe cells with their organelles segmented by hand, one folder a tomogram.

    python prepare.py --pool OUT              one empty folder a tomogram, for fidopt draw
    python prepare.py RAW OUT [CASE ...]      the cases named, by default all nineteen

The files come from https://files.cryoetdataportal.cziscience.com (no account), listed by the portal's GraphQL API
(https://graphql.cryoetdataportal.czscience.com/graphql); what is read is kept in RAW, about 0.3 GB a tomogram. A case
is <setting>_<run>: defocus_TS_026 is run TS_026 of dataset 10000 (defocus only), vpp_TS_0001 run TS_0001 of dataset
10001 (Volta phase plate). The deposition's twentieth tomogram, TS_0010 of dataset 10001, is not a case: its masks
are 928 voxels wide for a tomogram of 960, on no grid of the tomogram. For each case:

- image.nii.gz: the run's tomogram at level 1 of its OME-Zarr store, the provider's own reduction by two of the
  13.48 A reconstruction (voxels of 2.696 nm, float32 as stored), cut along z to the slab that is annotated: from the
  first to the last slice with more than 1% of its voxels labelled (the lamella; above and below it nothing is
  drawn). The full resolution holds 445 or 890 million voxels, more than a segmentation case of the corpus can (2^26).
- labels.nii.gz: the organelle masks of deposition 10000 for that run (the masks flagged ground truth; the portal's
  later depositions on these runs, network predictions of membranes and a consolidated copy, are not read), at their
  level 1, merged into one label map with the labels of STRUCTURES. Where two masks claim a voxel the later of
  STRUCTURES wins (the count is printed). The deposition's membrane mask (every bilayer, running through the
  organelles) is left out: it cannot share a map of one label a voxel with them. So is the one 'membrane-enclosed
  lumen' mask of the deposition (TS_0008), a class no other tomogram has, and a mask that holds a single voxel.

Both carry the voxel size in nanometres (written as if millimetres) and the slab's place in the tomogram as the origin;
the array axes z, y, x are the world axes. Nothing else is changed. Needs SimpleITK, numpy, numcodecs and requests.
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numcodecs
import numpy as np
import SimpleITK as sitk

API = "https://graphql.cryoetdataportal.czscience.com/graphql"
FILES = "https://files.cryoetdataportal.cziscience.com/"
DEPOSITION, LEVEL = 10000, "1"
RUNS = {"defocus": (10000, ["TS_026", "TS_027", "TS_028", "TS_029", "TS_030", "TS_034", "TS_037", "TS_041", "TS_043", "TS_045"]),
        "vpp": (10001, [f"TS_{n:04d}" for n in range(1, 10)])}
#: label -> (structure, the portal's object name); a later one wins a voxel two masks claim
STRUCTURES = {1: ("cytoplasm", "cytoplasm"), 2: ("nucleus", "nucleus"), 3: ("nuclear_envelope", "nuclear envelope"),
              4: ("vacuole", "vacuole"), 5: ("mitochondria", "mitochondrion"), 6: ("endoplasmic_reticulum", "endoplasmic reticulum"),
              7: ("golgi", "Golgi apparatus"), 8: ("multivesicular_body", "multivesicular body"),
              9: ("lipid_droplet", "lipid droplet"), 10: ("vesicle", "vesicle"), 11: ("microtubule", "microtubule")}
QUERY = """{ runs(where: {name: {_eq: "%s"}, datasetId: {_eq: %d}}) {
  tomogramVoxelSpacings { edges { node { tomograms { edges { node { httpsMrcFile } } } } } }
  annotations(where: {depositionId: {_eq: %d}}) { edges { node { objectName annotationMethod groundTruthStatus
    annotationShapes { edges { node { shapeType annotationFiles { edges { node { format httpsPath } } } } } } } } } } }"""


def stored(raw: Path, url: str) -> bytes | None:
    """The file at ``url``, kept in ``raw``; None when the store has none (a chunk that holds only zeros)."""
    import requests
    path = raw / url.removeprefix(FILES)
    if not path.exists():
        reply = requests.get(url, timeout=300)
        if reply.status_code in (403, 404):
            return None
        reply.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(reply.content)
    return path.read_bytes()


def level(raw: Path, store: str) -> tuple[np.ndarray, list[float]]:
    """Level LEVEL of the OME-Zarr store at ``store`` (Zarr v2), and its voxel size along z, y, x in angstroms."""
    scales = {d["path"]: d["coordinateTransformations"][0]["scale"] for d in json.loads(stored(raw, f"{store}/.zattrs"))["multiscales"][0]["datasets"]}
    meta = json.loads(stored(raw, f"{store}/{LEVEL}/.zarray"))
    chunk, shape, codec = meta["chunks"], meta["shape"], numcodecs.get_codec(meta["compressor"])
    values = np.zeros(shape, meta["dtype"])

    def one(index: tuple) -> None:
        block = stored(raw, f"{store}/{LEVEL}/" + meta.get("dimension_separator", ".").join(map(str, index)))
        if block is not None:
            where = tuple(slice(i * c, min((i + 1) * c, n)) for i, c, n in zip(index, chunk, shape))
            values[where] = np.frombuffer(codec.decode(block), meta["dtype"]).reshape(chunk)[tuple(slice(0, w.stop - w.start) for w in where)]

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(one, product(*[range(-(-n // c)) for n, c in zip(shape, chunk)])))
    return values, scales[LEVEL]


def main() -> None:
    cases = [f"{setting}_{run}" for setting, (_, runs) in RUNS.items() for run in runs]
    if sys.argv[1] == "--pool":
        for case in cases:
            (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
        return
    import requests
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    for case in sys.argv[3:] or cases:
        setting, run = case.split("_", 1)
        listing = raw / f"{case}.json"
        if not listing.exists():
            reply = requests.post(API, json={"query": QUERY % (run, RUNS[setting][0], DEPOSITION)}, timeout=300)
            reply.raise_for_status()
            listing.parent.mkdir(parents=True, exist_ok=True)
            listing.write_text(json.dumps(reply.json()["data"]["runs"]))
        (found,) = json.loads(listing.read_text())
        (spacing,) = found["tomogramVoxelSpacings"]["edges"]
        (tomogram,) = spacing["node"]["tomograms"]["edges"]
        image, scale = level(raw, tomogram["node"]["httpsMrcFile"].removesuffix(".mrc") + ".zarr")
        masks = {}
        for annotation in (edge["node"] for edge in found["annotations"]["edges"]):
            for shape in (edge["node"] for edge in annotation["annotationShapes"]["edges"]):
                if shape["shapeType"] == "SegmentationMask":
                    assert annotation["groundTruthStatus"] and annotation["objectName"] not in masks, case
                    (store,) = [f["node"]["httpsPath"] for f in shape["annotationFiles"]["edges"] if f["node"]["format"] == "zarr"]
                    masks[annotation["objectName"]] = level(raw, store)[0] > 0
        assert set(masks) <= {name for _, name in STRUCTURES.values()} | {"membrane", "membrane-enclosed lumen"}, f"{case}: {sorted(masks)}"
        labels, twice = np.zeros(image.shape, np.uint8), 0
        for label, (_, name) in STRUCTURES.items():
            if name in masks and masks[name].sum() > 1:  # a mask of one voxel (the Golgi of vpp_TS_0004 and 0005) is no structure
                assert masks[name].shape == image.shape, f"{case}: {name} is not on the tomogram's grid"
                twice += int((labels[masks[name]] > 0).sum())
                labels[masks[name]] = label
        slab = np.flatnonzero((labels > 0).mean((1, 2)) > 0.01)
        low, high = int(slab[0]), int(slab[-1]) + 1
        assert high - low >= 7 and np.isfinite(image).all(), case
        folder = out / case
        folder.mkdir(parents=True, exist_ok=True)
        for values, file in ((image, "image"), (labels, "labels")):
            volume = sitk.GetImageFromArray(values[low:high])  # z, y, x -> x, y, z
            volume.SetSpacing([s / 10 for s in scale[::-1]])  # angstroms to nanometres
            volume.SetOrigin([0, 0, low * scale[0] / 10])
            sitk.WriteImage(volume, str(folder / f"{file}.nii.gz"), True)
        counts = np.bincount(labels[low:high].ravel(), minlength=12)
        print(case, image.shape, f"z {low} to {high};", ", ".join(f"{STRUCTURES[i][0]} {counts[i] / labels[low:high].size:.1%}" for i in STRUCTURES if counts[i]),
              f"; {twice / max(1, (labels > 0).sum()):.1%} of the labelled voxels claimed twice", flush=True)


if __name__ == "__main__":
    main()
