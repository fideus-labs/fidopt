"""NeuroPAL atlas: one folder a pair of worms, from the ten NWB files of DANDI 000715 (version 0.241009.1514).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The ten sub-*_ophys.nwb files (835 MB) are served by the DANDI API without an account: the version's asset list gives
the subjects, and so the pool, the five pairs; a file is downloaded whole to RAW when it is not there, and checked
against the SHA-256 DANDI gives for it.

Each file holds the head of one young-adult NeuroPAL worm: a five-channel volume (x, y, z, channel) and the centre and
name of each neuron found in it. A worm's image is its panneuronal channel, TagRFP-T, the white one of the file's
RGBW_channels, as stored; the file's voxel size, in micrometres, is written as the spacing, which every tool reads as
millimetres. A centre is the file's voxel index (from 0), after the neuron's name. Unnamed neurons are left out.

The worms are put in the order of sha256("2026:NeuroPAL:<subject>") and paired two by two in that order. The landmark
pairs of a pair are the neurons named in both worms, in one order.
"""
import hashlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import _session

API = "https://api.dandiarchive.org/api/dandisets/000715/versions/0.241009.1514/assets/"
session = _session()


def worm(path: Path) -> tuple[sitk.Image, dict[str, list[int]]]:
    with h5py.File(path, "r") as nwb:
        raw = nwb["acquisition/NeuroPALImageRaw"]
        image = sitk.GetImageFromArray(np.ascontiguousarray(raw["data"][..., int(raw["RGBW_channels"][3])].transpose(2, 1, 0)))
        image.SetSpacing(nwb["general/optophysiology/NeuroPALImVol/grid_spacing"][()].tolist())
        neurons = nwb["processing/NeuroPAL/NeuroPALSegmentation/NeuroPALNeurons"]
        assert (np.diff(neurons["voxel_mask_index"][()], prepend=0) == 1).all(), f"{path.name}: one voxel a neuron"
        letters, ends = neurons["ID_labels"].asstr()[()], neurons["ID_labels_index"][()]
        names = ["".join(letters[a:b]) for a, b in zip(np.r_[0, ends[:-1]], ends)]
        centres = {name: [int(v["x"]), int(v["y"]), int(v["z"])] for name, v in zip(names, neurons["voxel_mask"][()]) if name}
    assert len(centres) == sum(map(bool, names)), f"{path.name}: a name given twice"
    return image, centres


def nwb(subject: str) -> Path:
    """raw/<subject>_ophys.nwb, downloaded when it is not there and checked against DANDI's SHA-256."""
    path = raw / f"{subject}_ophys.nwb"
    if not path.exists():
        asset = session.get(API + assets[subject] + "/", timeout=300).json()
        reply = session.get(asset["contentUrl"][0], timeout=600)
        reply.raise_for_status()
        if hashlib.sha256(reply.content).hexdigest() != asset["digest"]["dandi:sha2-256"]:
            raise SystemExit(f"{path.name}: not the file DANDI gives")
        raw.mkdir(parents=True, exist_ok=True)
        path.write_bytes(reply.content)
    return path


reply = session.get(API, params={"page_size": 100}, timeout=300)
reply.raise_for_status()
assets = {asset["path"].split("/")[0]: asset["asset_id"] for asset in reply.json()["results"]}
assert len(assets) == 10, "not the ten worms: the version changed"
subjects = sorted(assets, key=lambda s: hashlib.sha256(f"2026:NeuroPAL:{s}".encode()).hexdigest())
pairs = {f"{fixed}_{moving}": (fixed, moving) for fixed, moving in zip(subjects[::2], subjects[1::2])}
if sys.argv[1] == "--pool":
    for pair in pairs:
        (Path(sys.argv[2]) / pair).mkdir(parents=True, exist_ok=True)
    sys.exit()
raw, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads(Path(__file__).with_name("dataset.json").read_text())
for pair in sys.argv[3:] or info["cases"] + info["development"]:
    fixed, moving = pairs[pair]
    folder = out / pair
    folder.mkdir(parents=True, exist_ok=True)
    worms = {side: worm(nwb(subject)) for side, subject in (("fixed", fixed), ("moving", moving))}
    shared = [name for name in worms["fixed"][1] if name in worms["moving"][1]]
    for side, (image, centres) in worms.items():
        sitk.WriteImage(image, str(folder / f"{side}_TagRFP-T.nii.gz"), True)
        (folder / f"{side}_neurons.csv").write_text("name,x,y,z\n" + "".join(f"{n},{','.join(map(str, centres[n]))}\n" for n in shared))
    print(folder.name, len(shared), flush=True)
