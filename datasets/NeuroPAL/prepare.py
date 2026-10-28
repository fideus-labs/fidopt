"""NeuroPAL atlas: one folder a pair of worms, from the ten NWB files of DANDI 000715 (version 0.241009.1514).

    python prepare.py FOLDER OUT      FOLDER holds the ten sub-*_ophys.nwb files of dandiarchive.org/dandiset/000715,
                                      835 MB, served without an account: `dandi download DANDI:000715/0.241009.1514`,
                                      or each asset's download URL in api.dandiarchive.org/api/dandisets/000715/
                                      versions/0.241009.1514/assets/

Each file holds the head of one young-adult NeuroPAL worm: a five-channel volume (x, y, z, channel) and the centre and
name of each neuron found in it. A worm's image is its panneuronal channel, TagRFP-T, the white one of the file's
RGBW_channels, as stored; the file's voxel size, in micrometres, is written as the spacing, which every tool reads as
millimetres. A centre is the file's voxel index (from 0), after the neuron's name. Unnamed neurons are left out.

The worms are put in the order of sha256("2026:NeuroPAL:<subject>") and paired two by two in that order. The landmark
pairs of a pair are the neurons named in both worms, in one order.
"""
import hashlib
import sys
from pathlib import Path

import h5py
import numpy as np
import SimpleITK as sitk

source, out = Path(sys.argv[1]), Path(sys.argv[2])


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


subjects = sorted((p.name.split("_")[0] for p in source.glob("sub-*_ophys.nwb")),
                  key=lambda s: hashlib.sha256(f"2026:NeuroPAL:{s}".encode()).hexdigest())
for fixed, moving in zip(subjects[::2], subjects[1::2]):
    folder = out / f"{fixed}_{moving}"
    folder.mkdir(parents=True, exist_ok=True)
    worms = {side: worm(source / f"{subject}_ophys.nwb") for side, subject in (("fixed", fixed), ("moving", moving))}
    shared = [name for name in worms["fixed"][1] if name in worms["moving"][1]]
    for side, (image, centres) in worms.items():
        sitk.WriteImage(image, str(folder / f"{side}_TagRFP-T.nii.gz"), True)
        (folder / f"{side}_neurons.csv").write_text("name,x,y,z\n" + "".join(f"{n},{','.join(map(str, centres[n]))}\n" for n in shared))
    print(folder.name, len(shared), flush=True)
