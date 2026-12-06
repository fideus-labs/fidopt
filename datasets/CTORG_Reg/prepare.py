"""CT-ORG (TCIA, doi.org/10.7937/tcia.2019.tt7f4v7o, CC BY 3.0): one folder a pair of patients.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The pool is the 46 pairs below, the ten test pairs and the 36 training pairs. RAW holds the collection's files
volume-N.nii.gz and labels-N.nii.gz of the pairs' scans at any depth, fetched by hand as ../CTORG/prepare.py says (an
IBM Aspera public link on the collection page, no account, one file a session). A pair <fixed>_<moving> is
two scans of two patients, each on its own grid: the scans are copied byte for byte; the label maps, which the
collection stores as 16-bit integers under a header scaling or as floats, are written as 8-bit integers on the same
grid, their values 0 to 6 unchanged (checked). Needs SimpleITK and numpy.

No scan of another dataset of the corpus is taken (the numbers are CT-ORG's; LiTS's and the decathlon's differ for
some: CT-ORG's 17, 18, 19, 21, 22 and 134 are liver_20, 21, 22, 17, 18 and 19):
- CTORG holds the test scans 0, 2, 6, 7, 8, 10, 12, 13, 15, 18 and the training scans 24, 25, 48, 63, 69, 75, 97, 99,
  114, 122;
- MSD_Liver holds the test scans 4, 11, 16 and the training scans 53, 58, 62, 68, 71, 72, 73, 81, 87, 88, 90, 94,
  100, 117, 119, 121, 130 (each has the slice count and the voxel size of the decathlon's liver_N of that number);
- 28 to 47 are the 20 scans of 3D-IRCADb-01, their geometry lost and under CC BY-NC-ND 4.0 (see ../CTORG/prepare.py).

Test pairs: the eight test scans left (1, 3, 5, 9, 14, 17, 19, 20), whose six labels were all drawn or corrected by
hand, are put in the order of sha256("2026:CTORG_Reg:case_<N>"); each is the fixed image of the next and the last of
the first (eight pairs), and the first two are the fixed images of the fifth and the sixth (ten pairs): every scan is
fixed in one or two pairs and moving in one or two.
Training pairs, for development: the 72 training scans left, in the same seeded order, paired two by two, each in
one pair only.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

CTORG = {0, 2, 6, 7, 8, 10, 12, 13, 15, 18, 24, 25, 48, 63, 69, 75, 97, 99, 114, 122}
MSD_LIVER = {4, 11, 16, 53, 58, 62, 68, 71, 72, 73, 81, 87, 88, 90, 94, 100, 117, 119, 121, 130}
IRCAD = set(range(28, 48))


def order(numbers) -> list[int]:
    return sorted(numbers, key=lambda n: hashlib.sha256(f"2026:CTORG_Reg:case_{n}".encode()).hexdigest())


def pairs() -> tuple[list, list]:
    """The test pairs and the training pairs, each (fixed, moving)."""
    test = order(set(range(21)) - CTORG - MSD_LIVER)
    train = order(set(range(21, 140)) - CTORG - MSD_LIVER - IRCAD)
    ring = [(a, test[(i + 1) % len(test)]) for i, a in enumerate(test)]
    return ring + [(test[0], test[4]), (test[1], test[5])], list(zip(train[::2], train[1::2]))


if __name__ == "__main__":
    test, train = pairs()
    pool = {f"case_{fixed}_case_{moving}": (fixed, moving) for fixed, moving in test + train}
    if sys.argv[1] == "--pool":
        for name in pool:
            (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
        raise SystemExit
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    info = json.loads((Path(__file__).parent / "dataset.json").read_text())
    files = {p.name: p for p in raw.rglob("*.nii.gz")}
    for case in sys.argv[3:] or info["cases"] + info["development"]:
        if case not in pool:
            raise SystemExit(f"{case}: not a pair of the pool (--pool)")
        fixed, moving = pool[case]
        wanted = {f"{side}_{role}.nii.gz": f"{kind}-{n}.nii.gz" for side, n in (("fixed", fixed), ("moving", moving))
                  for role, kind in (("img", "volume"), ("labels", "labels"))}
        if missing := sorted(set(wanted.values()) - files.keys()):
            raise SystemExit(f"{case}: RAW holds no {', '.join(missing)} (see the docstring)")
        folder = out / case
        folder.mkdir(parents=True, exist_ok=True)
        for name, source in wanted.items():
            if "labels" in name:
                labels = sitk.ReadImage(str(files[source]))
                values = np.unique(sitk.GetArrayViewFromImage(labels))
                if not set(values.tolist()) <= set(range(7)):
                    raise SystemExit(f"{source}: labels {values}")
                sitk.WriteImage(sitk.Cast(labels, sitk.sitkUInt8), str(folder / name), True)
            else:
                shutil.copyfile(files[source], folder / name)
        print(folder.name, flush=True)
