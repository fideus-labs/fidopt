"""The development pairs are the task's training pairs, whose label maps are TotalSegmentator's (task total). This
renumbers them into the challenge's numbering, which the test pairs carry (totalsegmentator_ids.json): the lobes become
the lungs (3), the vertebrae and the ribs one label (4), the other structures the challenge scores keep their own id,
and every other structure becomes 0. The masks are made from the lobes at build time, so this runs after the build:

    fidopt build L2R_ThoraxCBCT --from <training set> --dev
    python renumber_development.py $FIDOPT_DEV/L2R_ThoraxCBCT ThoraxCBCT_0000_0001 ...

A map already renumbered (no id above the challenge's 15) is left as it is."""
import json
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

IDS = {int(k): v for k, v in json.loads((Path(__file__).with_name("totalsegmentator_ids.json")).read_text())["ids"].items()}

for case in sys.argv[2:]:
    for side in ("fixed", "moving"):
        path = Path(sys.argv[1]) / case / "truth" / f"{side}_labels.nii.gz"
        image = sitk.ReadImage(str(path))
        labels = sitk.GetArrayFromImage(image)
        if labels.max() <= 15:
            print(case, side, "already renumbered")
            continue
        table = np.zeros(int(labels.max()) + 1, dtype=np.uint16)
        for old, new in IDS.items():
            if old < len(table):
                table[old] = new
        out = sitk.GetImageFromArray(table[labels])
        out.CopyInformation(image)
        sitk.WriteImage(sitk.Cast(out, image.GetPixelID()), str(path), True)
        print(case, side, sorted(set(np.unique(table[labels]).tolist()) - {0}))
