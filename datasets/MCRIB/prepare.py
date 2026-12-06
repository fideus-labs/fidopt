"""M-CRIB: one folder a pair of neonates, from the atlas's OSF projects (CC BY 4.0).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

A subject's three files are downloaded from OSF, which needs no account, to RAW, each checked against the MD5 OSF gives
for version 1 of the file (FILES below): from osf.io/4vthr (M-CRIB 2.0), M-CRIB_P01_T2.nii.gz ... (folder "M-CRIB
preprocessed T2") and M-CRIB_2-0_P01_parc.nii.gz ... ("M-CRIB 2.0 parcellations"); from osf.io/mnwv9 (M-CRIB-WM),
M-CRIB-WM_P01_parc_smallrange.nii.gz ... ("M-CRIB-WM parcellations").

The pair is the T2 of two term neonates as the authors preprocessed it (bias corrected, skull-stripped, aligned on the
AC-PC line, resampled to 0.63 mm), each in its own space, with the manual M-CRIB 2.0 parcellation of each (94 regions,
FreeSurfer's numbering) and its manual M-CRIB-WM white matter parcellation (54 regions, numbered 94 to 147: the other
label set "wm", shown and never ranked). All three are on the image's grid. The images and the M-CRIB 2.0 labels are
copied as they are. The white matter labels are written as 8-bit; P01's file also holds 2 voxels of 192, the corpus
callosum of M-CRIB 2.0 in the other numbering, which are set to background.

The ten subjects are put in the order of sha256("2026:MCRIB:<subject>") and paired two by two in that order: five
pairs, each subject in one, the pool. A case is named after its pair, the fixed subject first (P05_P07).
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import download_file

FILES = {  # the OSF guid and MD5 of each file
    "M-CRIB_P01_T2.nii.gz": ("mpcrg", "39a7e3a136682dd2426c9ab7ed8411f5"),
    "M-CRIB_2-0_P01_parc.nii.gz": ("m59ug", "160b43b7cfc44a08230d8b5db3f97b91"),
    "M-CRIB-WM_P01_parc_smallrange.nii.gz": ("wmbkg", "f2658c62053ca1645f04edd89b306bc3"),
    "M-CRIB_P02_T2.nii.gz": ("a4g2p", "b5cf442319e7aa04b8b46c2b538a1764"),
    "M-CRIB_2-0_P02_parc.nii.gz": ("g94dv", "b7663d417378a9ffd03a0ed18742cb88"),
    "M-CRIB-WM_P02_parc_smallrange.nii.gz": ("shbdq", "bf05d286e0952b92c8e30ee28075e35f"),
    "M-CRIB_P03_T2.nii.gz": ("ue8sa", "b9b2da3b73018b91e2cfe6a434afe0be"),
    "M-CRIB_2-0_P03_parc.nii.gz": ("zbav3", "caa49d9521ad1d8448e8edc6f5258c5f"),
    "M-CRIB-WM_P03_parc_smallrange.nii.gz": ("96gnj", "6f03d3a9bf891e732a97d92f7b610fb0"),
    "M-CRIB_P04_T2.nii.gz": ("hf8qz", "9caba5e7cbb13879617ca26f42f2c4da"),
    "M-CRIB_2-0_P04_parc.nii.gz": ("pg8ch", "f0e362cd97462058ba5cf2da86828d18"),
    "M-CRIB-WM_P04_parc_smallrange.nii.gz": ("upkaz", "cc6669c4376d9b25a6171f955a397802"),
    "M-CRIB_P05_T2.nii.gz": ("frqxt", "eb2a7759cff9fc1a8130bbfb4127c646"),
    "M-CRIB_2-0_P05_parc.nii.gz": ("cqp4w", "94b2a0bee8220ef68e55d6b323ce3251"),
    "M-CRIB-WM_P05_parc_smallrange.nii.gz": ("cy8mr", "774e6f6356437da93f046bf16389d38f"),
    "M-CRIB_P06_T2.nii.gz": ("ge2f4", "a495d5dd30c84592a34102ccc0dfdee8"),
    "M-CRIB_2-0_P06_parc.nii.gz": ("2tw38", "33de096aaf7d15cdfb3084639ce53f72"),
    "M-CRIB-WM_P06_parc_smallrange.nii.gz": ("y5rxf", "49363274664be28b92b9f5363ef028a7"),
    "M-CRIB_P07_T2.nii.gz": ("f953u", "2583686bca7af2bb11e6ed2d74fa28fe"),
    "M-CRIB_2-0_P07_parc.nii.gz": ("rb3vc", "4ed72a727be01d5b7304a9e9575721db"),
    "M-CRIB-WM_P07_parc_smallrange.nii.gz": ("7gfcj", "edf9b51dccfe584e791ca035f0f16898"),
    "M-CRIB_P08_T2.nii.gz": ("ufjm2", "9961b1128567726734f65c0bcb16d63c"),
    "M-CRIB_2-0_P08_parc.nii.gz": ("f5wrd", "23c6f42ea1c1905dea9559d754d2029d"),
    "M-CRIB-WM_P08_parc_smallrange.nii.gz": ("gwdtb", "7909a2bb0832025c80e46d37dcf822a7"),
    "M-CRIB_P09_T2.nii.gz": ("f38et", "8e561bc36beb5c7d130291d6a29f0992"),
    "M-CRIB_2-0_P09_parc.nii.gz": ("kz49t", "a9163f755f563807e14669cc600cf846"),
    "M-CRIB-WM_P09_parc_smallrange.nii.gz": ("5ake2", "167a32b9938072c7a36a595cc6fdc749"),
    "M-CRIB_P10_T2.nii.gz": ("aunhe", "18c6597be0b65300592902602c88b296"),
    "M-CRIB_2-0_P10_parc.nii.gz": ("u5nqr", "a24261ddfc3c0d296151433ed857a478"),
    "M-CRIB-WM_P10_parc_smallrange.nii.gz": ("4zyqx", "528e3aece84131418d3ad93bde1e1152"),
}

subjects = sorted((f"P{i:02d}" for i in range(1, 11)), key=lambda s: hashlib.sha256(f"2026:MCRIB:{s}".encode()).hexdigest())
pairs = [f"{fixed}_{moving}" for fixed, moving in zip(subjects[::2], subjects[1::2])]
if sys.argv[1] == "--pool":
    for name in pairs:
        (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
    sys.exit()

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads(Path(__file__).with_name("dataset.json").read_text())


def fetch(name: str) -> Path:
    return download_file(raw / name, f"https://osf.io/download/{FILES[name][0]}/", FILES[name][1])


for name in sys.argv[3:] or info["cases"] + info["development"]:
    if name not in pairs:
        raise SystemExit(f"{name}: not a pair of the atlas (--pool)")
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    for side, subject in zip(("fixed", "moving"), name.split("_")):
        shutil.copyfile(fetch(f"M-CRIB_{subject}_T2.nii.gz"), folder / f"{side}_T2.nii.gz")
        shutil.copyfile(fetch(f"M-CRIB_2-0_{subject}_parc.nii.gz"), folder / f"{side}_labels.nii.gz")
        wm = sitk.ReadImage(str(fetch(f"M-CRIB-WM_{subject}_parc_smallrange.nii.gz")))
        sitk.WriteImage(sitk.Cast(sitk.Mask(wm, (wm >= 94) & (wm <= 147)), sitk.sitkUInt8), str(folder / f"{side}_wm.nii.gz"), True)
    print(name, flush=True)
