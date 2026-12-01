"""BraTS-Reg: one folder a patient, from the training archive of Zenodo record 14642405 (v1, CC BY-ND 4.0).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The archive (BraTSReg_Training_Data.zip, 3,722,386,869 bytes, md5 3a3026d6b8de4699b22e6edf0472bdd2) is read by HTTP
ranges: only the four members of a patient are downloaded, nothing to RAW, and zipfile checks each one's CRC. A patient
BraTSReg_<nnn> has a pre-operative scan (<nnn>_00_0000) and a follow-up (<nnn>_01_<days>), each with its expert
landmarks (Landmark,X,Y,Z). The follow-up is the fixed image, the pre-operative scan the moving one: their
contrast-enhanced T1 and landmarks are copied byte for byte, fixed_t1ce.nii.gz, moving_t1ce.nii.gz,
fixed_landmarks.csv and moving_landmarks.csv. The two scans come on one grid, as the challenge delivers them.
Needs requests.
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

URL = "https://zenodo.org/api/records/14642405/files/BraTSReg_Training_Data.zip/content"
SIZE = 3722386869
ROOT = "BraTSReg_Training_Data_v2"


def scans(names: list[str]) -> dict[str, dict[str, str]]:
    """{patient: {"fixed": member prefix, "moving": member prefix}} for every patient with both scans."""
    out = {}
    for name in names:
        match = re.fullmatch(rf"{ROOT}/(BraTSReg_\d+)/(\1_(\d\d)_\d+)_t1ce\.nii\.gz", name)
        if match:
            out.setdefault(match[1], {})["moving" if match[3] == "00" else "fixed"] = f"{ROOT}/{match[1]}/{match[2]}"
    return {patient: sides for patient, sides in out.items() if len(sides) == 2}


if __name__ == "__main__":
    with open_zip(URL) as archive:
        if archive.fp.raw.size != SIZE:
            raise SystemExit("the archive is not the one pinned")
        pool = scans(archive.namelist())
        if sys.argv[1] == "--pool":
            for patient in pool:
                (Path(sys.argv[2]) / patient).mkdir(parents=True, exist_ok=True)
            sys.exit()
        out = Path(sys.argv[2])
        info = json.loads(Path(__file__).with_name("dataset.json").read_text())
        for patient in sys.argv[3:] or info["cases"] + info["development"]:
            (out / patient).mkdir(parents=True, exist_ok=True)
            for side, prefix in pool[patient].items():
                for suffix, name in (("_t1ce.nii.gz", "t1ce.nii.gz"), ("_landmarks.csv", "landmarks.csv")):
                    (out / patient / f"{side}_{name}").write_bytes(archive.read(prefix + suffix))
            print(patient, flush=True)
