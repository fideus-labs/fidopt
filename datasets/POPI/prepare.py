"""POPI (CREATIS and the Léon Bérard Cancer Center, Lyon): one folder a patient, two phases of its 4D chest CT, from the
DIR validation data on the authors' web server, which needs no account.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases
    python prepare.py --labels OUT [CASE ...]   then their labels, by ../segment.py

The data is listed on github.com/open-vv/popi-model (dir_validation_data.md) and served from
www.creatis.insa-lyon.fr/~srit/POPI/MedPhys11/<patient>/: mhd/<phase>.mhd and .raw, a MetaImage of each of the ten
phases, and pts/<phase>.pts, the manual landmarks in mm. A case is one of the six patients, named as the server names
it (bh, bl, dx, gt, mm2, ng); the pool is these six. The fixed image is the end-exhale phase 50, the moving image the
end-inhale phase 00, each with its landmarks. Their six files are downloaded whole into RAW/<patient>/, checked against
the MD5 pinned below, and copied byte for byte into OUT/<patient>/: fixed_CT.mhd and moving_CT.mhd (each still naming
its 50.raw or 00.raw, copied beside it), fixed_landmarks.pts and moving_landmarks.pts. Each image is also written as
fixed_CT.nii.gz or moving_CT.nii.gz, its voxels and geometry unchanged, which the labels are made on: TotalSegmentator's
(task total, third line, through ../segment.py, its KonfAI app); the build takes the lung lobes for the masks. Needs
SimpleITK and requests.
"""
import json
import shutil
import sys
from pathlib import Path

import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import download_file

URL = "https://www.creatis.insa-lyon.fr/~srit/POPI/MedPhys11/"
PHASES = {"fixed": "50", "moving": "00"}
MD5 = {
    "bh/mhd/00.mhd": "9893fac71540c96ffeb26822e2a4afb5", "bh/mhd/00.raw": "bc341169636a6c580c7cd6ba892cb33e",
    "bh/mhd/50.mhd": "7746dfcf39a7b9afe0d1f4b4cb4052df", "bh/mhd/50.raw": "526be8d0e0d4bb87110189e9574b56a9",
    "bh/pts/00.pts": "8a282bdf93d3b606d9aec0310541e780", "bh/pts/50.pts": "b80ffb8ed935b0c9d25dada095f68b8e",
    "bl/mhd/00.mhd": "6c7263495712af6eead4ed3103d3712a", "bl/mhd/00.raw": "126c10a6ab933940e8f8749cea1a6c52",
    "bl/mhd/50.mhd": "1f3e0cba66430e457273cdf9cc352403", "bl/mhd/50.raw": "1e330740b6941458c14e7f4c667d3d57",
    "bl/pts/00.pts": "a3d5bca7af4416dd0215fde2261ef91b", "bl/pts/50.pts": "88d78a601ab9c47e916618b8b0aa34bf",
    "dx/mhd/00.mhd": "ac10ba415a21fb950552c80549ff907b", "dx/mhd/00.raw": "ac68b2820b8e6be283cc19fee3ed1450",
    "dx/mhd/50.mhd": "f2fb6970290c4f1281cb0d591df0185c", "dx/mhd/50.raw": "b88fef700a56cdc50812fdbae8d85ad6",
    "dx/pts/00.pts": "9a747ef41cad6a49357dbf8b3c9593ce", "dx/pts/50.pts": "709b4e01d2a0cf81ff38767973b9257f",
    "gt/mhd/00.mhd": "561d6c48902a0f2d44e5df2f70a1b7f1", "gt/mhd/00.raw": "3e9b11ef3619cee893cc2272b067d74a",
    "gt/mhd/50.mhd": "5b321e725bc2adf1abae2fbff082eca7", "gt/mhd/50.raw": "fca726e42bd605ec5bb8e2e51fba7e6a",
    "gt/pts/00.pts": "4a4878e5d6010a52292c24b88aad0ed2", "gt/pts/50.pts": "2db353cbfb22dce567518e25a9710351",
    "mm2/mhd/00.mhd": "4e08b55dd381e877d2d1da6ee27f8246", "mm2/mhd/00.raw": "e8933e2346b30eeb9a9d7d3d772ec87c",
    "mm2/mhd/50.mhd": "5c06c84cf6acde1d529524255d126372", "mm2/mhd/50.raw": "22c4faae517571faca0c9c5b52ba04e0",
    "mm2/pts/00.pts": "34b9e84506fb97aaca5604ddaf760d4c", "mm2/pts/50.pts": "0956d1b6578f4ba3d0f2e62310a91450",
    "ng/mhd/00.mhd": "d8208d4aeb5542d0b4d5559f9afaeb6a", "ng/mhd/00.raw": "a368032f3b2dd5a085588c784df3c13a",
    "ng/mhd/50.mhd": "943317c03ad1941e117bd6444fe9ea12", "ng/mhd/50.raw": "dc06e045052b5a79f9b5062cf7707add",
    "ng/pts/00.pts": "45bcfa46109d2674fbb0a72a7fca9d94", "ng/pts/50.pts": "2e6a756d3fbfa6311b8b7d1611a0e174",
}
PATIENTS = ["bh", "bl", "dx", "gt", "mm2", "ng"]

if __name__ == "__main__":
    if sys.argv[1] == "--labels":
        from segment import labels
        labels(Path(__file__).resolve().parent, "total", {"fixed": "fixed_CT.nii.gz", "moving": "moving_CT.nii.gz"})
        sys.exit()
    if sys.argv[1] == "--pool":
        for patient in PATIENTS:
            (Path(sys.argv[2]) / patient).mkdir(parents=True, exist_ok=True)
        sys.exit()
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    info = json.loads((Path(__file__).resolve().parent / "dataset.json").read_text())
    for patient in sys.argv[3:] or info["cases"] + info["development"]:
        if patient not in PATIENTS:
            raise SystemExit(f"not a POPI patient: {patient}")
        (out / patient).mkdir(parents=True, exist_ok=True)
        for side, phase in PHASES.items():
            for key, name in ((f"mhd/{phase}.mhd", f"{side}_CT.mhd"), (f"mhd/{phase}.raw", f"{phase}.raw"),
                              (f"pts/{phase}.pts", f"{side}_landmarks.pts")):
                path = download_file(raw / patient / key, f"{URL}{patient}/{key}", MD5[f"{patient}/{key}"])
                shutil.copyfile(path, out / patient / name)
            image = sitk.ReadImage(str(out / patient / f"{side}_CT.mhd"))
            sitk.WriteImage(image, str(out / patient / f"{side}_CT.nii.gz"), True)
        print(patient, flush=True)
