"""CTPelvic1K, CLINIC: one folder a CT, from the two archives of sub-dataset 6 on Zenodo (record 4588403):
CTPelvic1K_dataset6_data.tar.gz (the 103 CTs, 8.8 GB) and CTPelvic1K_dataset6_Anonymized_mask.tar.gz (their label
maps, 22 MB).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

A case is CLINIC_nnnn; the pool is the 103, CLINIC_0001 to CLINIC_0103, as the mask archive lists them. An archive
found in RAW under its own name is read there; otherwise it is read from its URL as a stream. A gzipped tar cannot be
read by ranges: the CT archive is read from its start until the last CT asked for is out, the whole of it for most
choices of cases, so download it once into RAW (its MD5 is 6b6121e3094cb97bc452db99dd1abf56) when the script is to run
more than once. Uses the standard library, and requests for the URLs.

OUT/CLINIC_nnnn receives CT.nii.gz (dataset6_CLINIC_nnnn_data.nii.gz) and labels.nii.gz
(dataset6_CLINIC_nnnn_mask_4label.nii.gz), both copied byte for byte: the label map is on its CT's grid and holds 1 the
sacrum, 2 and 3 the hip bones, 4 the lumbar spine. The descriptor names them; nothing is changed here.
"""
import json
import shutil
import sys
import tarfile
from pathlib import Path

URL = "https://zenodo.org/api/records/4588403/files/{}/content"
ARCHIVES = {"CTPelvic1K_dataset6_Anonymized_mask.tar.gz": ("_mask_4label.nii.gz", "labels.nii.gz"),
            "CTPelvic1K_dataset6_data.tar.gz": ("_data.nii.gz", "CT.nii.gz")}


def archive(raw: Path, name: str) -> tarfile.TarFile:
    if (raw / name).exists():
        return tarfile.open(raw / name, "r|gz")
    import requests
    reply = requests.get(URL.format(name), stream=True, timeout=600)
    reply.raise_for_status()
    return tarfile.open(fileobj=reply.raw, mode="r|gz")


if sys.argv[1] == "--pool":
    for n in range(1, 104):
        (Path(sys.argv[2]) / f"CLINIC_{n:04d}").mkdir(parents=True, exist_ok=True)
    sys.exit()
raw, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads((Path(__file__).parent / "dataset.json").read_text())
names = sys.argv[3:] or info["cases"] + info["development"]
for name, (suffix, target) in ARCHIVES.items():
    wanted = set(names)
    with archive(raw, name) as tar:
        for member in tar:
            file = Path(member.name).name  # dataset6_CLINIC_nnnn<suffix>
            case = file[len("dataset6_"):-len(suffix)]
            if not file.endswith(suffix) or case not in wanted:
                continue
            (out / case).mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as stream, open(out / case / target, "wb") as copy:
                shutil.copyfileobj(stream, copy, 1 << 24)
            print(case, target, flush=True)
            wanted.discard(case)
            if not wanted:
                break
    assert not wanted, f"{name}: no {sorted(wanted)}"
