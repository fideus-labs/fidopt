"""SynthStrip dataset (v1.5, CC BY 4.0, IXI images CC BY-SA 4.0): one folder a subject, one of its head MR images and
the brain mask drawn on it, from synthstrip_data_v1.5.tar (surfer.nmr.mgh.harvard.edu/docs/synthstrip/data/).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The tar (7,349,022,720 bytes, ETag "1b6093000-63b4e9addf974", SHA-256 c9f070c4...0aba in the deposit's SHA256 file)
is uncompressed: only the members asked for are read from it, by HTTP ranges (0.2 to 30 MB a case). It holds one
folder a scan, <subset>_<contrast>_<subject>, with image.nii.gz (the source dataset's image, unmodified) and
mask.nii.gz (the brain mask), for 622 scans of 221 subjects. Nothing is written to RAW.

A case is a subject of the FSM, ASL, QIN and Infant subsets, 151 subjects, and one of its scans: the first of its
scans in the order of sha256("2026:SynthStripMR:<subset>_<subject>:<contrast>"), so each subject is one case and the
contrasts mix. Left out: IXI's 50 subjects, whose images IXI_TransMorph and IXI_T2PD hold, and CERMEP-IDB-MRXFDG's
20, whose PET and CT the deposit does not hold (they need a request form). The automatic label maps of the adult
MPRAGE scans are not used.

- image.nii.gz: the member byte for byte;
- labels.nii.gz: the member mask.nii.gz byte for byte, 1 the brain, on the image's grid.

Needs requests.
"""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_tar

TAR = "https://surfer.nmr.mgh.harvard.edu/docs/synthstrip/data/synthstrip_data_v1.5.tar"
SIZE = 7349022720
SUBSETS = ("fsm", "asl", "qin", "infant")

archive = open_tar(TAR)
assert archive.fileobj.raw.size == SIZE, "the deposit changed"
archive.fileobj.raw.session.headers["If-Match"] = '"1b6093000-63b4e9addf974"'  # the tar pinned, or no tar (412)
members = {m.name: m for m in archive}
scans = {}  # (subset, subject): its scans
for name in members:
    parts = name.split("/")
    if len(parts) == 3 and parts[2] == "mask.nii.gz":
        subset, contrast, subject = parts[1].split("_", 2)
        scans.setdefault((subset, subject), []).append(contrast)
cases = {f"{subset}_{min(contrasts, key=lambda c: hashlib.sha256(f'2026:SynthStripMR:{subset}_{subject}:{c}'.encode()).hexdigest())}_{subject}"
         for (subset, subject), contrasts in scans.items() if subset in SUBSETS}
assert len(scans) == 221 and len(cases) == 151, "the deposit changed"

if sys.argv[1] == "--pool":
    for case in cases:
        (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
    sys.exit()

info = json.loads((Path(__file__).parent / "dataset.json").read_text())
out = Path(sys.argv[2])
for case in sys.argv[3:] or info["cases"] + info["development"]:
    folder = out / case
    folder.mkdir(parents=True, exist_ok=True)
    for source, target in (("image.nii.gz", "image.nii.gz"), ("mask.nii.gz", "labels.nii.gz")):
        (folder / target).write_bytes(archive.extractfile(members[f"synthstrip_data_v1.5/{case}/{source}"]).read())
    print(case, flush=True)
