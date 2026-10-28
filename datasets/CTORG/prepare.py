"""CT-ORG (TCIA, doi.org/10.7937/tcia.2019.tt7f4v7o, CC BY 3.0): one folder a case.

    python prepare.py RAW OUT [N ...]

RAW holds the collection's files volume-N.nii.gz and labels-N.nii.gz, N from 0 to 139, at any depth: "Download" on
the collection page is an IBM Aspera public link, no account, which Aspera Connect or IBM's free ascp fetches, one file
a session (CT-ORG/OrganSegmentations/<file> in the package). The case case_N is the scan volume-N.nii.gz and its label
map labels-N.nii.gz, copied byte for byte as OUT/case_N/image.nii.gz and labels.nii.gz: the cases whose numbers are
given, or all those RAW holds. The package's CT-ORG.sums is not checked: of the 40 files the corpus took, it gives
other md5s than the package delivers for volume-10, -15, -48 and -63 and labels-24 and -69, each a valid gzip that two
downloads gave alike; the corpus's checksums record the files as built.

The provider's test scans are 0 to 20, its training scans 21 to 139 (its README). Left out: 28 to 47, the 20 scans of
3D-IRCADb-01 (IRCAD, Strasbourg) as LiTS took them in. Their slice counts are those of IRCAD's patients 1 to 20 in
order (129, 172, 200, 91, 139, ... 74, 124, 225), but their headers give 1 mm in every direction where IRCAD's page
gives pixels of 0.56 to 0.87 mm and slices 1 to 4 mm apart: the scanner's geometry is lost. IRCAD's page also puts
them under CC BY-NC-ND 4.0.
"""
import shutil
import sys
from pathlib import Path

LEFT_OUT = set(range(28, 48))

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
files = {p.name: p for p in raw.rglob("*.nii.gz")}
numbers = [int(n) for n in sys.argv[3:]] or sorted({int(name[7:-7]) for name in files if name.startswith("volume-")} - LEFT_OUT)
if set(numbers) & LEFT_OUT:
    raise SystemExit(f"left out (see the docstring): {sorted(set(numbers) & LEFT_OUT)}")
for n in numbers:
    (out / f"case_{n}").mkdir(parents=True, exist_ok=True)
    for name, copy in ((f"volume-{n}.nii.gz", "image.nii.gz"), (f"labels-{n}.nii.gz", "labels.nii.gz")):
        shutil.copyfile(files[name], out / f"case_{n}" / copy)
    print(f"case_{n}", flush=True)
