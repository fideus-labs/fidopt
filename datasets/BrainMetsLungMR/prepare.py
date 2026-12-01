"""Brain-Mets-Lung-MRI-Path-Segs: one folder a resection, from TCIA (doi.org/10.7937/k0sm-y874).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

RAW holds the package's files <resection>_t1ce_img.nii.gz and <resection>_core_seg.nii.gz, at any depth: "Download" on
the collection page (row "Rad Images and Segmentations", 622 MB, CC BY 4.0) is an IBM Aspera faspex public link, no
account, which Aspera Connect, IBM's free ascp or IBM's aspera-cli receives whole or one file at a time (ascli faspex5
packages receive 1048 --url=<the link> <paths> --to-folder=RAW; the files sit under
Brain-Mets-Lung-MRI-Path-Segs/<patient>/). The package carries no checksum file: MD5 below pins the two files of every
resection read, as they were on 2026-10-22. TCIA's NBIA API does not hold this collection. A resection is named by its
accession, the first column of the clinical spreadsheet.

--pool lists the resections of MD5, the pool the descriptor explains: those of the clinical spreadsheet
(Clinical_Data, version 2 of 2025-11-13) with one brain metastasis at diagnosis, resected at the age of diagnosis or a
year later, of a patient with one resection and with a post-contrast T1; less YG_JCGGWVPZ3S0Z, whose brain extraction
blanked a quarter of its mask, and the seven whose patient may be a BrainMetsMR case (dataset.json, draw.held_out).

OUT/<resection> receives image.nii.gz, the post-contrast T1 copied byte for byte; labels.nii.gz, its core segmentation
as 0 and 1 in 8 bits under the image's header (the masks are 16-bit, their headers a rounding away from their image's;
the script checks that they lie on its grid to a thousandth of a millimetre); and ignore.nii.gz, 1
farther than MARGIN_MM from the drawn lesion, measured in millimetres on the image's grid: only the resected lesion is
drawn, so the scorer looks no further. The FLAIR and its whole-tumour mask are on another grid and are not read.

Needs SimpleITK and numpy.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

MARGIN_MM = 20.0  # the radius of the median drawn lesion (30 ml)
MD5 = {  # resection: (t1ce_img, core_seg)
    "YG_2VWCV5YWB078": ("0d1e11160791f002c7464957425aa7b4", "cb605a297a27683ca238d855aa1f5598"),
    "YG_3OAF908JG3XG": ("9edf43d8a6d6b3c51aaf4b01331c4a6a", "84376b4a16197061ffd30d400265fa28"),
    "YG_3YJ63A56N6VQ": ("3b25ca5448360c652a9a1099f144bfa8", "01824ddc8bc81b260f636fe9ee49d27d"),
    "YG_62XGKPMBQUTH": ("22d07ff06a871c0f0bd06c9d95da3edc", "62fd510c497effe2728172c25b2145fb"),
    "YG_748ADE23A96L": ("52d87186011853b24779354a14eb9009", "43c69aa2668b0114ca31129474b7fea5"),
    "YG_DAG9VMDZP5V1": ("1447cebc95138cb35774b41ffba3baba", "768a821e3663cef1f3b51209a0ebed71"),
    "YG_EZWYLLB6BKIS": ("01c3ddf19fb97722ed1ac7c79d84a9c7", "66c208daf4e8752220fd33ba52c63a66"),
    "YG_F2VHX1DGAYIC": ("324556640ac6abd040bbf8a315112d57", "c6b980cb12ce1fa3a4fdd2a6fcbe9f90"),
    "YG_FBCLQ9J1UEZY": ("3bcaba5a1920d3573d6af4420fff5a00", "eb52f1334543265694d737ac074e27cd"),
    "YG_FIUSCJCISOT2": ("123a7f6b2c39d5eeec5959e194492d0a", "13aa687efbd6b8d2a24b1e5397fa1150"),
    "YG_FLTKHZ9CCQVP": ("6364774ee603d014d7959f64e660555b", "a20d4370e9e2ad44619b98484d498b59"),
    "YG_GK99VZLND6JR": ("aa37e01c0484aeb9e7d592b936c7f293", "4d7f470b1e70808f3c08917c4db75d30"),
    "YG_HUD40BU36H9E": ("3e524fc6cab41d9715a901d86e1d59ce", "040061d39a5b58f7653879419d62f5f8"),
    "YG_JEBDFNTNS3Z1": ("2d214b1e768023e1706ef7548fdc91cc", "5f10901b6168ff3e14d42e6227ffc8ec"),
    "YG_OKZMVD17QKZS": ("1ca073e42e0d81cf91c62fa6329ecd93", "c67c8654b9473439da2e9ffd6c9fe77e"),
    "YG_PJ6VL4EIAVKN": ("398036c43f03ef0933d5e9e15a98fefc", "1218326d47846624fbdb8ffb27633be4"),
    "YG_Q70O5ZGBYWBC": ("3f194215711868c482c602f6559379bf", "48ae8b77262c0bc6932c0f16a84f0d59"),
    "YG_S77I03P4O3LA": ("79d0cf424ac69521e699ada619a635cb", "abddbe9b217ae507a54ab810581d57ff"),
    "YG_S98GUOYZYFJD": ("ae3540137a260f393200a62c8d44958c", "0a44716a80fd67bd9aa3f97b890f227c"),
    "YG_TB3261RS6ME1": ("7ff5f7b9291e5fe74a07ea95f03caf2d", "96399a1e16dac5a564cdecbed5140787"),
    "YG_VNUGR99FHDRB": ("04568096983c3d407903a16584caeeb4", "a618c8321c2b6c125899999aaed7d8c2"),
    "YG_XKGYFGZHUMTO": ("3056f9fd42d4699a815b700059784a87", "7c2ece1c945d3b9807daef0d5377424b"),
    "YG_XY6SP25JK2UJ": ("71048a28fde7465f1eb5fed77022eeca", "8a889b3550fab4ed575d48eee3c650fa"),
}

if sys.argv[1] == "--pool":
    for case in MD5:
        (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
    sys.exit()

info = json.loads(Path(__file__).with_name("dataset.json").read_text())
raw, out = Path(sys.argv[1]), Path(sys.argv[2])
files = {p.name: p for p in raw.rglob("YG_*.nii.gz")}
for case in sys.argv[3:] or info["cases"] + info["development"]:
    if case not in MD5:
        raise SystemExit(f"{case}: not a resection of the pool (--pool, see the docstring)")
    names = [f"{case}_{kind}.nii.gz" for kind in ("t1ce_img", "core_seg")]
    if missing := [n for n in names if n not in files]:
        raise SystemExit(f"{case}: put {', '.join(missing)}, from the Aspera package (see the docstring), in RAW")
    source, seg = (files[n] for n in names)
    for path, md5 in zip((source, seg), MD5[case]):
        assert hashlib.md5(path.read_bytes()).hexdigest() == md5, f"{path.name}: not the file of 2026-10-22"
    image, mask = sitk.ReadImage(str(source)), sitk.ReadImage(str(seg))
    assert image.GetSize() == mask.GetSize(), f"{case}: the mask has not its image's size"
    for a, b in ((image.GetSpacing(), mask.GetSpacing()), (image.GetOrigin(), mask.GetOrigin()), (image.GetDirection(), mask.GetDirection())):
        assert np.allclose(a, b, atol=1e-3), f"{case}: the mask is not on its image's grid"
    assert set(np.unique(sitk.GetArrayViewFromImage(mask)).tolist()) == {0, 1}, f"{case}: the mask holds other values than 0 and 1"
    labels = sitk.Cast(mask, sitk.sitkUInt8)
    labels.CopyInformation(image)
    distance = sitk.SignedMaurerDistanceMap(labels, insideIsPositive=False, squaredDistance=False, useImageSpacing=True)
    ignore = sitk.Cast(distance > MARGIN_MM, sitk.sitkUInt8)
    (out / case).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, out / case / "image.nii.gz")
    sitk.WriteImage(labels, str(out / case / "labels.nii.gz"), True)
    sitk.WriteImage(ignore, str(out / case / "ignore.nii.gz"), True)
    print(case, flush=True)
