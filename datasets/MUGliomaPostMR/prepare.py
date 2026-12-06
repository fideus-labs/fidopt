"""MU-Glioma-Post: one folder a case, a patient's earliest timepoint with a tumour mask, from TCIA (doi.org/10.7937/7k9k-3c83).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

RAW holds the collection's NIfTI files, PatientID_nnnn_Timepoint_N_<file>.nii.gz, at any depth: "Download" on the
collection page (Images (skull-stripped) and Segmentations, version 1 of 2025-03-21) is an IBM Aspera faspex public
link, no account, to one package of 11.9 GB (MU-Glioma-Post/PatientID_nnnn/Timepoint_N/), which Aspera Connect, IBM's
free ascp or IBM's aspera-cli receives whole or one file at a time (ascli faspex5 packages receive --url=<link> 1030
<path> ... --to-folder=RAW). A timepoint has five files: the T1 before contrast (brain_t1n), the post-contrast T1
(brain_t1c), the T2 (brain_t2w), the FLAIR (brain_t2f) and the tumour mask (tumorMask); two of the 596 timepoints have
no mask (PatientID_0187's third, PatientID_0191's first), and every timepoint has the four sequences. The package
carries no checksum file, so a case the repository's checksums do not record (any but the test and development cases)
is read as RAW holds it.

A case is named after its patient and its earliest timepoint with the mask and the four sequences: Timepoint_1 for 187
of the 203 patients, a later one for 16 whose numbering starts later or whose first timepoint has no mask. --pool lists
the 203 from PATIENTS and LATER (the package is listed only through Aspera); the names given are prepared as they are.
OUT/<case> receives image.nii, the four sequences as one image of four components a voxel in the order T1, T1Gd, T2,
FLAIR (brain_t1n, brain_t1c, brain_t2w, brain_t2f), their values and pixel type untouched, and seg.nii.gz, the mask
copied byte for byte. The provider registered every series to the SRI24 atlas, resampled it to 1 mm and skull-stripped
it, so the four sequences and the mask lie on one grid (240 x 240 x 155) under one header, which the script checks. A
case whose mask holds no tumour would be left out; none of the 203 is. image.nii is written uncompressed: fidopt build
compresses it the same way every time.

Needs SimpleITK.
"""
import json
import shutil
import sys
from pathlib import Path

import SimpleITK as sitk

SEQUENCES = ("brain_t1n", "brain_t1c", "brain_t2w", "brain_t2f")  # the channels, in this order
PATIENTS = """
0003 0004 0005 0006 0007 0008 0009 0010 0011 0012 0013 0014 0015 0018 0019 0020 0021 0022 0023 0024 0025 0026 0027 0029
0030 0031 0032 0033 0034 0035 0036 0037 0038 0039 0040 0041 0042 0043 0044 0045 0046 0047 0049 0051 0052 0053 0054 0055
0056 0057 0058 0059 0060 0061 0062 0063 0064 0065 0066 0067 0068 0069 0070 0071 0072 0073 0074 0076 0077 0078 0079 0080
0081 0082 0083 0084 0085 0086 0087 0088 0089 0090 0091 0092 0093 0094 0095 0097 0099 0101 0103 0105 0106 0108 0109 0110
0111 0112 0113 0114 0115 0116 0117 0118 0120 0121 0123 0124 0125 0126 0130 0132 0133 0135 0136 0138 0139 0140 0141 0142
0143 0144 0145 0147 0148 0149 0150 0151 0152 0155 0156 0157 0158 0159 0160 0161 0162 0164 0165 0168 0169 0170 0171 0173
0174 0186 0187 0188 0189 0191 0192 0195 0196 0197 0198 0199 0200 0201 0202 0203 0204 0205 0206 0207 0208 0209 0210 0211
0212 0213 0214 0215 0216 0220 0235 0236 0237 0238 0239 0240 0242 0244 0249 0250 0251 0252 0254 0255 0256 0258 0259 0260
0261 0264 0265 0267 0268 0270 0271 0272 0273 0274 0275
""".split()  # the package's 203 patient folders, PatientID_nnnn
# the patients whose earliest timepoint with a mask is not Timepoint_1, and that timepoint
LATER = {"0005": 3, "0006": 2, "0007": 2, "0008": 4, "0009": 2, "0012": 2, "0019": 4, "0021": 2, "0023": 2, "0024": 2,
         "0031": 2, "0056": 2, "0061": 2, "0069": 2, "0106": 2, "0191": 2}

if sys.argv[1] == "--pool":
    for patient in PATIENTS:
        name = f"PatientID_{patient}_Timepoint_{LATER.get(patient, 1)}"
        (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
    sys.exit()

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads((Path(__file__).parent / "dataset.json").read_text())
files = {p.name: p for p in raw.rglob("PatientID_*.nii.gz")}
for case in sys.argv[3:] or info["cases"] + info["development"]:
    if missing := [n for n in (f"{case}_{q}.nii.gz" for q in (*SEQUENCES, "tumorMask")) if n not in files]:
        raise SystemExit(f"{case}: put {', '.join(missing)}, from the Aspera package (see the docstring), in RAW")
    images = [sitk.ReadImage(str(files[f"{case}_{q}.nii.gz"])) for q in SEQUENCES]
    labels = sitk.ReadImage(str(files[f"{case}_tumorMask.nii.gz"]))
    assert all(i.IsSameImageGeometryAs(labels) and i.GetPixelID() == images[0].GetPixelID() for i in images), \
        f"{case}: the sequences and the mask are not on one grid, or not of one pixel type"
    if not sitk.GetArrayViewFromImage(labels).any():
        print(case, "left out: no tumour in its mask", flush=True)
        continue
    (out / case).mkdir(parents=True, exist_ok=True)
    image = sitk.Compose(images)
    image.CopyInformation(images[0])
    sitk.WriteImage(image, str(out / case / "image.nii"))
    shutil.copyfile(files[f"{case}_tumorMask.nii.gz"], out / case / "seg.nii.gz")
    print(case, flush=True)
