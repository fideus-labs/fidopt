"""Pretreat-MetsToBrain-Masks: one folder a patient, from TCIA (doi.org/10.7937/6be1-r748).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

RAW holds the collection's patient folders as its Aspera package delivers them (BraTS-MET-nnnnn-000/
BraTS-MET-nnnnn-000-<sequence>.nii.gz, version 1 of 2023-12-19): "Download" on the collection page is an IBM Aspera
faspex public link, no account, which Aspera Connect or IBM's free ascp receives, whole (1.7 GB) or one file at a time;
the package's Pretreat-MetsToBrain-Masks.sums holds the MD5 of every file. TCIA's NBIA API does not hold this
collection. A patient has five files: its T1 before contrast (t1n), its post-contrast T1 (t1c), its T2 (t2w), its FLAIR
(t2f) and its segmentation (seg). --pool lists the package's 200 patients from PATIENTS, their numbers as the
collection's clinical sheet gives them (Pretreat-MetsToBrain-Masks_clin_20240410.xlsx, on the collection page).

For each patient asked for, OUT/<patient> receives image.nii, the four sequences as one image of four
components a voxel in the order of the descriptor's channels, t1, t1c, t2, flair (the files t1n, t1c, t2w, t2f), their
values and pixel type untouched, and seg.nii.gz, the segmentation copied byte for byte. The provider registered every
series to the SRI24 atlas, resampled it to 1 mm and skull-stripped it, so the four sequences and the mask lie on one
grid (240 x 240 x 155) under one header, which the script checks; a patient whose mask holds no lesion would be left
out (none of the 200 is). image.nii is written uncompressed: fidopt build compresses it the same way every time.

Needs SimpleITK.
"""
import json
import shutil
import sys
from pathlib import Path

import SimpleITK as sitk

SEQUENCES = ("t1n", "t1c", "t2w", "t2f")  # the channels t1, t1c, t2, flair, in this order
PATIENTS = """
086 089 090 096 097 098 100 102 104 105 106 107 108 109 110 111 112 113 114 115 116 117 118 119 120 121 122 123 124
125 126 127 128 129 130 131 132 133 134 135 136 137 138 139 140 141 142 143 144 145 147 148 149 150 151 152 153 154
155 156 157 158 159 160 161 162 163 164 165 166 167 169 170 171 172 173 174 175 176 177 178 179 180 181 182 183 184
185 187 188 189 190 191 192 193 194 195 196 197 198 199 200 201 202 203 204 205 206 207 208 209 210 211 212 213 214
215 216 217 219 220 221 222 223 224 225 226 227 229 230 231 232 233 234 235 237 238 239 240 241 242 243 244 245 247
248 249 250 251 252 253 254 255 256 258 260 262 263 264 266 267 268 269 270 271 272 273 274 275 276 277 278 280 281
282 283 284 285 286 288 289 290 291 292 293 294 295 296 298 299 300 301 302 303 304 305 306 307 309 310
""".split()  # BraTS-MET-00<number>-000

if sys.argv[1] == "--pool":
    for number in PATIENTS:
        (Path(sys.argv[2]) / f"BraTS-MET-00{number}-000").mkdir(parents=True, exist_ok=True)
    sys.exit()

info = json.loads(Path(__file__).with_name("dataset.json").read_text())
raw, out = Path(sys.argv[1]), Path(sys.argv[2])
for patient in sys.argv[3:] or info["cases"] + info["development"]:
    images = [sitk.ReadImage(str(raw / patient / f"{patient}-{q}.nii.gz")) for q in SEQUENCES]
    mask = sitk.ReadImage(str(raw / patient / f"{patient}-seg.nii.gz"))
    assert all(i.IsSameImageGeometryAs(mask) and i.GetPixelID() == images[0].GetPixelID() for i in images), \
        f"{patient}: the sequences and the mask are not on one grid, or not of one pixel type"
    if not sitk.GetArrayViewFromImage(mask).any():
        print(patient, "left out: no lesion in its mask", flush=True)
        continue
    (out / patient).mkdir(parents=True, exist_ok=True)
    image = sitk.Compose(images)
    image.CopyInformation(images[0])
    sitk.WriteImage(image, str(out / patient / "image.nii"))
    shutil.copyfile(raw / patient / f"{patient}-seg.nii.gz", out / patient / "seg.nii.gz")
    print(patient, flush=True)
