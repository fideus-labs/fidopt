"""DeepCLEM: one folder a section, its fluorescence and SEM images, from DeepCLEM_training.zip of Zenodo 6973994
(version 1.0, 16,842,250 bytes, md5 0df67bdfff10e6267ed9b3226168353a).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The zip is downloaded whole to RAW/DeepCLEM_training.zip when it is not there, checked against its MD5, and its
DeepCLEM_training directory extracted beside it. A case is a TIFF's name. The pool is the four validation sections
(s6_ds to s9_ds) and the A1/A2 training series (A1S1_U to A2S12_U); the s-series training tiles, named like the
validation sections, stay out. The corpus build applies and records the known deformation after this preparation.
"""
import json
import hashlib
import re
import sys
import zipfile
from pathlib import Path
import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import download_file, open_zip

URL = 'https://zenodo.org/api/records/6973994/files/DeepCLEM_training.zip/content'
MD5 = '0df67bdfff10e6267ed9b3226168353a'


def image2d(path):
    image = sitk.ReadImage(str(path))
    a = sitk.GetArrayFromImage(image)
    if image.GetDimension() == 3 and image.GetNumberOfComponentsPerPixel() == 1:
        if not all(np.array_equal(a[0], plane) for plane in a):
            raise ValueError(f'Nonidentical TIFF planes: {path}')
        a = a[0]
    if a.ndim != 2 or not np.isfinite(a).all() or np.ptp(a) == 0:
        raise ValueError(f'Expected a finite, nonconstant grayscale image: {path}')
    image = sitk.GetImageFromArray(a)
    image.SetSpacing((1.0, 1.0))
    return image


if __name__ == '__main__':
    if sys.argv[1] == '--pool':
        for member in open_zip(URL).namelist():
            if re.fullmatch(r'DeepCLEM_training/fluo_(validation/s\d+_ds|training/A\dS\d+_U)\.tif', member):
                (Path(sys.argv[2]) / Path(member).stem).mkdir(parents=True, exist_ok=True)
        sys.exit()
    info = json.loads(Path(__file__).with_name('dataset.json').read_text())
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    archive = zipfile.ZipFile(download_file(raw / 'DeepCLEM_training.zip', URL, MD5))
    archive.extractall(raw, [m for m in archive.namelist() if m.startswith('DeepCLEM_training/')])
    raw = raw / 'DeepCLEM_training'
    for name in sys.argv[3:] or info['cases'] + info['development']:
        split = 'validation' if name in info['cases'] else 'training'
        fixed = image2d(raw / f'fluo_{split}' / f'{name}.tif')
        moving = image2d(raw / f'sem_{split}' / f'{name}.tif')
        if fixed.GetSize() != moving.GetSize():
            raise ValueError(f'Unmatched image size: {name}')
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(fixed, str(folder / 'fixed.nii.gz'), True)
        sitk.WriteImage(moving, str(folder / 'moving.nii.gz'), True)
        # Keep correspondences within both finite image fields after the added warp.
        body = sitk.GetArrayFromImage(sitk.OtsuThreshold(fixed, 0, 1)) > 0
        indices = np.argwhere(body)[:, ::-1]
        margin = int(np.ceil(info['warp']['amplitude_mm'])) + 2
        indices = indices[np.all((indices >= margin) & (indices < np.array(fixed.GetSize()) - margin), axis=1)]
        if len(indices) < 100:
            raise ValueError(f'Insufficient interior foreground: {name}')
        seed = int.from_bytes(hashlib.sha256(f'2026:DeepCLEM:{name}:interior-points'.encode()).digest()[:8], 'little')
        rng = np.random.default_rng(seed)
        points = indices[rng.choice(len(indices), 100, replace=False)] + rng.uniform(-0.5, 0.5, (100, 2))
        np.savetxt(folder / 'landmarks.csv', points, delimiter=',', fmt='%.17g')
        print(name, fixed.GetSize(), flush=True)
