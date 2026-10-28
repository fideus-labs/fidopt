"""DeepCLEM: python prepare.py RAW/DeepCLEM_training OUT [CASE ...].
Download DeepCLEM_training.zip from Zenodo 6973994 and extract its data directory.
The corpus build applies and records the known deformation after this preparation.
"""
import json
import hashlib
import sys
from pathlib import Path
import numpy as np
import SimpleITK as sitk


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
    info = json.loads(Path(__file__).with_name('dataset.json').read_text())
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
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
