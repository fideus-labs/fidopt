"""python prepare.py RAW/UVDoc_benchmark OUT [CASE ...].
RAW/UVDoc_benchmark is https://igl.ethz.ch/projects/uvdoc/UVDoc_benchmark.zip unzipped (linked from
https://github.com/tanguymagne/UVDoc-Dataset); source_checksums.json pins every file used.
Requires h5py, numpy and SimpleITK. UV coordinates follow the provider's
create_final.py: torch grid_sample(..., align_corners=False).
"""
import hashlib
import json
import sys
from pathlib import Path
import h5py
import numpy as np
import SimpleITK as sitk


def prepare(raw, out, case, metadata, checks):
    rels = {'fixed': 'textures/' + metadata['texture_name'], 'moving': 'img/' + case + '.png',
            'uv': 'uvmap/' + metadata['geom_name'] + '.mat', 'seg': 'seg/' + metadata['geom_name'] + '.mat'}
    for rel in rels.values():
        with (raw / rel).open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != checks['UVDoc_benchmark/' + rel]:
                raise ValueError('Source checksum mismatch: ' + rel)
    fixed = sitk.ReadImage(str(raw / rels['fixed']))
    moving = sitk.ReadImage(str(raw / rels['moving']))
    if fixed.GetDimension() != 2 or moving.GetDimension() != 2 or fixed.GetNumberOfComponentsPerPixel() != 3 or moving.GetNumberOfComponentsPerPixel() != 3:
        raise ValueError('Expected two RGB source PNGs')
    with h5py.File(raw / rels['uv']) as file:
        uv = file['uv'][:].transpose(2, 1, 0)
    with h5py.File(raw / rels['seg']) as file:
        seg = file['seg'][:].T
    width, height = moving.GetSize()
    if uv.shape != (height, width, 2) or seg.shape != (height, width):
        raise ValueError('UV/segmentation axes do not match the released PNG')
    if not set(np.unique(seg)) <= {0, 1}:
        raise ValueError('Expected binary document support')
    invalid_support = int(np.count_nonzero((seg > 0) & ~np.isfinite(uv).all(axis=2)))
    seg = ((seg > 0) & np.isfinite(uv).all(axis=2)).astype('uint8')
    samples = []
    for y in np.linspace(1, height-2, 32, dtype=int):
        for x in np.linspace(1, width-2, 32, dtype=int):
            if seg[y, x] and np.all((uv[y, x] > .02) & (uv[y, x] < .98)):
                samples.append((int(x), int(y)))
    samples.sort(key=lambda p: hashlib.sha256(f'2026:UVDoc:{case}:{p[0]}:{p[1]}'.encode()).digest())
    moving_points = np.array(samples[:256], dtype=float)
    if len(moving_points) < 100:
        raise ValueError('Insufficient interior UV correspondences')
    indices = moving_points.astype(int)
    fixed_points = uv[indices[:, 1], indices[:, 0]] * fixed.GetSize() - .5
    folder = out / case
    folder.mkdir(parents=True, exist_ok=True)
    for side, image, points in [('fixed', fixed, fixed_points), ('moving', moving, moving_points)]:
        image.SetSpacing((1.0, 1.0)); image.SetOrigin((0.0, 0.0)); image.SetDirection((1.0, 0.0, 0.0, 1.0))
        sitk.WriteImage(image, str(folder / f'{side}.nii.gz'), True)
        np.savetxt(folder / f'{side}_points.txt', points, fmt='%.12g')
    mask = sitk.GetImageFromArray(seg.astype('uint8')); mask.CopyInformation(moving)
    sitk.WriteImage(mask, str(folder / 'moving_mask.nii.gz'), True)
    report = {'case': case, 'metadata': metadata, 'uv_shape_y_x_c': uv.shape,
              'sampling': '32x32 image-coordinate grid; document support and UV in (0.02,0.98); first 256 under seeded SHA256 order.',
              'fixed_pixel_formula': 'uv * texture_size - 0.5 (align_corners=False)', 'points': len(moving_points), 'source_support_pixels_without_finite_uv': invalid_support}
    (folder / 'provenance.json').write_text(json.dumps(report, indent=1) + '\n')
    print(case, len(moving_points), 'known UV correspondences', flush=True)


if __name__ == '__main__':
    here = Path(__file__).parent
    part = json.loads((here / 'selection.json').read_text())
    if sys.argv[2] == '--pool':
        print('\n'.join(part['pool']))
    else:
        checks = {x['file']: x['sha256'] for x in json.loads((here / 'source_checksums.json').read_text())}
        for case in sys.argv[3:] or part['cases'] + part['development']:
            prepare(Path(sys.argv[1]), Path(sys.argv[2]), case, part['selected'][case], checks)
