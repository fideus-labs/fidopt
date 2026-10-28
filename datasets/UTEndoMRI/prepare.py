"""python prepare.py RAW OUT [CASE ...].
Fetch only the selected D2 T2FS, ut and ov files from Zenodo record 15750762 into RAW.
source.json pins every file by SHA-256; cached files are checked too.
The source agreement permits non-commercial research only.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path
import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip


def prepare(raw, out, name):
    image_path = raw / f'{name}_T2FS.nii.gz'
    image = sitk.ReadImage(str(image_path))
    if image.GetDimension() != 3 or not np.isfinite(sitk.GetArrayViewFromImage(image)).all():
        raise ValueError(f'Invalid image: {name}')
    masks = []
    for suffix in ('ut', 'ov'):
        label = sitk.ReadImage(str(raw / f'{name}_{suffix}.nii.gz'))
        a = sitk.GetArrayFromImage(label)
        if not image.IsSameImageGeometryAs(label) or not set(np.unique(a)) <= {0, 1}:
            raise ValueError(f'Invalid mask or mismatched grid: {name}/{suffix}')
        masks.append(a > 0)
    ignored = masks[0] & masks[1]
    labels = np.zeros(masks[0].shape, dtype=np.uint8)
    labels[masks[0] & ~ignored] = 1
    labels[masks[1] & ~ignored] = 2
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(image_path, folder / 'image.nii.gz')
    for filename, a in [('labels', labels), ('ignore', ignored.astype(np.uint8))]:
        result = sitk.GetImageFromArray(a)
        result.CopyInformation(image)
        sitk.WriteImage(result, str(folder / f'{filename}.nii.gz'), True)
    print(name, 'uterus', int((labels == 1).sum()), 'ovaries', int((labels == 2).sum()), 'ignored', int(ignored.sum()), flush=True)


if __name__ == '__main__':
    info = json.loads(Path(__file__).with_name('dataset.json').read_text())
    source = json.loads(Path(__file__).with_name('source.json').read_text())
    names = sys.argv[3:] or info['cases'] + info['development']
    files = {f'{name}_{suffix}.nii.gz': source['files'][f'{name}_{suffix}.nii.gz']
             for name in names for suffix in ('T2FS', 'ut', 'ov')}
    raw = Path(sys.argv[1])
    raw.mkdir(parents=True, exist_ok=True)
    missing = [name for name in files if not (raw / name).exists()]
    if missing:
        with open_zip(source['url']) as archive:
            for name in missing:
                expected = files[name]
                member = archive.getinfo(expected['member'])
                if (member.file_size, member.CRC) != (expected['size'], expected['crc']):
                    raise ValueError(f'Source archive member changed: {name}')
                temporary = raw / (name + '.part')
                with archive.open(member) as src, temporary.open('wb') as dst:
                    shutil.copyfileobj(src, dst, 1 << 20)
                temporary.replace(raw / name)
    for name, expected in files.items():
        with (raw / name).open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != expected['sha256']:
                raise ValueError(f'Source checksum mismatch: {name}')
    for name in names:
        prepare(raw, Path(sys.argv[2]), name)
