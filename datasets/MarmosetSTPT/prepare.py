"""Prepare original BMCR brains: python prepare.py SOURCE OUT [PAIR ...].
SOURCE is the pinned Zenodo v1 ZIP URL or a local marmoset_brain_data folder.
Only selected org files are read; template and transformed copies are unused.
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

PIN = json.loads(Path(__file__).with_name('source.json').read_text())


def checked(path, member):
    if hashlib.sha256(path.read_bytes()).hexdigest() != PIN['members'][member]['sha256']:
        raise OSError(f'{member}: source bytes differ from the pinned Zenodo file')


def prepare(raw, out, name):
    subjects = name.split('__')
    if len(subjects) != 2 or subjects[0] == subjects[1]:
        raise ValueError(f'Expected two distinct animal IDs: {name}')
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    for side, subject in zip(('fixed', 'moving'), subjects):
        source = raw / subject / 'org'
        for filename in ('img.nii.gz', 'label.nii.gz'):
            checked(source / filename, f'marmoset_brain_data/{subject}/org/{filename}')
        image = sitk.ReadImage(str(source / 'img.nii.gz'))
        labels = sitk.ReadImage(str(source / 'label.nii.gz'))
        a = sitk.GetArrayViewFromImage(labels)
        if not image.IsSameImageGeometryAs(labels):
            raise ValueError(f'Image/label grid mismatch: {subject}')
        if not np.isfinite(a).all() or not np.array_equal(a, np.rint(a)) or a.min() < 0 or a.max() > 36:
            raise ValueError(f'Invalid region IDs: {subject}')
        if not np.isfinite(sitk.GetArrayViewFromImage(image)).all():
            raise ValueError(f'Nonfinite image: {subject}')
        shutil.copyfile(source / 'img.nii.gz', folder / f'{side}.nii.gz')
        sitk.WriteImage(sitk.Cast(labels, sitk.sitkUInt8), str(folder / f'{side}_labels.nii.gz'), True)
    print(name, flush=True)


if __name__ == '__main__':
    info = json.loads(Path(__file__).with_name('dataset.json').read_text())
    names = sys.argv[3:] or info['cases'] + info['development']
    out = Path(sys.argv[2])
    source = sys.argv[1]
    raw = Path(source)
    if source.startswith(('https://', 'http://')):
        if source != PIN['url']:
            raise SystemExit(f'{source}: not the pinned provider URL')
        raw = out.parent / 'MarmosetSTPT-source' / 'marmoset_brain_data'
        with open_zip(source) as archive:
            if archive.fp.raw.size != PIN['size']:
                raise OSError('provider ZIP size changed')
            for subject in sorted({s for name in names for s in name.split('__')}):
                for filename in ('img.nii.gz', 'label.nii.gz'):
                    member = f'marmoset_brain_data/{subject}/org/{filename}'
                    path = raw / subject / 'org' / filename
                    if not path.exists():
                        data = archive.read(member)
                        if hashlib.sha256(data).hexdigest() != PIN['members'][member]['sha256']:
                            raise OSError(f'{member}: provider bytes differ from the pinned file')
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_bytes(data)
                    checked(path, member)
    for name in names:
        prepare(raw, out, name)
