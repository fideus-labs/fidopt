"""Prepare original BMCR brains, one folder a pair of animals, from the pinned Zenodo v1 ZIP (marmoset_brain_data.zip of
zenodo.org/records/19041877, 1,509,484,756 bytes, source.json), read by HTTP ranges.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The pool is the 26 pairs of the ZIP's 52 animals: the animals in the order of sha256("2026:MarmosetSTPT:subjects:<ID>"),
two by two, named <ID>__<ID>. The org files of each animal of the cases asked go to RAW/marmoset_brain_data/<ID>/org/
(a file already there is taken), each checked against its SHA-256 where source.json pins it (the animals of the test
and development cases), else against the CRC-32 the ZIP records for it.
Only selected org files are read; template and transformed copies are unused.
"""
import hashlib
import json
import re
import shutil
import sys
import zlib
from pathlib import Path
import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

PIN = json.loads(Path(__file__).with_name('source.json').read_text())


def checked(data, member, crc):
    """data, the bytes of member: its pinned SHA-256, else the CRC-32 the ZIP records for it."""
    pin = PIN['members'].get(member)
    if (hashlib.sha256(data).hexdigest() != pin['sha256']) if pin else (zlib.crc32(data) != crc):
        raise OSError(f'{member}: source bytes differ from the Zenodo file')
    return data


def pairs(subjects):
    order = sorted(subjects, key=lambda s: hashlib.sha256(f'2026:MarmosetSTPT:subjects:{s}'.encode()).hexdigest())
    return [f'{a}__{b}' for a, b in zip(order[0::2], order[1::2])]


def prepare(raw, out, name):
    subjects = name.split('__')
    if len(subjects) != 2 or subjects[0] == subjects[1]:
        raise ValueError(f'Expected two distinct animal IDs: {name}')
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    for side, subject in zip(('fixed', 'moving'), subjects):
        source = raw / subject / 'org'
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
    with open_zip(PIN['url']) as archive:
        if archive.fp.raw.size != PIN['size']:
            raise OSError('provider ZIP size changed')
        if sys.argv[1] == '--pool':
            subjects = [m[1] for item in archive.namelist() if (m := re.fullmatch(r'marmoset_brain_data/(R\d\d_\d+)/org/img\.nii\.gz', item))]
            for name in pairs(subjects):
                (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
            sys.exit()
        info = json.loads(Path(__file__).with_name('dataset.json').read_text())
        names = sys.argv[3:] or info['cases'] + info['development']
        raw, out = Path(sys.argv[1]) / 'marmoset_brain_data', Path(sys.argv[2])
        for subject in sorted({s for name in names for s in name.split('__')}):
            for filename in ('img.nii.gz', 'label.nii.gz'):
                member = f'marmoset_brain_data/{subject}/org/{filename}'
                path, crc = raw / subject / 'org' / filename, archive.getinfo(member).CRC
                if not path.exists():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(checked(archive.read(member), member, crc))
                checked(path.read_bytes(), member, crc)
    for name in names:
        prepare(raw, out, name)
