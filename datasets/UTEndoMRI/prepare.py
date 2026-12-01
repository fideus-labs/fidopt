"""UT-EndoMRI, D2 subset: one folder a subject, its T2FS image, uterus and ovaries, from the record's archive
(UT-EndoMRI.zip of zenodo.org/records/15750762), read by HTTP ranges.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

Only the T2FS, ut and ov files of the subjects named are fetched into RAW, each checked against the archive's CRC-32,
and, for the descriptor's cases, against the size, CRC-32 and SHA-256 source.json pins (a file already in RAW too).
The pool is every D2 subject the archive holds with all three files, from its member list, but D2-009, whose T2FS is
D2-007's byte for byte. The source agreement permits non-commercial research only.
"""
import hashlib
import json
import re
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
    if sys.argv[1] == '--pool':
        kinds = {}
        with open_zip(source['url']) as archive:
            for item in archive.namelist():
                if found := re.fullmatch(r'UT-EndoMRI/D2_TCPW/(D2-\d+)/\1_(T2FS|ut|ov)\.nii\.gz', item):
                    kinds.setdefault(found[1], set()).add(found[2])
        for name, found in kinds.items():
            if len(found) == 3 and name != 'D2-009':  # D2-009: D2-007's image again
                (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
        sys.exit()
    names = sys.argv[3:] or info['cases'] + info['development']
    files = {f'{name}_{suffix}.nii.gz': source['files'].get(f'{name}_{suffix}.nii.gz', {'member': f'UT-EndoMRI/D2_TCPW/{name}/{name}_{suffix}.nii.gz'})
             for name in names for suffix in ('T2FS', 'ut', 'ov')}
    raw = Path(sys.argv[1])
    raw.mkdir(parents=True, exist_ok=True)
    missing = [name for name in files if not (raw / name).exists()]
    if missing:
        with open_zip(source['url']) as archive:
            for name in missing:
                expected = files[name]
                member = archive.getinfo(expected['member'])
                if 'crc' in expected and (member.file_size, member.CRC) != (expected['size'], expected['crc']):
                    raise ValueError(f'Source archive member changed: {name}')
                temporary = raw / (name + '.part')
                with archive.open(member) as src, temporary.open('wb') as dst:
                    shutil.copyfileobj(src, dst, 1 << 20)
                temporary.replace(raw / name)
    for name, expected in files.items():
        if 'sha256' not in expected:  # another case: zipfile checked the archive's CRC-32 as it read it
            continue
        with (raw / name).open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != expected['sha256']:
                raise ValueError(f'Source checksum mismatch: {name}')
    for name in names:
        prepare(raw, Path(sys.argv[2]), name)
