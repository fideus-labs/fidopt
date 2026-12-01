"""Fedorov prostate MRI and TRUS: one folder a patient, from the eighteen files of Zenodo record 16396.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The pool is the record's three patients, Case9, Case10 and Case12. A case's six files (its MR and resampled US, their
labels and fiducials) are downloaded from the record into RAW under their own names when they are not there, checked
against the MD5 the record gives (MD5) and the sha256 in source_checksums.json.
"""
import csv,hashlib,json,sys
from pathlib import Path
import numpy as np
import SimpleITK as sitk
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fetch import download_file

MD5={'Case9-MR.nrrd':'7ab22368b5930ab67daffee9f362b01a','Case9-MR-label.nrrd':'e988da285a1aff988a23de9285ba1d9d',
 'Case9-MR-fiducials.fcsv':'42067dbf898a633e97fba810f78bcc4f','Case9-US-fiducials.fcsv':'fe4e618f68d96cac92b2aa925adc088d',
 'Case9_US_resampled.nrrd':'7ceff4fabe26807ac511e2ca2fafe1af','Case9_US_resampled-label.nrrd':'4bd972e270444e5b014996d73eed957f',
 'Case10-MR.nrrd':'ee6186f1a803e9abf3406071baaab2e2','Case10-MR-label.nrrd':'a736ddcf07eb745d01154497e55d75a2',
 'Case10-MR-fiducials.fcsv':'3f1da94b3345aab37b5cd0d7757b1962','Case10-US-fiducials.fcsv':'2068287af10a687b24c83dfa016eb130',
 'Case10_US_resampled.nrrd':'b15d1b0a4081e8c105ca6f20d799fbb3','Case10_US_resampled-label.nrrd':'70596dad2c0a2e47f65f8d336f434fc6',
 'Case12-MR.nrrd':'b49c836ccf430f005bdc65b250914d71','Case12-MR-label.nrrd':'0a0b695108e36bbf6865aae6bc2b046c',
 'Case12-MR-fiducials.fcsv':'374ab22fc2bc3d5b72e396ab0c853a18','Case12-US-fiducials.fcsv':'3a5d5ecacd15ed4b31ab4f21b13cadd9',
 'Case12_US_resampled.nrrd':'0110214af0c2aa0cccc685a7155b41e9','Case12_US_resampled-label.nrrd':'5c3fad7b196ce8b96651f5152952372d'}

def points(path,modality):
 text=path.read_text()
 if '# CoordinateSystem = 0' not in text:raise ValueError('Expected source RAS FCSV')
 result={}
 for row in csv.reader(line for line in text.splitlines() if line and not line.startswith('#')):
  name=row[11].split('-'+modality+'-',1)[1]
  if name in result:raise ValueError('Duplicate anatomical point name')
  result[name]=np.array(list(map(float,row[1:4])))*[-1,-1,1]
 return result

if __name__=='__main__':
 here=Path(__file__).parent;d=json.loads((here/'dataset.json').read_text());pool=sorted({f.split('-')[0].split('_')[0] for f in MD5})
 if sys.argv[1]=='--pool':
  for c in pool:(Path(sys.argv[2])/c).mkdir(parents=True,exist_ok=True)
  raise SystemExit
 raw,out=Path(sys.argv[1]),Path(sys.argv[2]);checks=json.loads((here/'source_checksums.json').read_text())
 for c in sys.argv[3:] or d['cases']+d['development']:
  if c not in pool:raise ValueError('Unknown patient')
  for row in checks:
   if row['file'].startswith(c+'-') or row['file'].startswith(c+'_'):
    if hashlib.file_digest(download_file(raw/row['file'],row['url'],MD5[row['file']]).open('rb'),'sha256').hexdigest()!=row['sha256']:raise ValueError('Source checksum mismatch')
  coordinates=[points(raw/f'{c}-{mod}-fiducials.fcsv',mod) for mod in ['MR','US']];names=sorted(set(coordinates[0])&set(coordinates[1]));assert len(names)>=3;folder=out/c;folder.mkdir(parents=True,exist_ok=True)
  for side,stem,pts in [('fixed',c+'-MR',coordinates[0]),('moving',c+'_US_resampled',coordinates[1])]:
   image=sitk.ReadImage(str(raw/f'{stem}.nrrd'));labels=sitk.ReadImage(str(raw/f'{stem}-label.nrrd'))
   if not image.IsSameImageGeometryAs(labels):raise ValueError('Label geometry mismatch')
   if set(np.unique(sitk.GetArrayFromImage(labels)))!={0,1}:raise ValueError('Unexpected prostate IDs')
   pairs=np.array([pts[n] for n in names]);ix=np.array([image.TransformPhysicalPointToContinuousIndex(tuple(v)) for v in pairs]);assert np.all((ix>=0)&(ix<=np.array(image.GetSize())-1))
   sitk.WriteImage(image,str(folder/f'{side}.nii.gz'),True);sitk.WriteImage(labels,str(folder/f'{side}_labels.nii.gz'),True);np.savetxt(folder/f'{side}_points.txt',pairs,fmt='%.17g')
  (folder/'provenance.json').write_text(json.dumps({'case':c,'landmark_names_in_order':names,'source_coordinates':'RAS millimetres','output_coordinates':'LPS millimetres'},indent=1)+'\n');print(c,names,flush=True)
