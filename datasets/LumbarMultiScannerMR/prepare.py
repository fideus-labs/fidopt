"""python prepare.py RAW OUT [CASE ...]. RAW uses the pinned OSF subject/scanner paths in selection.json."""
import json,sys,hashlib
from pathlib import Path
import numpy as np
import SimpleITK as s
here=Path(__file__).parent
NAMES=['L1','L2','L3','L4','L5','BS_L1_2','BS_L2_3','BS_L3_4','BS_L4_5']
def prepare(raw,out,names):
 selected={x['case']:x for x in json.loads((here/'selection.json').read_text())['selected']};checks={x['file']:x for x in json.loads((here/'source_checksums.json').read_text())};s.ProcessObject.SetGlobalDefaultNumberOfThreads(4)
 for name in names:
  row=selected[name];stem=row['session'];files=[stem+'/Images/T1_non_contrast.nii.gz']+[stem+'/Labels/'+n+'.nii.gz' for n in NAMES]
  for file in files:
   if hashlib.file_digest((raw/file).open('rb'),'sha256').hexdigest()!=checks[file]['sha256']:raise ValueError('Source checksum mismatch '+file)
  image=s.ReadImage(str(raw/files[0]));labels=np.zeros(image.GetSize()[::-1],np.uint8);ignore=np.zeros_like(labels);counts={};rounding={}
  for value,(label,file) in enumerate(zip(NAMES,files[1:]),1):
   lab=s.ReadImage(str(raw/file));a=s.GetArrayFromImage(lab)
   if not image.IsSameImageGeometryAs(lab):raise ValueError('Source mask and T1 geometry mismatch')
   error=float(np.max(np.abs(a-np.rint(a))))
   if not np.isfinite(a).all() or a.min() < -1e-3 or a.max()>1.001 or error>1e-3:raise ValueError('Source label is not a binary mask within serialization tolerance')
   mask=np.rint(a).astype(bool);assert mask.any();ignore[mask&(labels>0)]=1;labels[mask]=value;counts[label]=int(mask.sum());rounding[label]=error
  labels[ignore>0]=0;assert set(np.unique(labels))==set(range(10));folder=out/name;folder.mkdir(parents=True,exist_ok=True);s.WriteImage(image,str(folder/'image.nii.gz'),True)
  for file,a in [('labels',labels),('ignore',ignore)]:
   im=s.GetImageFromArray(a);im.CopyInformation(image);s.WriteImage(im,str(folder/(file+'.nii.gz')),True)
  (folder/'provenance.json').write_text(json.dumps({'case':name,'session':stem,'source_foreground_voxels':counts,'maximum_binary_rounding_error':rounding,'ignored_overlap_voxels':int(ignore.sum()),'mask_geometry':'native voxel indices; physical headers equal within SimpleITK geometry tolerance'},indent=1)+'\n');print(name,counts,'overlap',int(ignore.sum()),flush=True)
if __name__=='__main__':
 d=json.loads((here/'dataset.json').read_text());names=d['cases']+d['development']
 if sys.argv[2]=='--pool':print('\n'.join(json.loads((here/'selection.json').read_text())['eligible']));raise SystemExit
 prepare(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3:] or names)
