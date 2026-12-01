"""Multi-scanner lumbar T1 MRI: one folder a patient, from the OSF project osf.io/bj69m.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The pool is the 32 patients of selection.json's "eligible", those with a non-contrast T1 scan and all nine masks, each
with its eligible scanner sessions. A case takes one of them, the first in the order of sha256("2026:<case>:<session>"),
which gives the sessions selection.json's "selected" records for the 20 cases drawn. Its T1_non_contrast.nii.gz and
nine masks are downloaded from OSF, which needs no account, to RAW/<session>/Images and RAW/<session>/Labels, each
checked against the MD5 the OSF API gives with its link, and against the SHA-256 source_checksums.json pins for the
files of the cases drawn.

In each case folder of OUT: image.nii.gz, the T1 as read; labels.nii.gz, the masks of L1 to L5 and of the discs BS_L1_2
to BS_L4_5 as 1 to 9, a voxel in two masks set to 0 there and to 1 in ignore.nii.gz; provenance.json, the voxel counts.
Needs numpy, SimpleITK and requests.
"""
import json,sys,hashlib,urllib.request
from pathlib import Path
import numpy as np
import SimpleITK as s
here=Path(__file__).parent
sys.path.insert(0,str(here.resolve().parent))
from fetch import download_file
API='https://api.osf.io/v2/nodes/bj69m/files/osfstorage/'
NAMES=['L1','L2','L3','L4','L5','BS_L1_2','BS_L2_3','BS_L3_4','BS_L4_5']
def listing(url):
 with urllib.request.urlopen(url+'?page[size]=100',timeout=300) as r:return {x['attributes']['name']:x for x in json.load(r)['data']}
def osf(stem):
 """path: (download link, MD5) of a session's images and masks, from the OSF API"""
 url=API
 for part in stem.split('/'):url=listing(url)[part]['relationships']['files']['links']['related']['href']
 folders=listing(url);return {f'{stem}/{d}/{n}':(x['links']['download'],x['attributes']['extra']['hashes']['md5']) for d in ('Images','Labels') for n,x in listing(folders[d]['relationships']['files']['links']['related']['href']).items()}
def prepare(raw,out,names):
 eligible=json.loads((here/'selection.json').read_text())['eligible'];checks={x['file']:x for x in json.loads((here/'source_checksums.json').read_text())};s.ProcessObject.SetGlobalDefaultNumberOfThreads(4)
 for name in names:
  stem=min(eligible[name],key=lambda x:hashlib.sha256(f'2026:{name}:{x}'.encode()).hexdigest());files=[stem+'/Images/T1_non_contrast.nii.gz']+[stem+'/Labels/'+n+'.nii.gz' for n in NAMES];links=osf(stem)
  for file in files:
   download_file(raw/file,*links[file])
   if file in checks and hashlib.file_digest((raw/file).open('rb'),'sha256').hexdigest()!=checks[file]['sha256']:raise ValueError('Source checksum mismatch '+file)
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
 if sys.argv[1]=='--pool':
  for name in json.loads((here/'selection.json').read_text())['eligible']:(Path(sys.argv[2])/name).mkdir(parents=True,exist_ok=True)
  raise SystemExit
 prepare(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3:] or names)
