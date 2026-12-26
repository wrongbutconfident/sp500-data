"""Verify downloaded archives and reconstruct split files. Download from Drive links
in drive_manifest.json into DIRECTORY first. Run with --extract to unpack archives
into separately named directories. Never overwrites an existing differing file.
"""
import argparse,hashlib,json,pathlib,shutil,zipfile,tempfile
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def checked(p,n,d):
 if not p.is_file() or p.stat().st_size!=n or sha(p)!=d:raise ValueError(f'Bad or missing file: {p}')
def main():
 parser=argparse.ArgumentParser();parser.add_argument('directory',type=pathlib.Path);parser.add_argument('--extract',action='store_true');args=parser.parse_args()
 base=pathlib.Path(__file__).resolve().parent
 for v in json.loads((base/'drive_manifest.json').read_text()):
  p=args.directory/v['name']
  if not p.exists() and v['parts']:
   with tempfile.NamedTemporaryFile(dir=args.directory,delete=False) as f:
    tmp=pathlib.Path(f.name)
    try:
     for item in sorted(v['parts'],key=lambda x:x['part']):
      q=args.directory/item['name'];checked(q,item['size'],item['sha256'])
      with q.open('rb') as src:shutil.copyfileobj(src,f)
     f.flush();checked(tmp,v['size'],v['sha256']);tmp.replace(p)
    except BaseException:
     tmp.unlink(missing_ok=True);raise
  checked(p,v['size'],v['sha256'])
  if p.suffix=='.zip':
   with zipfile.ZipFile(p) as z:
    manifest=json.loads((base/'experiments'/p.stem/'archive_manifest.json').read_text())
    for item in manifest['entries']:
     name=item['path'];i=z.getinfo(name)
     path=pathlib.PurePosixPath(name)
     if path.is_absolute() or '..' in path.parts:raise ValueError(name)
     with z.open(i) as f:
      if i.file_size!=item['bytes'] or hashlib.file_digest(f,'sha256').hexdigest()!=item['sha256']:raise ValueError(name)
    if args.extract:
     dest=args.directory/'extracted'/p.stem
     if dest.exists():raise FileExistsError(dest)
     z.extractall(dest)
  print('Verified',p.name)
if __name__=='__main__':main()
