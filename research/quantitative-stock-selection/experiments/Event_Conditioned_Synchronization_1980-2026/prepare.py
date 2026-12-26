"""Extract the exact archived frozen inputs, without duplicating the source ZIP in this package."""
import sys,zipfile,json,hashlib
from experiment import I
expected='47b8af8fc1c37c0485fd1a3113f71ab407b4af0bb7095aba23695ccf3fd6e3b9'
def main(path):
 with open(path,'rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==expected
 manifest=json.loads((I/'manifest.json').read_text())
 with zipfile.ZipFile(path) as z:
  for n,h in manifest.items():
   b=z.read('adversity/'+n)
   assert hashlib.sha256(b).hexdigest()==h
   p=I/n
   if p.exists() and hashlib.sha256(p.read_bytes()).hexdigest()!=h:raise ValueError(f'Existing mismatched input {p}')
   if not p.exists():p.write_bytes(b)
 print('Source ZIP and frozen inputs verified.')
if __name__=='__main__':main(sys.argv[1])
