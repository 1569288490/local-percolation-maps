from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np, csv, hashlib,sys,json,os
from outside import column, interval
from importlib.metadata import version
def file(i,d,w):return Path(f'col_{i}_{d}_{w}.bin')
def process(row):
 i=row['i'];assert version("connected-components-3d")=="4.1.1"
 def src(d):
  p=Path(f"source_{i}_128_{d}.bin")

  assert hashlib.sha256(p.read_bytes()).hexdigest()==row['ax'+str(d)]
  return np.fromfile(p,'u1').reshape(128,128,16)
 ref={(int(t['axis']),int(t['w'])):t['sha256'] for t in csv.DictReader(open('maps19.csv')) if t['i']==i and t['n']=='128'}
 out={k:bytearray()for k in ref}
 def send(d,w,y,b):
  assert len(out[d,w])==y*(129-w)*((136-w)//8)
  out[d,w].extend(b.tobytes())
 if not all(file(i,d,w).exists() and hashlib.sha256(file(i,d,w).read_bytes()).hexdigest()==v for (d,w),v in ref.items()):
  column(src,list(range(32,65,4)),send)
  for (d,w),b in out.items():
   assert hashlib.sha256(b).hexdigest()==ref[d,w],(i,d,w)
   file(i,d,w).write_bytes(b)
 assert len(ref)==27
 return i
if __name__=='__main__':
 interval(np.zeros((2,2,8),np.uint16),0,2,np.empty(7,np.uint8))
 rows=[v for v in csv.DictReader(open("input.csv"))]
 with ProcessPoolExecutor(max_workers=6) as pool:
  for i in pool.map(process,rows):print(i,flush=True)
