from pathlib import Path
import hashlib,json,numpy as np,sys
from concurrent.futures import ProcessPoolExecutor
from outside import column,interval
from importlib.metadata import version
def process(tag):
 assert version("connected-components-3d")=="4.1.1"
 if tag=='S4_erode':
  from trial import old,perturb
  data=perturb(old('S4'),'S4','erode')
 else:
  name=tag.split('_')[0]
  data=np.load('source_'+name+'.npy')
 t=json.load(open('maps/'+tag+'.json'))
 def src(d):
  a=np.packbits(data.transpose([(2,1,0),(0,2,1),(1,0,2)][d]),axis=-1)
  assert hashlib.sha256(a.tobytes()).hexdigest()==t['inputs'][d]
  return a
 dest=Path('columns')
 dest.mkdir(exist_ok=True)
 ws=list(range(32,65,4));out={(d,w):bytearray()for d in range(3)for w in ws}
 def send(d,w,y,z):
  assert len(out[d,w])==y*(129-w)*((136-w)//8)
  out[d,w].extend(z.tobytes())
 column(src,ws,send)
 for (d,w),b in out.items():
  name=f'{tag}_{d}_{w}.bits'
  assert (Path('maps')/name).read_bytes()==b
  (dest/name).write_bytes(b)
 return tag
if __name__=='__main__':
 interval(np.zeros((2,2,8),np.uint16),0,2,np.empty(7,np.uint8))
 with ProcessPoolExecutor(max_workers=6)as pool:
  for t in pool.map(process,sys.argv[1:]or [p.stem[7:]+'_base'for p in Path('.').glob('source_*.npy')]):print(t,'27/27',flush=True)
