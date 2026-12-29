"""Check complete directional maps for all available central crops."""
from pathlib import Path
import json, hashlib, sys
from trial import old, bm, r, layout
import numpy as np
from scipy import ndimage
def check(x,ws,ref=None):
 n=len(x); count=0
 for axis in range(3):
  a=np.packbits(x.transpose(layout(axis)),axis=2)
  if ref:assert hashlib.sha256(a.tobytes()).hexdigest()==ref['inputs'][axis]
  expected={}
  if not ref:
   for w in ws:
    q=n+1-w; mask=np.zeros((q,q,q),np.uint8)
    for pt in np.ndindex(mask.shape):
     lab,_=ndimage.label(x[tuple(slice(j,j+w) for j in pt)])
     z=lab.swapaxes(axis,0)
     mask[pt]=bool(np.intersect1d(z[0],z[-1]).any())
    expected[w]=np.packbits(mask.transpose(layout(axis)),axis=2).tobytes()
  for method in (['AX','X*'] if ref else ['TJ','TX','AX','J*','X*']):
   buf={w:bytearray() for w in ws}
   def emit(w,y,v):buf[w].extend(v.tobytes())
   for y0 in range(0,n+1-ws[0],48):
    use=[w for w in ws if w+y0<=n]
    r.execute(a[y0:min(n,y0+47+use[-1])],use,min(48,n+1-y0-ws[0]),emit,method,None)
   for w,b in buf.items():
    if ref:assert hashlib.sha256(b).hexdigest()==ref['hashes'][f'{axis}_{w}'],(method,axis,w)
    else:assert b==expected[w],(method,axis,w)
  count+=len(ws)
 return count
if __name__=='__main__':
 if not __debug__:raise RuntimeError('Run without -O')
 print('Synthetic maps per method:',check(np.random.default_rng(43).random((8,8,8))<.36,list(range(1,9))),flush=True)
 total=0
 for name in sys.argv[1:]:
  if not name.isalnum():raise ValueError(name)
  ref=json.loads(Path('../records/maps/'+name+'_base.json').read_text())
  x=old(name) if ref['scope']=='old' else np.load('source_'+name+'.npy')
  total+=check(x,r.modes(9),ref)
  print(name,'AX and X matched 27 reference hashes',flush=True)
 print('Distinct rock maps:',total)
