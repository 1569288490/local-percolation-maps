import numpy as np,gzip,hashlib
from pathlib import Path
rocks=['fontainebleau-exxon','berea-vsg','grosmont-vsg']
hashes=['86c7a3ab49f116d48b8cf519567f12d6a4c93e040bb118aba2768c771e62fdc9','9c612c1a55bb08516b0fbb6f14b11785e0085b769ea57ef9d2ade1028efaf105','20b8b8f69739f91609929b536065d312195151d2f4ef7480ff18ca52f6da7fe2']
if __name__=='__main__':
 for i,key in enumerate(rocks):
  fn=Path(key+'.gz')
  assert hashlib.sha256(fn.read_bytes()).hexdigest()==hashes[i]
  z,n=(300,288) if i==0 else (1024,1024)
  lo=(n-256)//2
  with gzip.open(fn,'rb') as f:
   f.seek(((z-256)//2)*n*n)
   a=np.frombuffer(f.read(256*n*n),dtype='u1').reshape(256,n,n)
   assert a.max()==1 and a.min()==0
   x=(a[:,lo:lo+256,lo:lo+256]==0).copy()
   assert f.seek(0,2)==z*n*n
  print(key,x.shape,x.mean(),hashlib.sha256(x.tobytes()).hexdigest(),flush=True)
  np.save(key+'.npy',x)
