"""Offline alternative to fetch24.py. Place the six original 1 GB files in this directory."""
from fetch24 import names,hs,Path,json,np
if __name__=='__main__':
 for name in names:
  p=Path(name+'_2d25um_binary.raw')
  record=json.loads(Path('../records/provenance_'+name+'.json').read_text())
  assert p.stat().st_size==10**9
  x=np.memmap(p,mode='r',dtype=np.uint8,shape=(1000,)*3)[436:564,436:564,436:564].copy()
  assert hs(x.tobytes())==record['crop_sha256']
  assert [hs(y.tobytes()) for y in x]==record['per_plane']
  np.save('source_'+name+'.npy',x==0)
  print(name,'verified')
