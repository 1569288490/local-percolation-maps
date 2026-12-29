"""Independent solvers. No imports from the proposed method."""
import numpy as np,cc3d
from numba import njit
def psanswer(a):
 from porespy.metrics import is_percolating
 return is_percolating(a,axis=None,conn='min')
@njit(cache=True)
def faces(labels,k):
 mark=np.zeros(k+1,np.int8);ans=np.zeros(3,np.uint8)
 for d in range(3):
  v=np.swapaxes(labels,d,0)
  for u in range(v.shape[1]):
   for b in range(v.shape[2]):mark[v[0,u,b]]=d+1
  mark[0]=0
  for u in range(v.shape[1]):
   for b in range(v.shape[2]):
    if mark[v[-1,u,b]]==d+1:ans[d]=1;break
   if ans[d]:break
 return ans
def ccanswer(a):
 v,k=cc3d.connected_components(a,connectivity=6,binary_image=True,return_N=True)
 return faces(v,k)
def direct(src,ws,send,fn):
 x=np.unpackbits(src(2),axis=2).transpose(1,0,2).astype(bool,order='C')
 for w in ws:
  q=len(x)+1-w
  out=np.empty((q,q,q,3),'u1')
  for r,b,c in np.ndindex(q,q,q):
   out[r,b,c]=fn(np.ascontiguousarray(x[r:r+w,b:b+w,c:c+w]))
  for d in range(3):
   a=out[...,d].transpose(((d+2)%3,(d+1)%3,d))
   for y in range(q):send(d,w,y,np.packbits(a[y],axis=1))
@njit(cache=True)
def interval(lab,k,w,dst):
 n=lab.shape[-1]
 first=np.full(k+1,n,np.int32);last=np.full(k+1,-1,np.int32)
 for a in range(w):
  for b in range(w):
   for j in range(n):
    t=lab[a,b,j]
    if t:
     if j<first[t]:first[t]=j
     if j>last[t]:last[t]=j
 dst[:]=0
 for v in range(1,k+1):
  for j in range(first[v],last[v]+2-w):dst[j]=1
def column(src,ws,send):
 for d in range(3):
  x=np.unpackbits(src(d),axis=2);n=len(x)
  for w in ws:
   q=n+1-w;out=np.empty((q,q),np.uint8)
   for y in range(q):
    for b in range(q):
     lab,k=cc3d.connected_components(np.ascontiguousarray(x[y:y+w,b:b+w]),binary_image=True,connectivity=6,return_N=True)
     interval(lab,k,w,out[b])
    send(d,w,y,np.packbits(out,axis=1))
