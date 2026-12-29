"""Native third-party labeling, with project-specific output adapters."""
from compact import *
import sys

def library(m):
 if m.startswith('CC'):
  import cc3d
  return lambda a,c:cc3d.connected_components(a,connectivity=c,binary_image=True,return_N=True,out_dtype=np.uint32)
 from scipy.ndimage import label
 return lambda a,c:label(a,output=np.uint32)
@jit
def one(labels,N):
 ans=np.zeros(3,np.uint8)
 stamp=np.zeros(N+1,np.uint8)
 for ax in range(3):
  v=np.swapaxes(labels,0,ax)
  for j in range(v.shape[1]):
   for k in range(v.shape[2]):stamp[v[0,j,k]]=ax+1
  stamp[0]=0
  for j in range(v.shape[1]):
   for k in range(v.shape[2]):
    if stamp[v[-1,j,k]]==ax+1:ans[ax]=1;break
   if ans[ax]:break
 return ans
def cubes(src,ws,send,label):
 # One CCL per window, three directions from the same labels.
 a=np.unpackbits(src,axis=-1).transpose(1,0,2).copy()
 for w in ws:
  m=len(a)-w+1
  out=np.empty((m,m,m,3),np.uint8)
  for pos in np.ndindex(m,m,m):
   x,y,z=pos
   lab,N=label(np.ascontiguousarray(a[x:x+w,y:y+w,z:z+w]),6)
   out[pos]=one(lab,N)
  for ax in range(3):
   v=out[...,ax].transpose(((ax+2)%3,(ax+1)%3,ax))
   for y in range(m):send(ax,w,y,np.packbits(v[y],axis=1))
@jit
def project(lab,N,w,ans):
 n=lab.shape[2]
 lo=np.full(N+1,n,np.int32);hi=np.full(N+1,-1,np.int32)
 for x in range(w):
  for y in range(w):
   for z in range(n):
    t=lab[x,y,z]
    if t:
     if z<lo[t]:lo[t]=z
     if z>hi[t]:hi[t]=z
 h=np.full(n,-1,np.int32)
 for t in range(1,N+1):
  if lo[t]<n and hi[t]>h[lo[t]]:h[lo[t]]=hi[t]
 emit(ans,h,w)
def prisms(src,ws,send,label):
 a=np.unpackbits(src,axis=-1)
 n=len(a)
 for w in ws:
  m=n-w+1
  out=np.empty((m,m),np.uint8)
  for y in range(m):
   for x in range(m):
    lab,N=label(np.ascontiguousarray(a[y:y+w,x:x+w,:]),6)
    project(lab,N,w,out[x])
   send(w,y,np.packbits(out,axis=1))
@jit
def graph(lab,N,y,w,n,P,L,R,ptr,e,ids,edge,links):
 # Use each external label at a run start; its entire z-run has that label.
 remap=np.full(N+1,-1,np.int32)
 l=np.empty(N,np.int32);r=np.empty_like(l)
 q=np.empty_like(l);t=np.full(N,-1,np.int32);u2=np.empty_like(l)
 st=np.zeros(n+1,np.int32);et=np.zeros_like(st)
 b=0;c=0
 for x in range(n):
  i=x*n+y
  for row in range(i,i+w):
   for j in range(P[row],P[row+1]):
    a=lab[x*(w+1)+row-i,L[j]]
    assert 0<a<=N
    u=remap[a]
    if u<0:
     remap[a]=c;u=c;c+=1;l[u]=L[j];r[u]=R[j]
    else:
     l[u]=min(l[u],L[j]);r[u]=max(r[u],R[j])
    ids[j]=u
  st[x+1]=c
  if x:
   for row in range(i,i+w):
    for j in range(ptr[row,1],ptr[row,2]):
     u=ids[P[row]+e[j,0]];v=ids[P[row-n]+e[j,1]]
     b=insert(edge,links,q,t,b,u,v)
  et[x+1]=b
 assert c==N
 out=np.empty((n-w+1,n-w+1),np.uint8)
 two(out,st,et,edge,l,r,q,t,u2,w,w,np.empty(n,np.int32))
 return out
def sheets_cc(src,ws,send,label):
 n=len(src)
 P,L,R,_,_=scan(src)
 ptr,e,_=pairs(P,L,R,n)
 edge=np.empty((len(e),2),np.int32);links=np.empty(len(e),np.int32)
 ids=np.empty(len(L),np.int32)
 a=np.ascontiguousarray(np.unpackbits(src,axis=2).transpose(1,0,2))
 for w in ws:
  # One call for n independent 2-D slices, separated by all-zero rows.
  batch=np.zeros((n,w+1,n),np.uint8)
  for y in range(n-w+1):
   batch[:,:w,:]=a[:,y:y+w,:]
   lab,N=label(batch.reshape(-1,n),4)
   ans=graph(lab,N,y,w,n,P,L,R,ptr,e,ids,edge,links)
   send(w,y,np.packbits(ans,axis=1))
