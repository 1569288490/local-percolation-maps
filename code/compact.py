"""Packed (Y,X,Z/8) MSB input -> run ends and row-relative contacts."""
from two_sides import *
@jit
def scan(a):
 Y,X,B=a.shape
 P=np.zeros(X*Y+1,np.int32)
 pop=np.zeros(256,np.int32)
 for b in range(1,256):pop[b]=pop[b>>1]+(b&1)
 maxrow=0;maxslice=0
 for x in range(X):
  for y in range(Y):
   m=0;last=0
   for j in range(B):
    v=int(a[y,x,j])
    m+=pop[v & (255^((v>>1)|(last<<7)))]
    last=v&1
   i=x*Y+y;P[i+1]=P[i]+m
   maxrow=max(maxrow,m)
  maxslice=max(maxslice,P[(x+1)*Y]-P[x*Y])
 L=np.empty(P[-1],np.uint16);R=np.empty_like(L)
 for x in range(X):
  for y in range(Y):
   p=P[x*Y+y];on=False
   for j in range(B):
    v=a[y,x,j]
    if v==0:
     if on:R[p]=j*8-1;p+=1;on=False
    elif v==255:
     if not on:L[p]=j*8;on=True
    else:
     for t in range(8):
      hit=(v&(128>>t))!=0
      if hit and not on:L[p]=j*8+t
      if on and not hit:R[p]=j*8+t-1;p+=1
      on=hit
   if on:R[p]=B*8-1;p+=1
   assert p==P[x*Y+y+1]
 return P,L,R,maxrow,maxslice

@jit
def pairs(P,L,R,Y):
 m=len(P)-1;ptr=np.empty((m,3),np.int32)
 k=0;maxface=0
 e=np.empty((0,2),np.uint16)
 for pass_ in range(2):
  if pass_:e=np.empty((k,2),np.uint16)
  k=0;count=0
  for i in range(m):
   ptr[i,0]=k
   for d in range(2):
    j=i-(Y if d else 1)
    if (i>=Y if d else i%Y!=0):
     s=P[i];t=P[j]
     while s<P[i+1] and t<P[j+1]:
      if L[s]<=R[t] and L[t]<=R[s]:
       if pass_:e[k,0]=s-P[i];e[k,1]=t-P[j]
       k+=1
      if R[s]<R[t]:s+=1
      else:t+=1
    ptr[i,d+1]=k
   count+=k-ptr[i,1]
   if (i+1)%Y==0:maxface=max(maxface,count);count=0
 return ptr,e,maxface

@njit(inline='always')
def insert(edge,links,q,t,b,u,v):
 if t[u]!=v:
  prev=q[u] if t[u]>=0 else -1
  t[u]=v;cur=prev
  while cur>=0 and edge[cur,1]!=v:cur=links[cur]
  if cur<0:
   links[b]=prev;q[u]=b
   edge[b,0]=u;edge[b,1]=v
   return b+1
 return b

@jit
def workspace(X,Y,Z,P,L,ptr,e,maxrow,maxslice,maxface,reuse,cap,ecap):
 # Arrays with old/new values alternate within one Y origin.
 st=np.zeros((2,X+1),np.int32);et=np.zeros_like(st)
 low=np.empty((2,cap),np.int32);high=np.empty_like(low)
 edge=np.empty((2 if reuse else 1,ecap,2),np.int32)
 heads=np.empty((3,cap),np.int32)
 links=np.empty(ecap,np.int32)
 uf=np.empty((4,maxslice),np.int32)
 ids=np.empty(len(L) if not reuse else 2*maxslice,np.int32)
 border=np.empty((X if reuse else 0,maxrow),np.int32)
 remap=np.empty((2 if reuse else 0,maxslice),np.int32)
 h=np.empty(Z,np.int32)
 return st,et,low,high,edge,heads,links,uf,ids,border,remap,h

@jit
def solve_line(y,X,Y,Z,ws,reuse,P,L,R,ptr,e,S,out):
 st,et,low,high,edges,heads,links,uf,ids,border,remap,h=S
 q=heads[0];t=heads[1];u2=heads[2]
 p=uf[0];l=uf[1];r=uf[2];idx=uf[3]
 size=len(p)
 prevw=0
 for k in range(len(ws)):
  w=ws[k]
  if y+w>Y:break
  a=k%2;o=1-a
  edge=edges[a if reuse else 0]
  oldedge=edges[o if reuse else 0]
  n=0;b=0;otheroff=0
  for x in range(X):
   i=x*Y+y;lo=P[i];mid=P[i+prevw];end=P[i+w]
   oldstart=st[o,x] if prevw else 0
   c=st[o,x+1]-oldstart if prevw else 0
   # Rebuild only one slice of the forest. Earlier components are virtual roots.
   for j in range(c):
    p[j]=-1;l[j]=low[o,oldstart+j];r[j]=high[o,oldstart+j]
   for j in range(mid,end):
    z=c+j-mid;p[z]=-1;l[z]=L[j];r[z]=R[j]
   # Last old row touches the first new one, other added contacts are local.
   if prevw:
    row=i+prevw
    for j in range(ptr[row,0],ptr[row,1]):
     v=border[x,e[j,1]] if reuse else ids[P[row-1]+e[j,1]]-oldstart
     merge(p,l,r,c+e[j,0],v)
   for row in range(i+prevw+1,i+w):
    d1=c+P[row]-mid;d2=c+P[row-1]-mid
    for j in range(ptr[row,0],ptr[row,1]):merge(p,l,r,d1+e[j,0],d2+e[j,1])
   if n+c+end-mid>len(q):return 1
   start=n
   for j in range(c+end-mid):
    if p[j]<0:
     idx[j]=n;low[a,n]=l[j];high[a,n]=r[j];n+=1
   st[a,x+1]=n
   for j in range(c+end-mid):
    if p[j]>=0:idx[j]=idx[root(p,j)]
   if reuse:
    off=(x%2)*size-mid
    for j in range(c):remap[x%2,j]=idx[j]
    for j in range(mid,end):ids[off+j]=idx[c+j-mid]
    for j in range(P[i+w-1],end):border[x,j-P[i+w-1]]=idx[c+j-mid]-start
   else:
    off=0
    for j in range(lo,mid):ids[j]=idx[ids[j]-oldstart]
    for j in range(mid,end):ids[j]=idx[c+j-mid]
   if x>0:
    t[start:n]=-1
    if b+ptr[i+w-1,2]-ptr[i,0]>len(links):return 2
    if reuse and prevw:
     other=st[o,x-1]
     for j in range(et[o,x],et[o,x+1]):
      u=remap[x%2,oldedge[j,0]-oldstart];v=remap[1-x%2,oldedge[j,1]-other]
      b=insert(edge,links,q,t,b,u,v)
    for row in range(i+prevw if reuse else i,i+w):
     d1=off+P[row];d2=otheroff+P[row-Y]
     for j in range(ptr[row,1],ptr[row,2]):
      u=ids[d1+e[j,0]];v=ids[d2+e[j,1]]
      b=insert(edge,links,q,t,b,u,v)
   otheroff=off
   et[a,x+1]=b
  prevw=w
  two(out[k,:X-w+1,:Z-w+1],st[a],et[a],edge,low[a],high[a],q,t,u2,w,w,h)
 return 0
