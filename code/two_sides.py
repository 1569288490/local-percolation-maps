"""Independent spatial specialization of the backward-forward idea, not the BIC code."""
from solver import *
@njit(inline='always')
def record(h,a,b,w):
 if b-a+1>=w and b>h[a]:h[a]=b
@njit(inline='always')
def add_edge(p,l,r,i,j,h,w):
 a=root(p,i);b=root(p,j)
 if a!=b:
  if p[a]>p[b]:a,b=b,a
  p[a]+=p[b];p[b]=a;l[a]=min(l[a],l[b]);r[a]=max(r[a],r[b])
  record(h,l[a],r[a],w)

@jit
def two(out,st,et,edge,L,R,p,l,r,w,wx,h):
 X=len(st)-1;Z=len(h)
 n=st[-1];m=len(out)
 tmp=np.empty((3,n),np.int32)
 pt=tmp[0];lt=tmp[1];rt=tmp[2]
 maxface=0
 for split in range(wx,X,wx):
  maxface=max(maxface,et[split+1]-et[split])
 tab=np.empty((wx,maxface,3),np.int32)
 left=np.empty((wx,Z),np.int32)
 finalh=np.empty_like(h)
 for b in range(0,m,wx):
  split=b+wx
  length=min(wx,m-b)
  i0=et[split];i1=et[split+1] if length>1 else i0
  h[:]=-1
  for x in range(split-1,b-1,-1):
   reset(st,L,R,p,l,r,x,x+1)
   for u in range(st[x],st[x+1]):record(h,l[u],r[u],w)
   if x+1<split:
    for j in range(et[x+1],et[x+2]):add_edge(p,l,r,edge[j,0],edge[j,1],h,w)
   if x==b:emit(out[b],h,w)
   elif x<b+length:
    for k in range(Z):left[x-b,k]=h[k]
    for j in range(i0,i1):
     v=root(p,edge[j,1])
     tab[x-b,j-i0,0]=v;tab[x-b,j-i0,1]=l[v];tab[x-b,j-i0,2]=r[v]
  h[:]=-1
  for d in range(1,length):
   x=split+d-1
   reset(st,L,R,p,l,r,x,x+1)
   for u in range(st[x],st[x+1]):record(h,l[u],r[u],w)
   if d>1:
    for j in range(et[x],et[x+1]):add_edge(p,l,r,edge[j,0],edge[j,1],h,w)
   for k in range(Z):finalh[k]=max(h[k],left[d,k])
   for j in range(i0,i1):
    v=tab[d,j-i0,0];pt[v]=-1;lt[v]=tab[d,j-i0,1];rt[v]=tab[d,j-i0,2]
    u=root(p,edge[j,0]);pt[u]=-1;lt[u]=l[u];rt[u]=r[u]
   for j in range(i0,i1):
    add_edge(pt,lt,rt,tab[d,j-i0,0],root(p,edge[j,0]),finalh,w)
   emit(out[b+d],finalh,w)
