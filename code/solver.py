"""Six-neighbour opposite-face crossing on a fixed 3-D array. All endpoints inclusive internally."""
import sys,numpy as np

from numba import njit
jit=njit(cache=True)
@jit
def runs(a):
 X,Y,Z=a.shape
 m=X*Y
 P=np.zeros(m+1,np.int32)
 # Upper bound is number of true voxels.
 L=np.empty(a.sum(),np.int32);R=np.empty_like(L);k=0
 for i in range(m):
  x=i//Y;y=i%Y;z=0
  while z<Z:
   if not a[x,y,z]:z+=1;continue
   L[k]=z
   while z<Z and a[x,y,z]:z+=1
   R[k]=z-1;k+=1
  P[i+1]=k
 return P,L[:k].copy(),R[:k].copy()

@jit
def contacts(P,L,R,Y):
 # Edge intervals along the run direction. Each pair of rows has at most p+q intersections.
 m=len(P)-1
 ptr=np.empty((m,3),np.int32)
 e=np.empty((4*len(L)+1,2),np.int32);k=0
 for i in range(m):
  ptr[i,0]=k
  for d in range(2):
   j=i-(1 if d==0 else Y)
   if (i%Y!=0 if d==0 else i>=Y):
    s=P[i];t=P[j]
    while s<P[i+1] and t<P[j+1]:
     if L[s]<=R[t] and L[t]<=R[s]:
      e[k,0]=s;e[k,1]=t;k+=1
     if R[s]<R[t]:s+=1
     else:t+=1
   ptr[i,d+1]=k
 return ptr,e[:k].copy()

@njit(inline='always')
def root(p,i):
 while p[i]>=0:
  if p[p[i]]>=0:p[i]=p[p[i]]
  i=p[i]
 return i

@njit(inline='always')
def merge(p,l,r,i,j):
 a=root(p,i);b=root(p,j)
 if a!=b:
  if p[a]>p[b]:a,b=b,a
  p[a]+=p[b];p[b]=a;l[a]=min(l[a],l[b]);r[a]=max(r[a],r[b])

@njit(inline='always')
def emit(ans,h,w):
 end=-1
 for i in range(len(ans)):
  end=max(end,h[i])
  ans[i]=end>=i+w-1

@njit(inline='always')
def reset(P,L,R,p,l,r,i,j):
 for s in range(P[i],P[j]):
  p[s]=-1;l[s]=L[s];r[s]=R[s]

@jit
def axial(a,shape):
 X,Y,Z=a.shape;wx,wy,w=shape
 out=np.zeros((X-wx+1,Y-wy+1,Z-w+1),np.uint8)
 P,L,R=runs(a);ptr,e=contacts(P,L,R,Y)
 p=np.empty_like(L);l=np.empty_like(L);r=np.empty_like(L)
 h=np.empty(Z,np.int32)
 for x in range(X-wx+1):
  for y in range(Y-wy+1):
   h[:]=-1
   for i in range(x*Y,(x+wx)*Y,Y):
    reset(P,L,R,p,l,r,i+y,i+y+wy)
    for u in range(i+y,i+y+wy):
     if u==i+y and i==x*Y:continue
     for t in range(ptr[u,int(u==i+y)],ptr[u,1+int(i!=x*Y)]):
      merge(p,l,r,e[t,0],e[t,1])
   for i in range(x*Y+y,(x+wx)*Y+y,Y):
    for s in range(P[i],P[i+wy]):
     if p[s]<0:h[l[s]]=max(h[l[s]],r[s])
   emit(out[x,y],h,w)
 return out

def windows_graph(a):
 # Precompute which x-slices and which adjacent interfaces are alive at each
 # binary interval of the origin range. Items are encoded as 2*x+kind.
 X,wx=a
 m=X-wx+1;size=1
 while size<m:size*=2
 plan=[[] for _ in range(2*size)]
 for x in range(X):
  for kind in range(2):
   if kind and x==0:continue
   lo=max(0,x-wx+1)+size;hi=min(m,x+1-kind)+size
   while lo<hi:
    if lo%2:plan[lo].append(2*x+kind);lo+=1
    if hi%2:hi-=1;plan[hi].append(2*x+kind)
    lo//=2;hi//=2
   # half-open life interval [max(0,x-wx+1),min(m,x+1-kind))
 data=np.empty(2*X*(4*int(np.log2(size))+4),np.int32);ptr=np.empty(2*size+1,np.int32)
 pos=0
 for i in range(2*size):
  ptr[i]=pos
  for v in plan[i]:data[pos]=v;pos+=1
 ptr[2*size]=pos
 return size,ptr,data[:pos]

@njit(inline='always')
def note(h,changes,top,s,t,w):
 if t-s+1>=w and t>h[s]:
  changes[top,0]=s;changes[top,1]=h[s];top+=1;h[s]=t
 return top

@jit
def dynamic(out,st,et,edge,L,R,p,l,r,w,size,ptr,data,log,changes,h):
 # No compression on rollback paths. Component roots use negative sizes.
 n=st[-1]
 for i in range(n):p[i]=-1;l[i]=L[i];r[i]=R[i]
 h[:]=-1
 saved=np.empty((2*size,2),np.int32)
 top=0;mark=0;node=1
 while True:
  saved[node,0]=top;saved[node,1]=mark
  for it in range(ptr[node],ptr[node+1]):
   x=data[it]//2
   if data[it]%2==0:
    for s in range(st[x],st[x+1]):
     mark=note(h,changes,mark,L[s],R[s],w)
   else:
    for j in range(et[x],et[x+1]):
     u=edge[j,0];v=edge[j,1]
     while p[u]>=0:u=p[u]
     while p[v]>=0:v=p[v]
     if u==v:continue
     if p[u]>p[v]:u,v=v,u
     log[top,0]=v;log[top,1]=p[v];log[top,2]=l[u];log[top,3]=r[u];top+=1
     p[u]+=p[v];p[v]=u
     l[u]=min(l[u],l[v]);r[u]=max(r[u],r[v])
     mark=note(h,changes,mark,l[u],r[u],w)
  if node<size:
   node*=2;continue
  if node-size<len(out):emit(out[node-size],h,w)
  while True:
   while top>saved[node,0]:
    top-=1
    v=log[top,0];u=p[v];p[v]=log[top,1];p[u]-=p[v];l[u]=log[top,2];r[u]=log[top,3]
   while mark>saved[node,1]:
    mark-=1;h[changes[mark,0]]=changes[mark,1]
   if node==1:return
   if node%2==0:node+=1;break
   node//=2

@jit
def sheets(a,shape,rollback,plan):
 X,Y,Z=a.shape;wx,wy,w=shape
 out=np.zeros((X-wx+1,Y-wy+1,Z-w+1),np.uint8)
 P,L,R=runs(a);ptr,e=contacts(P,L,R,Y)
 p=np.empty_like(L);l=np.empty_like(L);r=np.empty_like(L)
 h=np.empty(Z,np.int32);st=np.zeros(X+1,np.int32);et=st.copy()
 low=np.empty_like(L);high=np.empty_like(L);ids=np.empty_like(L);edge=np.empty_like(e)
 log=np.empty((len(L) if rollback else 0,4),np.int32)
 changes=np.empty((2*len(L) if rollback else 0,2),np.int32)
 for y in range(Y-wy+1):
  n=0;b=0
  for x in range(X):
   i=x*Y+y
   reset(P,L,R,p,l,r,i,i+wy)
   for row in range(i+1,i+wy):
    for j in range(ptr[row,0],ptr[row,1]):merge(p,l,r,e[j,0],e[j,1])
   for j in range(P[i],P[i+wy]):
    if p[j]<0:
     ids[j]=n;low[n]=l[j];high[n]=r[j];n+=1
   for j in range(P[i],P[i+wy]):
    if p[j]>=0:ids[j]=ids[root(p,j)]
   st[x+1]=n
   if x>0:
    prev=-1;prev2=-1
    for row in range(i,i+wy):
     for j in range(ptr[row,1],ptr[row,2]):
      u=ids[e[j,0]];v=ids[e[j,1]]
      if prev!=u or prev2!=v:
       edge[b,0]=u;edge[b,1]=v;b+=1;prev=u;prev2=v
   et[x+1]=b
  if rollback:
   dynamic(out[:,y,:],st,et,edge,low,high,p,l,r,w,plan[0],plan[1],plan[2],log,changes,h)
  else:
   for x in range(X-wx+1):
    reset(st,low,high,p,l,r,x,x+wx)
    for j in range(et[x+1],et[x+wx]):merge(p,l,r,edge[j,0],edge[j,1])
    h[:]=-1
    for j in range(st[x],st[x+wx]):
     if p[j]<0:h[l[j]]=max(h[l[j]],r[j])
    emit(out[x,y],h,w)
 return out
def solve(x,shape,mode):
 shape=tuple(int(q) for q in shape)
 assert len(shape)==3 and all(1<=w<=n for w,n in zip(shape,x.shape)) and mode in ('tube','sheet','rollback')
 result=np.empty(tuple(n-w+1 for w,n in zip(shape,x.shape))+(3,),np.uint8)
 for a in range(3):
  order=((a+1)%3,(a+2)%3,a)
  arr=np.ascontiguousarray(x.transpose(order))
  s=tuple(shape[i] for i in order)
  if mode=='tube':v=axial(arr,s)
  else:
   plan=windows_graph((arr.shape[0],s[0])) if mode=='rollback' else (1,np.zeros(1,np.int32),np.zeros(1,np.int32))
   v=sheets(arr,s,mode=='rollback',plan)
  result[...,a]=v.transpose(np.argsort(order))
 return result
