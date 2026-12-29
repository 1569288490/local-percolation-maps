import itertools,json
from pathlib import Path
def blocks(es,vs):
 comps=[{v} for v in sorted(vs)]
 for i,j in es:
  if i not in vs or j not in vs:continue
  a=next(k for k in comps if i in k);b=next(k for k in comps if j in k)
  if a!=b:a.update(b);comps.remove(b)
 return frozenset(frozenset(x)for x in comps)
def test():
 U=[(i,j) for layer in range(2)for i in (2*layer,2*layer+1) for j in (2*layer+2,2*layer+3)]
 intervals=[set(range(2*a,2*b))for a,b in [(0,1),(1,2),(2,3),(0,2),(1,3),(0,3)]]
 lower={};best={};count=good=tests=0
 for pattern in itertools.product(range(3),repeat=len(U)):
  G=tuple(e for e,x in zip(U,pattern) if x)
  H=tuple(e for e,x in zip(U,pattern) if x==2)
  ok=[blocks(G,v)==blocks(H,v) for v in intervals]
  assert all(ok)==all(ok[3:5]);count+=1
  lower[G]=sum(len(v)-len(blocks(G,v)) for v in intervals[3:5])
  if all(ok):
   best[G]=min(best.get(G,9),len(H));good+=1
   for k in range(8):
    def p(i):return i-1 if i%2 and k&(1<<(i//2)) else i
    def remap(es):return {(p(i),p(j)) for i,j in es}
    a,b=remap(G),remap(H)
    for v in intervals[3:]:
     vs={p(i) for i in v}
     assert blocks(a,vs)==blocks(b,vs)
    tests+=1
 assert lower==best and len(lower)==256
 d=dict(graphs=len(lower),pairs=count,sufficient=good,contracted=tests)
 print(d);Path('graphs.json').write_text(json.dumps(d))
if __name__=='__main__':test()
