from benchmark import *
import forest,forest_count
def go(a,ws,limit,send,name,label):
 if name=='F':return [forest.forest(a,ws,limit,True,send),[]]
 if name=='counts':return [forest_count.count(a,ws,limit,True,send),[]]
 return old(a,ws,limit,send,name,label)
r.execute=go
def test():
 meta=f('input');rng=random.Random(2202);rng.shuffle(meta)
 checks={(t['i'],t['axis']+'_'+t['w']):t['sha256'] for t in f('maps19') if int(t['n'])==128}
 for a in meta:
  for d in range(3):assert a['ax'+str(d)]==r.sha(load(a['i'],128,d))
 for n in ['TX','F']:r.warm(n,None)
 def step(i,n,rep,j):
  gc.collect()
  u=r.run(i,128,9,n,None);u.update(rep=rep,position=j)
  assert len(u['checks'])==27 and all(checks[i,k]==v for k,v in u['checks'].items())
  with open('forest.jsonl','a') as g:g.write(json.dumps(u)+'\n')
 for a in meta:
  i=a['i'];order=['TX','F'];rng.shuffle(order)
  for rep in [-1,0,1,2,3]:
   for j,n in enumerate(order[::-1 if rep in (1,3) else 1]):step(i,n,rep,j)
  print(i,flush=True)
 for a in meta:step(a['i'],'counts',-2,0)
if __name__=='__main__':test()
