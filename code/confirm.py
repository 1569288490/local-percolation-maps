from run import *
from rocks import rocks
from random import Random
import csv
def schedule():
 jobs=[(x,k) for x in rocks for k in (1,3,5,9)]
 rng=Random(1919);rng.shuffle(jobs)
 for i,k in jobs:
  order=['TJ','CCseed','AX','TX'];rng.shuffle(order)
  yield i,k,order
def main():
 meta=list(csv.DictReader(open('input.csv')))
 for t in meta:
  for ax in range(3):assert t['ax'+str(ax)]==sha(inputs(t['i'],128,ax))
 seen={};done=set();fn='confirm.jsonl'
 def check(a):
  i,k,m=a['i'],a['k'],a['m']
  for key,h in a['checks'].items():assert seen.setdefault((i,key),h)==h,(i,k,m,key)
  if 'rep' in a:done.add((i,k,m,a['rep']))
 for r in rows(fn):check(r)
 lab=library('CCseed')
 for m in ('CCseed','AX','TX','TJ'):warm(m,lab)
 for i,k,order in schedule():
  if all((i,k,m,rep) in done for m in order for rep in range(4)):continue
  for m in order:check(run(i,128,k,m,lab))
  for rep in range(4):
   for j,m in enumerate(order[rep:]+order[:rep]):
    if (i,k,m,rep) in done:continue
    gc.collect();a=run(i,128,k,m,lab)
    a.update(rep=rep,position=j)
    check(a);log(fn,a)
if __name__=='__main__':main()
