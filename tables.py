"""Rebuild numerical entries in Tables 1-9 from the archived records, with no voxel downloads."""
import csv, json
from statistics import median as med
from pathlib import Path
from collections import defaultdict, Counter
from math import isclose
R=Path(__file__).resolve().parent/'records'
def read(name):return list(csv.DictReader((R/(name+'.csv')).read_text(encoding='utf-8-sig').splitlines()))
def col(rr,k):return [float(x[k]) for x in rr]
def fmt(x):return f'{x:.2f}'
def summary(x):return fmt(med(x))+' ('+fmt(min(x))+' to '+fmt(max(x))+')'
def saved(a,b):return [100*(1-y/x) for x,y in zip(a,b)]
def records(name):
 return [json.loads(s) for s in (R/(name+'.jsonl')).read_text().splitlines()]
def timings(name,count,reps,k=9):
 d=defaultdict(list); checks={}
 for z in records(name):
  if z['rep']<0 or z.get('k',k)!=k:continue
  i=z['i'];d[i,z['m']].append(z['sec'])
  assert checks.setdefault(i,z['checks'])==z['checks']
 assert len(d)==count and all(len(x)==reps for x in d.values())
 return {p:med(x) for p,x in d.items()}
assert __debug__
ids=[r['i']for r in read('input')]
assert len(set(ids))==14
def times(t,m):return [t[i,m]for i in ids]
print('Table 1. (collection, full side, start, stop) and counts')
print(Counter(tuple(x[k]for k in ('year','N','lo','hi'))for x in read('input')))
assert len(read('extra_inputs'))==3
print('2015 additional 3 x [64,320). Grosmont 1 x [0,512). See extra.py and data.py.')
print('Table 2. k, TJ, TX, AX, CCseed (s), saved (%), candidates saved (%)')
S={}
for k in (1,3,5,9):
 t=timings('confirm',56,4,k)
 base,tx,ax,cc=[times(t,m) for m in ('TJ','TX','AX','CCseed')]
 S[k]=saved(base,ax)
 x=[r for r in read('main') if int(r['k'])==k]
 for z in x:
  edges=[e for e in read('edge_counts') if int(e['k'])==k and e['i']==z['i']]
  assert len(edges)==k
  for colname in ('raw_J','total_X'):assert sum(int(e[colname]) for e in edges)==int(z[colname])
 print(k,*[f'{med(v):.4f}' for v in (base,tx,ax,cc)],fmt(med(S[k])),fmt(med(saved(col(x,'raw_J'),col(x,'total_X')))))
assert all(min(v)>0 for v in [S[9],saved(cc,ax),[a-b for a,b in zip(S[9],S[1])]])
print('Each planned test has 14 positive signs. One-sided p =',2**-14,'Holm p =',3*2**-14)
print('Table 3. group size, seconds, savings (%)')
t=timings('groups',42,3)
for m in ['G1','G3','G9']:
 a=times(t,m); print(m,f'{med(a):.4f}',summary(saved(a,times(t,'G9'))))
print('Table 4. seconds, savings (%), wins')
for key,m,n in [('matched','J*','X*'),('matched','TJ','TX'),('forest','TX','F')]:
 t=timings(key,28 if key=='forest' else 56,4)
 a,b=times(t,m),times(t,n);v=saved(a,b)
 print(m,n,f'{med(a):.4f}',f'{med(b):.4f}',summary(v),sum(x>0 for x in v))
print('Table 5. time in milliseconds')
t=timings('mini',98,2)
for m in ['PS','Cube','Column','CCseed','TJ','TX','AX']:print(m,summary([1000*v for v in times(t,m)]))
print('Table 6. CCseed, TJ, TX, AX (s), saved (%)')
for key,count in [('extra',12),('scale',4)]:
 t=timings(key,count,2)
 for i in sorted({z[0]for z in t}):
  a=[t[i,m] for m in ('CCseed','TJ','TX','AX')]
  print(i if key=='extra' else 'Grosmont',*[f'{v:.3f}' for v in a],fmt(100*(1-a[3]/a[1])))
print('Table 7. changes, absolute net, cancellation (%)')
for rule in ['origin','center']:
 a=[r for r in read('pairs') if r['n']=='128' and r['anchor']==rule]
 assert len(a)==14
 def calc(r):
  x,y,n=map(int,[r['n01'],r['n10'],r['pairs']])
  assert n==823875==sum(int(r[k])for k in ['n00','n01','n10','n11'])
  return (100*(x+y)/n,100*abs(x-y)/n,200*min(x,y)/n)
 print(rule,*map(summary,zip(*map(calc,a))))
items=read('results24')
assert len(items)==76
for x in items:
 z=json.loads((R/'maps'/(x['sample']+'_'+x['condition']+'.json')).read_text())
 assert len(z['hashes'])==27 and len(z['flags'])==216
 for m in 'JX':
  a=[dt for r,name,dt in z['times'] if r>=0 and name==m+'*']
  assert len(a)==4 and isclose(med(a),float(x[m+'_s']))
 assert isclose(float(x['saved_pct']),100*(1-float(x['X_s'])/float(x['J_s'])))
 assert isclose(float(x['flip_pct']),100*(int(x['gain'])+int(x['loss']))/15048747)
 assert isclose(float(x['center_pct']),100*(int(x['center_gain'])+int(x['center_loss']))/823875)
print('Table 8. edited, flips and savings (%)')
for k in ('base','minus','plus','erode','dilate'):
 a=[x for x in items if x['source']=='old' and x['condition']==k]
 assert len(a)==14
 print(k,fmt(med(col(a,'vox_pct'))),summary(col(a,'flip_pct')),summary(col(a,'saved_pct')))
print('Table 9. pore, span, centered change (%), J and X (s), saving (%)')
a=[x for x in items if x['source']=='new']
for r in a:
 print(r['sample'],*[f"{float(r[k]):.4f}" if k.endswith('_s')else fmt(float(r[k]))for k in ['phi_pct','span_pct','center_pct','J_s','X_s','saved_pct']])
print('External saving (%)',summary(col(a,'saved_pct')))
print('Additional checks')
s=records('stress')
assert len(s)==876 and sum(x['outputs']for x in s)==3448584
assert sum(len(json.loads(p.read_text()))for p in (R/'fields').glob('*.json'))==280
assert len(read('coverage'))==378
print('876 stress bands, 280 field realizations and 378 original map records.')
