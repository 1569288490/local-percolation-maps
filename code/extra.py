from run import *
from rocks import rocks,h
import csv,io,zipfile,gzip
def sub(meta):
 z=Path('ImagesICPSC2015.zip')
 assert sha(z)==h[2015]
 with zipfile.ZipFile(z) as f:
  with gzip.GzipFile(fileobj=io.BytesIO(f.read(meta['file'].replace('.mhd','.raw.gz')))) as g:
   g.seek(64000000)
   a=np.empty((256,256,256),bool)
   for j in range(0,256,16):
    a[j:j+16]=np.frombuffer(g.read(16000000),'u1').reshape(16,1000,1000)[:,64:320,64:320]==0
 return a
def main():
 meta=list(csv.DictReader(open('input.csv')))[-3:]
 ids=[]
 for t in meta:
  s=now();a=sub(t);nm=t['i']
  z=[nm,hashlib.sha256(a.tobytes()).hexdigest(),a.mean(),now()-s];s=now()
  for ax in range(3):np.packbits(a.transpose(layout(ax)),axis=-1).tofile(inputs(nm,256,ax))
  ids.append(z+[now()-s]+[sha(inputs(nm,256,ax)) for ax in range(3)])
  del a
 with open('extra_inputs.csv','w',newline='') as f:
  w=csv.writer(f);w.writerow('i raw phi decode_s pack_s ax0 ax1 ax2'.split());w.writerows(ids)
 order=['CCseed','TJ','AX','TX'];fn='extra.jsonl';ref={};lab=library('CCseed')
 for m in order:warm(m,lab)
 done={(a['i'],a['m'],a['rep']) for a in rows(fn)}
 for r in rows(fn):ref[r['i']]=r['checks']
 for l,t in enumerate(meta):
  i=t['i'];o=order[l:]+order[:l]
  for rep in range(2):
   for j,m in enumerate(o[::1 if rep==0 else -1]):
    if (i,m,rep) in done:continue
    gc.collect();a=run(i,256,9,m,lab);a.update(rep=rep,position=j)
    assert a['checks']==ref.setdefault(i,a['checks'])
    log(fn,a)
 from audit import point,raw,checkinputs
 with open('extra_points.csv','w',newline='') as f:
  w=csv.writer(f);w.writerow('i n w a b c axis0 axis1 axis2'.split())
  for t,record in zip(meta,ids):
   a=raw(dict(t,lo='64',hi='320',raw=record[1]));checkinputs(t['i'],a);point(t['i'],a,w)
if __name__=='__main__':main()
