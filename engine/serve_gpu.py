"""Six non-overlapping fresh query batches. Rebuild once per repeat. Linux only.
Monolithic index variants give cuVS more memory than the 200k-block control.
+Sieve applies this paper's CUDA filter to external witnesses on device.
"""
import sys, ctypes as ct, gc, argparse, json, os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'bench'))
import suite as s, experiment as b, external as ex, packet as pk
from driver import Driver,transform,scan
from time import perf_counter as now
import numpy as np
CAP=4000000
METHODS=['cuVSflat-200k','cuVSflat','cuVSrange','GEMM','cuVSflat+Sieve','cuVSrange+Sieve','GEMM+Sieve','Strip7','Strip31','Grid']
def series(g,name,meta,ref,log,pool):
 X=b.X;Y=b.Y
 N=X.shape[-1];M=Y.shape[-1];step=len(Y)//6
 assert step*6==len(Y)
 strip=name.startswith('Strip') or name=='Grid'
 hybrid='+' in name
 core=name.split('+')[0].split('-')[0]
 cp,lib=ex.init()
 def sync():g.call('cuCtxSynchronize');return now()
 gc.collect();start=sync()
 if strip or hybrid:
  xx=transform(g,X,400)
  cnt=g.alloc(16);out=g.alloc(CAP*16)
 if not strip:
  n=N-399
  width=max(1,200000//n) if '-200k' in name else len(X)
  src=[]
  for e in range(2):
   for i in range(0,len(X),width):
    db=ex.windows(cp,X[i:i+width,e],False)
    sync()
    idx=lib[0].build(db,metric='inner_product') if core=='cuVSflat' else None
    src.append((e,i,db,idx))
 mark=len(g.ptrs)
 built=sync()-start
 for k in range(6):
  lo=step*k; hi=lo+step
  truth=[r for r in ref if lo<=r[0]<hi]
  y=Y[lo:hi]
  stats=dict(knn_calls=0,saturated=0,dense_fallback_rows=0)
  ts=sync()
  if strip or hybrid:yy=transform(g,y,400)
  if strip:
   z=scan(g,'Grid' if name=='Grid' else 'Strip',400,2001,95,xx,yy,len(X),len(y),N,M,cnt,out,CAP,0 if name=='Grid' else int(name[5:]))
   prior=len(z)
  else:
   qry=[ex.windows(cp,y[:,e],True) for e in (0,1)]
   chunks=[];prior=0
   for e,i,db,idx in src:
    q=qry[e]
    chunk=max(1,(48000000 if '-200k' in name else 384000000)//len(db))
    for j in range(0,len(q),chunk):
     for r,f in ex.hits(cp,lib,db,q[j:j+chunk],core,stats,idx):
      if not len(r):continue
      a=ex.positions(cp,r,f,i,j,n,(M-399)//2001,N,M)
      prior+=len(a)
      if not len(a):continue
      if hybrid:
       assert len(a)<=CAP and a.flags.c_contiguous and a.dtype==cp.int32
       sync()
       g.call('cuMemsetD8_v2',cnt,0,ct.c_size_t(8))
       g.run('sieve',(len(a)+127)//128,1,128,xx[0],yy[0],xx[1],yy[1],N,M,e,ct.c_void_p(a.data.ptr),len(a),cnt,out)
       count=int(g.pull(cnt,1,'i8')[0]);assert 0<=count<=len(a)
       if count:chunks.append(g.pull(out,(count,4)))
      else:chunks.append(cp.asnumpy(a))
   z=np.concatenate(chunks) if chunks else np.zeros((0,4),np.int32)
   del qry,q
  pk.trim(g,mark)
  assert not len(z) or (z[:,0].min()>=0 and z[:,0].max()<step)
  z[:,0]+=lo
  mid=sync()
  ans,valid,fb=s.finish(z,False,pool)
  end=now()
  assert ans==truth,(name,lo,len(ans),len(truth))
  b.append(log,dict(**meta,method=name,batch=k,lo=lo,hi=hi,source=built,query_probe=mid-ts,verify=end-mid,total=end-ts,prior=prior,candidates=len(z),hits=len(ans),passing=valid,fallback=fb,digest=b.digest(repr(ans).encode()),**stats))
 g.free()
 print(meta['dataset'],meta['rep'],name,round(built,3),round(now()-start,3),flush=True)
def main():
 p=argparse.ArgumentParser();p.add_argument('dataset');p.add_argument('dest',type=Path);p.add_argument('--n',type=int,default=0);p.add_argument('--reps',type=int,default=5);args=p.parse_args()
 info=b.data(Path('inputs')/(args.dataset+'.npz'),args.n,args.n)
 ref=b.reference(Path('inputs')/('stream_'+args.dataset+'.hits'))
 args.dest.mkdir(exist_ok=True,parents=True);log=args.dest/(args.dataset+'.jsonl');assert not log.exists()
 b.warm()
 with s.mp.get_context('fork').Pool(16) as pool:
  g=Driver();kernel=s.compile_kernels(g,True)
  meta={**info,**b.version(g,kernel),**ex.gpu_check(),'workers':16,'reps':args.reps,'W':400,'K':2001,'tau':95}
  for rep in range(args.reps+1):
   names=METHODS.copy()
   if rep:np.random.default_rng(928+rep).shuffle(names)
   for name in names:series(g,name,dict(**meta,rep=rep),ref,log,pool)
if __name__=='__main__':main()
