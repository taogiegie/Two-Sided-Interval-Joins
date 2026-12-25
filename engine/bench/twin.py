"""Keep the checkpoint expansion and final scoring code identical. Only the GPU rejection schedule changes."""
import suite as s
from suite import b, argparse
import gc,json,os
def run():
 p=argparse.ArgumentParser()
 p.add_argument('data');p.add_argument('truth');p.add_argument('out');p.add_argument('--n',type=int,default=0);p.add_argument('--workers',type=int,default=1);p.add_argument('--reps',type=int,default=5);p.add_argument('--cap',type=int,default=4000000)
 a=p.parse_args()
 info=b.data(a.data,a.n,a.n);ref=b.reference(a.truth)
 folder=b.Path(a.out);folder.mkdir(parents=True,exist_ok=True)
 out=folder/(info['dataset']+'_%dx%d.jsonl'%(len(b.X),len(b.Y)))
 if out.exists():raise FileExistsError(out)
 b.warm();pool=s.mp.get_context('fork').Pool(a.workers) if a.workers>1 else None
 try:
  g=s.Driver();kern=s.compile_kernels(g,False)
  meta={**info,**b.version(g,kern),'W':400,'K':2001,'tau':95,'workers':a.workers,'reps':a.reps,'verification':'fixed checkpoint expansion, same code for every path'}
  for rep in range(a.reps+1):
   order=['Grid','Strip0','Strip7','Strip31']
   if rep:b.np.random.default_rng(rep+409).shuffle(order)
   for m in order:
    gc.collect();g.call('cuCtxSynchronize');start=b.clock()
    z,stages=s.candidates(g,m,a);mid=b.clock()
    ans,n,fb=s.finish(z,True,pool);end=b.clock()
    assert ans==ref
    row=dict(**meta,**stages,method=m,rep=rep,hits=len(ans),passing=n,fallback=fb,digest=b.digest(repr(ans).encode()),candidates=len(z),total=end-start,candidate=mid-start,verify=end-mid)
    b.append(out,row);print(out.stem,rep,m,len(z),len(ans),round(end-start,4),flush=True)
 finally:
  if pool:pool.close();pool.join()
if __name__=='__main__':run()
