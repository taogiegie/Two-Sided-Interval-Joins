"""Single-device benchmark. One process owns GPU. Each exact result is a sorted tuple with reduced rational score."""
import os
for k in 'OPENBLAS_NUM_THREADS OMP_NUM_THREADS MKL_NUM_THREADS NUMBA_NUM_THREADS'.split():os.environ[k]='1'
os.environ['NVIDIA_TF32_OVERRIDE']='0'
import argparse,sys,json,time,hashlib,platform
from pathlib import Path
from fractions import Fraction
from time import perf_counter as clock
import numpy as np
import verify400 as v
from driver import Driver,transform,scan
from compile_gpu import compile_kernels
def digest(b):return hashlib.sha256(b).hexdigest()
def verify_job(task):
 i,t,k,z=task
 v.T=t;v.K=k
 ans,n,meta=v.solve(source,v.Exact(Y[i]),z.tolist())
 return [(int(i),int(f),int(d),int(h),int(l),int(r),str(Fraction(int(a),int(b)))) for f,d,h,l,r,a,b in ans],n,meta['fallback']
def exact(z,t,k,pool=None):
 assert z.ndim==2 and z.shape[1]==4
 if len(z):assert z.min()>=0 and z[:,0].max()<len(Y) and z[:,1].max()<len(X) and z[:,2].max()<=Y.shape[-1]-400 and z[:,3].max()<=X.shape[-1]-400
 z=z[z[:,0].argsort(kind='stable')]
 ii=np.searchsorted(z[:,0],np.arange(len(Y)+1))
 jobs=[(i,t,k,z[ii[i]:ii[i+1],1:]) for i in range(len(Y)) if ii[i+1]>ii[i]]
 out=[];valid=fall=0
 for part,n,fb in (map(verify_job,jobs) if pool is None else pool.imap_unordered(verify_job,jobs)):
  out.extend(part);valid+=n;fall+=fb
 return sorted(out),valid,fall
def warm():
 a=np.random.default_rng(6).normal(size=(6,4200));u=v.Exact(a);v.solve([u],u,[(0,0,0)]);v.gap_bounds(a[0],a[0])
def data(path,n,q):
 global X,Y,source
 with np.load(path,allow_pickle=False) as a:
  X=np.ascontiguousarray(a['X'][:n or None]);Y=np.ascontiguousarray(a['Y'][:q or None])
 for a in (X,Y):
  assert a.dtype==np.float64 and np.isfinite(a).all() and a.shape[1]==6 and a.shape[2]>=2400 and np.max(np.abs(a))<=1e12
 source=[v.Exact(a) for a in X]
 return dict(dataset=Path(path).stem,nx=len(X),ny=len(Y),N=X.shape[-1],M=Y.shape[-1],x=digest(X),y=digest(Y))
def reference(f):
 return sorted(tuple(a) for a in json.loads(Path(f).read_bytes()) if a[0]<len(Y) and a[1]<len(X))
def version(g,b):
 return dict(device=g.name,platform=platform.platform(),python=sys.version.split()[0],numpy=np.__version__,kernels=b)
def append(file,row):
 with open(file,'a',encoding='utf8') as fd:print(json.dumps(row),file=fd)
def ablate(a):
 info=data(a.data,a.n,a.q);warm()
 dest=Path(a.out);dest.mkdir(exist_ok=True,parents=True)
 g=Driver();b=compile_kernels(g,False)
 methods=['Grid:0']+['Strip:'+str(j) for j in [0,1,3,7,15,31]]+[s+':7' for s in ['Fine','Linear','Cluster','Left','Right']]
 src=transform(g,X,400);qry=transform(g,Y,400)
 cnt=g.alloc(8);buf=g.alloc(a.cap*16);g.call('cuCtxSynchronize')
 for tau in a.tau:
  file=dest/('%s_%dx%d_t%d.jsonl'%(info['dataset'],len(X),len(Y),tau))
  if file.exists():raise ValueError('Use a fresh output folder: '+str(file))
  ref=reference(a.truth) if a.truth and tau==95 else None
  meta=dict(**info,**version(g,b),W=400,K=2001,tau=tau,scope='resident candidates D2H included',reps=a.reps,prior=ref is not None)
  seen={};basecount={}
  for rep in range(a.reps+1):
   perm=methods.copy()
   if rep:np.random.default_rng(700+rep).shuffle(perm)
   for name in perm:
    m,h=name.split(':');h=int(h)
    g.call('cuCtxSynchronize');t=clock()
    z=scan(g,m,400,2001,tau,src,qry,len(X),len(Y),X.shape[-1],Y.shape[-1],cnt,buf,a.cap,h)
    g.call('cuCtxSynchronize');elapsed=clock()-t
    key=digest(z[np.lexsort(z.T[::-1])])
    if not rep:
     t=clock(); ans,valid,fb=exact(z,tau,2001);check=clock()-t
     if ref is None:
      ref=ans;file.with_suffix('.hits').write_text(json.dumps(ref))
     if ref!=ans:raise ValueError((file,name,'output disagreement',len(ref),len(ans)))
     seen[name]=(key,len(z),digest(repr(ans).encode()),len(ans),valid,fb)
     print(file.stem,name,len(z),len(ans),round(check,3),flush=True)
    k,n,d,hits,valid,fb=seen[name]
    assert (k,n)==(key,len(z))
    append(file,dict(**meta,rep=rep,method=name,candidates=n,ms=elapsed*1000,exact_once_s=check if rep==0 else None,z_sha=k,digest=d,hits=hits,passing=valid,fallback=fb))
 g.free()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('data');p.add_argument('out')
 p.add_argument('--truth');p.add_argument('--n',type=int,default=0);p.add_argument('--q',type=int,default=0);p.add_argument('--reps',type=int,default=7);p.add_argument('--cap',type=int,default=4000000)
 p.add_argument('--tau',type=int,nargs='+',default=[95]);ablate(p.parse_args())
