import sys,os,json,math,hashlib,time,multiprocessing as mp,importlib
from pathlib import Path
from time import perf_counter as clock
from fractions import Fraction
import numpy as np
from gpu9 import recenter,p
from itertools import product
Ws=[128,256,400,800];Ks=[501,1001,2001,3001];Ts=[90,95,99]
mods={w:importlib.import_module('verify%d'%w) for w in Ws}
ref8=[(400,2001,95),(128,501,90),(256,1001,95),(400,501,95),(400,2001,90),(400,2001,99),(800,1001,95),(800,3001,95)]
base=[(400,2001,95)]
P=p.P
def warm():
 for w,m in mods.items():
  v=np.random.default_rng(w).normal(size=(6,4200));x=m.Exact(v)
  m.solve([x],x,[(0,0,0)])
  m.gap_bounds(v[0],v[0])
def driver():
 os.chdir('G');g=p.Driver();os.chdir('..')
 for w in Ws:
  mod=P();g.call('cuModuleLoadData',p.ct.byref(mod),Path('filter%d.cubin'%w).read_bytes())
  for f in ('stats','Quick','Cert','Grid','Strip'):
   h=P();g.call('cuModuleGetFunction',p.ct.byref(h),mod,f.encode());g.func[f+str(w)]=h
 return g
def verify(job):
 w,k,t,i,z=job;m=mods[w];m.K=k;m.T=t
 if not src.get(w):src[w]=[m.Exact(a) for a in X]
 a,n,metrics=m.solve(src[w],m.Exact(Y[i]),z.tolist())
 return [(int(i),int(f),int(d),int(h),int(l),int(r),str(Fraction(int(v),int(b)))) for f,d,h,l,r,v,b in a],n,metrics['fallback']
def finish(pool,w,k,t,z):
 if not len(z):return [],0,0
 assert z.min()>=0 and z[:,0].max()<len(Y) and z[:,1].max()<len(X) and z[:,2].max()<=Y.shape[2]-w and z[:,3].max()<=X.shape[2]-w
 z=z[z[:,0].argsort(kind='stable')]
 ii=np.searchsorted(z[:,0],np.arange(len(Y)+1))
 jobs=[(w,k,t,i,z[ii[i]:ii[i+1],1:]) for i in range(len(Y)) if ii[i+1]>ii[i]]
 ans=[];valid=fb=0
 for hits,n,f in pool.imap_unordered(verify,jobs):
  ans+=hits;valid+=n;fb+=f
 return sorted(ans),valid,fb
def transform(g,V,w):
 a,shift=recenter(V,True)
 raw=g.push(a);small=g.alloc(a.size*4);m=g.alloc(a.size*16)
 g.run('stats'+str(w),(a.shape[1]+127)//128,len(a),128,raw,m,a.shape[1],small)
 return small,m
def scan(g,mode,w,k,t,xx,yy,nx,ny,N,M,cnt,out,cap,tests=7):
 g.call('cuMemsetD8_v2',cnt,0,p.ct.c_size_t(8))
 size=N-w+1 if mode in ['Grid','Strip'] else N+M-2*(k+w-1)+1
 g.run(mode+str(w),(size+127)//128,nx*min(ny,65535//nx),128,xx[0],yy[0],xx[1],yy[1],nx,ny,N,M,k,t,tests,cap,cnt,out,gridz=(ny+65535//nx-1)//(65535//nx))
 j=int(g.pull(cnt,1,'i8')[0])
 if j>cap:raise OverflowError(j)
 return g.pull(out,(j,4))
def gemm(X,Y,w,k,t):
 import torch
 torch.backends.cuda.matmul.allow_tf32=False
 def windows(v,q):
  a=torch.as_tensor(v.copy(),device='cuda')
  if q:a=a[:,k-1:].unfold(1,w,k)
  else:a=a.unfold(1,w,1)
  a=a-a[...,:1];a.sub_(a.mean(-1,keepdim=True));a.div_(a.norm(dim=-1,keepdim=True).clamp_min_(1.e-6))
  return a.flatten(0,1).float()
 N=X.shape[-1];M=Y.shape[-1];n=N-w+1;s=(M-w+1)//k
 parts=[]
 for h in [0,1]:
  b=windows(Y[:,h],True)
  c=max(1,min(len(X),240000000//w//n))
  for i in range(0,len(X),c):
   a=windows(X[i:i+c,h],False);step=max(1,135000000//len(a))
   for j in range(0,len(b),step):
    r,f=torch.where(torch.mm(b[j:j+step],a.T)>t/100.-.0001)
    if not len(r):continue
    r=r+j;u=f%n;y=k-1+r%s*k;z=torch.stack([r//s,i+f//n,y,u],1)
    parts.append(z[((u-y)>=k+w-1-M)&((u-y)<=N-k-w+1)].int().cpu().numpy())
   del a
 torch.cuda.synchronize()
 return np.concatenate(parts) if parts else np.empty((0,4),'i4')
def digest(a):return hashlib.sha256(a).hexdigest()
def load(name,limit):
 global src,X,Y
 with np.load(name+'.npz') as v:X=v['X'][:limit or None];Y=v['Y'][:limit or None]
 for a in [X,Y]:
  assert a.dtype==np.float64 and a.flags.c_contiguous and a.shape[1]==6 and len(a)<=32767 and a.shape[2]<=1000000 and a.size<2**31 and np.isfinite(a).all() and np.abs(a).max()<=1e12
 src={};print(name,X.shape,Y.shape)
 return dict(dataset=name,nx=len(X),ny=len(Y),N=X.shape[2],M=Y.shape[2],x=digest(X),y=digest(Y),limit=limit)
def prior(name,limit):return None
def main():
 tag,name,n,what,r,methods=sys.argv[1:];n=int(n);methods=methods.split(',');r=int(r)
 info=load(name,n);orig=prior(name,n);N=info['N'];M=info['M'];nx=len(X);ny=len(Y)
 configs={'sweep':list(product(Ws,Ks,Ts)),'eight':ref8,'base':base,'axes':base+[(w,2001,95) for w in [128,256,800]]+[(400,k,95) for k in [501,1001,3001]]+[(400,2001,t) for t in [90,99]]}[what]
 warm()
 with mp.get_context('fork').Pool(19) as pool:
  g=driver()
  if 'GEMM' in methods:gemm(X[:1],Y[:1],128,501,95)
  for ix,(w,k,t) in enumerate(configs):
   if min(N,M)<w+k-1:continue
   assert 501<=k<=3001 and w in Ws and t in Ts
   ref=orig if (w,k,t)==base[0] else None
   scale=nx*ny*(N+M-2*(w+k-1)+1)
   for rep in range(r+1):
    j=(ix+rep)%len(methods)
    for mode in methods[j:]+methods[:j]:
     t0=clock()
     if mode=='GEMM':
      s=t0;z=gemm(X,Y,w,k,t)
     else:
      xx=transform(g,X,w);yy=transform(g,Y,w);cap=16000000;cnt=g.alloc(8);out=g.alloc(cap*16)
      g.call('cuCtxSynchronize');s=clock()
      z=scan(g,mode,w,k,t,xx,yy,nx,ny,N,M,cnt,out,cap)
     end=clock();g.free()
     v=clock();a,l,fb=finish(pool,w,k,t,z);vt=clock()-v
     if ref is not None and ref!=a:
      print('MISMATCH',w,k,t,mode,rep,len(a),len(ref),list(set(ref)-set(a))[:2],list(set(a)-set(ref))[:2]);raise ValueError
     if rep==0 and mode==methods[j]:
      ref=a
      Path(f'res/{tag}_{w}_{k}_{t}.hits').write_text(json.dumps(a))
     row=dict(**info,W=w,K=k,tau=t,rep=rep,method=mode,hits=len(a),digest=digest(repr(a).encode()),lags=scale,setup=s-t0,kernel=end-s,candidate=end-t0,verify=vt,total=end-t0+vt,probes=len(z),passing=l,fallback=fb)
     with open('res/'+tag+'.jsonl','a') as f:print(json.dumps(row),file=f)
     print(w,k,t,rep,mode,len(a),len(z),round(row['total'],5))
if __name__=='__main__':main()

