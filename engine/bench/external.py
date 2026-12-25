"""cuVS exhaustive flat adapter for a threshold join. No fixed top-k cutoff.
Only imported for the Linux arm. A portable backend for the adapter tests is separate.
"""
import os, time, numpy as np
from time import perf_counter as clock
W=400;K=2001;CUT=np.float32(.95-1.e-4)
def windows(xp,a,query):
 x=xp.asarray(a.copy(),dtype=xp.float64)
 if query:x=x[:,K-1:]
 y=xp.lib.stride_tricks.as_strided(x,shape=(len(x),x.shape[1]-W+1,W),strides=(x.strides[0],x.strides[1],x.strides[1]))
 if query:y=y[:,::K]
 y=y-y[...,:1]
 y-=y.mean(axis=-1,keepdims=True)
 d=xp.sqrt(xp.sum(y*y,axis=-1,keepdims=True))
 y/=xp.maximum(d,1.e-6)
 return xp.ascontiguousarray(y.reshape(-1,W),dtype=xp.float32)
def hits(xp,lib,db,q,mode,stats,index=None):
 # No truncation on ties. Do not trust the ordering of the top k.
 if mode=='cuVSflat':
  left=xp.arange(len(q))
  for k in [64,256,1024]:
   k=min(k,len(db))
   ask=xp.ascontiguousarray(q[left])
   if xp is not np:xp.cuda.get_current_stream().synchronize()
   scores,labels=lib[0].search(index,ask,k)
   scores=xp.asarray(scores);labels=xp.asarray(labels)
   assert scores.shape==(len(left),k)
   passed=scores>=CUT
   sat=passed.all(axis=1) if k<len(db) else xp.zeros(len(left),dtype=bool)
   i,j=xp.where(passed & ~sat[:,None])
   yield left[i],labels[i,j]
   stats['knn_calls']+=1
   left=left[sat]
   stats['saturated']+=len(left)
   if not len(left):return
  stats['dense_fallback_rows']+=len(left)
  q=xp.ascontiguousarray(q[left])
 if mode=='GEMM':s=q@db.T
 else:
  if xp is not np:xp.cuda.get_current_stream().synchronize()
  s=xp.asarray(lib[1](q,db,metric='inner_product'))
 i,j=xp.where(s>=CUT)
 yield (left[i] if mode=='cuVSflat' else i),j
def positions(xp,r,f,offset,j,n,g,N,M):
 r=r+j;t=K-1+r%g*K;u=f%n;d=u-t
 good=(d>=K+W-1-M)&(d<=N-K-W+1)
 return xp.stack([r//g,offset+f//n,t,u],axis=1)[good].astype(xp.int32)
def init():
 import cupy as cp
 from cuvs.neighbors import brute_force
 from cuvs.distance import pairwise_distance
 return cp,(brute_force,pairwise_distance)
def gpu_check():
 from importlib.metadata import version
 cp,lib=init()
 assert os.environ['NVIDIA_TF32_OVERRIDE']=='0'
 # Check positive inner products, distance ties, saturation and cutoff sentinels.
 check(cp,lib)
 return dict(cuvs=version('cuvs-cu12'),cupy=cp.__version__,runtime=cp.cuda.runtime.runtimeGetVersion(),driver=cp.cuda.runtime.driverGetVersion())
def check(xp,lib):
 db=xp.zeros((1297,W),dtype=xp.float32)
 db[:1167,0]=1;db[1167:,1]=1
 q=xp.zeros((3,W),dtype=xp.float32);q[0,0]=1;q[1,1]=1;q[2,2]=1
 if xp is not np:xp.cuda.get_current_stream().synchronize()
 for mode in ['cuVSflat','cuVSrange','GEMM']:
  ctr=dict(knn_calls=0,saturated=0,dense_fallback_rows=0)
  index=lib[0].build(db,metric='inner_product') if mode=='cuVSflat' else None
  found=list(hits(xp,lib,db,q,mode,ctr,index))
  ids=xp.concatenate([a*len(db)+b for a,b in found])
  assert len(ids)==len(db) and bool(xp.all(xp.sort(ids)==xp.concatenate([xp.arange(1167),xp.arange(1167,1297)+1297])))
  if mode=='cuVSflat':assert ctr['dense_fallback_rows']==1
 # d=400 and q=e0 make each dot product a single exactly representable product.
 cut=np.float32(CUT)
 vals=np.array([np.nextafter(cut,np.float32(-1)),cut,np.nextafter(cut,np.float32(2)),np.float32(.95),np.float32(-.95)],np.float32)
 db=xp.zeros((128,W),dtype=xp.float32);db[:len(vals),0]=xp.asarray(vals)
 q=xp.zeros((1,W),dtype=xp.float32);q[0,0]=1
 if xp is not np:xp.cuda.get_current_stream().synchronize()
 for mode in ['cuVSflat','cuVSrange','GEMM']:
  ctr=dict(knn_calls=0,saturated=0,dense_fallback_rows=0)
  idx=lib[0].build(db,metric='inner_product') if mode=='cuVSflat' else None
  found=list(hits(xp,lib,db,q,mode,ctr,idx))
  ids=xp.concatenate([j for i,j in found])
  assert len(ids)==3 and bool(xp.all(xp.sort(ids)==xp.arange(1,4))), (mode,'cutoff mismatch')
def search(X,Y,mode,block):
 cp,lib=init()
 sync=cp.cuda.runtime.deviceSynchronize
 N=X.shape[-1];M=Y.shape[-1];n=N-W+1;g=(M-W+1)//K
 tags=dict(knn_calls=0,saturated=0,dense_fallback_rows=0)
 step=max(1,block//n);src=[]
 sync();ts=clock()
 for e in range(2):
  for i in range(0,len(X),step):
   db=windows(cp,X[i:i+step,e],False)
   sync()
   idx=lib[0].build(db,metric='inner_product') if mode=='cuVSflat' else None
   src.append((e,i,db,idx))
 sync();t1=clock()
 qry=[windows(cp,Y[:,e],True) for e in (0,1)]
 sync();t2=clock();out=[]
 for e,i,db,idx in src:
  q=qry[e];chunk=max(1,48000000//len(db))
  for j in range(0,len(q),chunk):
   for r,f in hits(cp,lib,db,q[j:j+chunk],mode,tags,idx):
    if not len(r):continue
    z=positions(cp,r,f,i,j,n,g,N,M)
    out.append(cp.asnumpy(z))
 sync()
 Z=np.concatenate(out) if out else np.zeros((0,4),np.int32)
 t3=clock()
 del src,db,idx,qry,q
 sync();t4=clock()
 return Z,dict(**tags,source=t1-ts,query=t2-t1,probe=t3-t2,release=t4-t3,block=block,margin=.0001)

