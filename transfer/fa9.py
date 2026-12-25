import numba
from core9 import *
import core9 as core
import faiss,threadpoolctl,numba
@njit(parallel=True,cache=True)
def vec(v,h,t0,step,n,D):
 mat=np.zeros((len(v)*n,D),np.float32)
 for f in prange(len(v)):
  for j in range(n):
   t=t0+j*step;i=f*n+j
   c=v[f,h,t];s=0.;z=0.
   for w in range(400):
    a=v[f,h,t+w]-c;s+=a;z+=a*a
   var=z-s*s/400
   if var<=.999e-12:continue
   inv=1./math.sqrt(var)
   if D==400:
    for w in range(400):mat[i,w]=(v[f,h,t+w]-c-s/400)*inv
   else:
    norm=0.
    for k in range(25):
     b=0.
     for w in range(16):b+=v[f,h,t+16*k+w]-c
     r=(b-s/25)*.25*inv;mat[i,k]=r;norm+=r*r
    mat[i,25]=math.sqrt(max(0.,1.-norm))
 return mat
@njit(parallel=True,cache=True)
def refine(x,y,h,n,k,lims,ids,D):
 keep=np.zeros(len(ids),np.uint8)
 for j in prange(len(lims)-1):
  q=j//k;t=2000+(j%k)*2001
  for i in range(lims[j],lims[j+1]):
   f=ids[i]//n;u=ids[i]%n
   if not 2400-y.shape[-1]<=u-t<=x.shape[-1]-2400:continue
   if D==26:
    s=r=ss=rr=xy=0.
    for l in range(400):
     a=x[f,h,u+l]-x[f,h,u];b=y[q,h,t+l]-y[q,h,t]
     s+=a;r+=b;ss+=a*a;rr+=b*b;xy+=a*b
    if xy-s*r/400<.9499*math.sqrt(max(0.,ss-s*s/400)*max(0.,rr-r*r/400)):continue
   keep[i]=1
 return keep
def fa(X,Y,D):
 # Use CPU flat inner-product range search on both required search edges
 n=X.shape[-1]-399;k=(Y.shape[-1]-399)//2001
 pieces=[];build=search=0.;hits=0
 for h in (0,1):
  t=clock();a=vec(X,h,0,1,n,D)
  db=faiss.IndexFlatIP(D);db.add(a);del a
  build+=clock()-t;t=clock()
  b=vec(Y,h,2000,2001,k,D)
  for start in range(0,len(b),max(1,12000000//db.ntotal) if D==26 else 256):
   size=max(1,12000000//db.ntotal) if D==26 else 256
   lims,_,ids=db.range_search(b[start:start+size],.9499)
   hits+=len(ids)
   if not len(ids):continue
   # refine expects global query rows, insert empty prefix as needed
   ll=np.pad(lims.astype('i8'),(start,0))
   idx=np.flatnonzero(refine(X,Y,h,n,k,ll,ids,D))
   if len(idx):
    q=np.searchsorted(ll,idx,side='right')-1
    pieces.append(np.column_stack([q//k,ids[idx]//n,2000+q%k*2001,ids[idx]%n]).astype('i4'))
  search+=clock()-t;del db
 return np.concatenate(pieces) if pieces else np.empty((0,4),'i4'),dict(build=build,search=search,raw=hits)
