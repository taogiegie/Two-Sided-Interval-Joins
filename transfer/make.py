import numpy as np,struct,zlib,io,hashlib
from inputs import get
from pathlib import Path
def ingest(i):
 b=Path('u%d.zip'%i).read_bytes()[:[12634294,12744868,14919547,12765348][i]]
 print(i,len(b),hashlib.sha256(b).hexdigest())
 while b[8]!=8:b=b[b.index(b'PK\x03\x04',3):]
 n,k=struct.unpack_from('<HH',b,26); print(b[30:30+n])
 v=zlib.decompressobj(-15).decompress(b[30+n+k:]).rsplit(b'\n',1)[0]
 if i==2:return np.loadtxt(io.BytesIO(v.replace(b',',b'.')),delimiter=';',skiprows=1,usecols=range(1,371))
 x=np.loadtxt(io.BytesIO(v),skiprows=int(i==1))
 if i==0:return x[:,[0,1,2,5,6,7,14,15,8,9,10,17,18,19,11,12,13,20,21,22]]
 if i==1:return x[:,3:19]
 return x[:,[a+b for a in [4,21,38] for b in range(12)]]
def diff(x):return np.array([x[a]-x[b] for a,b in [(0,1),(2,3),(0,2),(0,3),(1,2),(1,3)]])
def write(name,X,Y,id,lag):
 print(name,len(X),len(Y),flush=True)
 if len(X):np.savez(name+'.npz',X=X,Y=Y,id=id,lag=lag)
if __name__=='__main__':
 for i,key in enumerate(['motion','gas','power','pam']):
  d=ingest(i);print(d.shape)
  for N,level in [(4096,False),(8192,False),(4096,True)]:
   X=[];Y=[];id=[];lag=[];rng=np.random.default_rng(822+i)
   for t in range(0,len(d)-N,N+1):
    for j in range(0,d.shape[1]-3,4):
     x=d[t:t+N+1,j:j+4].T
     x=x[:,:N] if level else np.diff(x)
     if not np.isfinite(x).all() or min(x.std(1))<1e-9:continue
     q=len(Y);o=101+(q*79)%211
     y=x[:,o:o+N-400].copy();y+=rng.normal(size=y.shape)*.02*y.std(1)[:,None]
     lag.append(o);id.append(-1 if q%5==0 else len(X));Y.append(diff(y))
     if id[-1]>=0:X.append(diff(x))
   write(key+('raw' if level else str(N)),X,Y,id,lag)
