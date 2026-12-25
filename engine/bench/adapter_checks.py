"""CPU reference only. Does not import cuVS or claim GPU measurements."""
import experiment as b, external as ex
import numpy as np, json,sys
from pathlib import Path
class Flat:
 @staticmethod
 def build(db,metric):
  assert metric=='inner_product'
  return db
 @staticmethod
 def search(idx,q,k):
  scores=q@idx.T
  ids=np.argpartition(-scores,k-1,axis=1)[:,:k]
  return np.take_along_axis(scores,ids,axis=1),ids
def pair(q,db,metric):
 assert metric=='inner_product';return q@db.T
lib=(Flat,pair)
def simulate(X,Y,mode):
 N=X.shape[-1];M=Y.shape[-1];n=N-399;g=(M-399)//2001
 stats={'knn_calls':0,'saturated':0,'dense_fallback_rows':0}
 parts=[]
 for h in range(2):
  y=ex.windows(np,Y[:,h],True)
  for i in range(0,len(X),3):
   db=ex.windows(np,X[i:i+3,h],False)
   for j in range(0,len(y),7):
    for r,f in ex.hits(np,lib,db,y[j:j+7],mode,stats,db):
     parts.append(ex.positions(np,r,f,i,j,n,g,N,M))
 Z=np.concatenate(parts)
 key=b.digest(Z[np.lexsort(Z.T[::-1])])
 ans,_,_=b.exact(Z,95,2001)
 return key,ans,len(Z),stats
def test(base,truth):
 ex.check(np,lib)
 print(json.dumps(dict(test='1297-saturation-and-0.9499-float32-neighbors',backend='NumPy',status='pass')))
 for name,side in [('autumn',16),('eegcheck',6),('eegnext',6)]:
  b.data(base/(name+'.npz'),side,side)
  ref=b.reference(truth/('stream_'+name+'.hits'))
  z=None
  for mode in ['cuVSrange','cuVSflat']:
   key,ans,n,s=simulate(b.X,b.Y,mode)
   assert ans==ref and (z is None or key==z)
   z=key
   print(json.dumps(dict(test=name,backend='NumPy',simulated=mode,side=side,candidates=n,digest=b.digest(repr(ans).encode()),hits=len(ans),**s)))
if __name__=='__main__':test(Path(sys.argv[1]),Path(sys.argv[2]))
