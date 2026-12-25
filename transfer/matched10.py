"""Full autumn. All candidates traverse the A10 verifier. One GPU job or CPU front end at a time."""
import numba
from bench10 import *
import bench10 as b
import fa9,numba,threadpoolctl
from ms9.adapter import _Worker
from concurrent.futures import ThreadPoolExecutor
def main():
 if sys.argv[1].startswith("FA"): os.environ["NUMBA_NUM_THREADS"]=str(numba.config.NUMBA_NUM_THREADS)
 m=sys.argv[1];name='autumn'
 info=load(name,0);X=b.X;Y=b.Y
 ref=list(map(tuple,json.loads(Path('res/stream_autumn.hits').read_bytes())))
 warm()
 with mp.get_context('fork').Pool(19) as pool:
  if m.startswith('MS'):
   workers=int(m[2:]);cuts=np.linspace(0,len(X),workers+1,dtype=int)
   ex=ThreadPoolExecutor(workers);workers_list=list(ex.map(_Worker,range(workers)))
   def shard(i):
    z,meta=workers_list[i].batch(X[cuts[i]:cuts[i+1]],Y)
    z[:,1]+=cuts[i]
    return z,meta
   def run():
    r=list(ex.map(shard,range(workers)))
    return np.concatenate([z for z,_ in r]),[p for _,p in r]
  else:
   dim=int(m[2:]);workers=20;fa9.faiss.omp_set_num_threads(workers);numba.set_num_threads(workers)
   ctx=threadpoolctl.threadpool_limits(limits=workers)
   print(fa9.faiss.__version__,numba.get_num_threads(),threadpoolctl.threadpool_info())
   fa9.fa(X[:1],X[:1],dim)
   def run():return fa9.fa(X,Y,dim)
  try:
   for rep in range(4):
    t0=clock();z,meta=run();mid=clock()
    ans,n,f=finish(pool,400,2001,95,z);end=clock()
    assert ans==ref,(m,len(ans),len(ref))
    row=dict(**info,method=m,threads=workers,rep=rep,total=end-t0,verify=end-mid,candidate=mid-t0,probes=len(z),passing=n,hits=len(ans),fallback=f,digest=digest(repr(ans).encode()),detail=meta)
    with open('res/match_'+m+'.jsonl','a') as f:print(json.dumps(row),file=f)
    print(rep,m,len(ans),len(z),round(end-t0,4),round(end-mid,4))
  finally:
   if m.startswith('MS'):
    list(ex.map(lambda j:j.close(),workers_list));ex.shutdown()
if __name__=='__main__':main()
