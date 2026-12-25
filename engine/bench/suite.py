"""All comparisons use identical ordered inputs, synchronous stage boundaries and a common rational answer format."""
import experiment as b
from experiment import clock, np, v, sys, Path, argparse
import json,os,multiprocessing as mp,ctypes as ct,gc
from driver import Driver,transform,scan
from compile_gpu import compile_kernels
sys.path.append(str(Path(__file__).resolve().parent.parent/'checkpoint'))
from cp_gpu import verify_gpu_job
def one(task):
 cp,job=task
 if cp:return verify_gpu_job(job,b.X,b.Y)
 return b.verify_job(job)
def finish(z,cp,pool):
 assert z.ndim==2 and z.shape[1]==4
 if len(z):assert z.min()>=0 and z[:,0].max()<len(b.Y) and z[:,1].max()<len(b.X) and z[:,2].max()<=b.Y.shape[-1]-400 and z[:,3].max()<=b.X.shape[-1]-400
 z=z[z[:,0].argsort(kind='stable')]
 ii=np.searchsorted(z[:,0],np.arange(len(b.Y)+1))
 jobs=[(cp,(i,95,2001,z[ii[i]:ii[i+1],1:])) for i in range(len(b.Y)) if ii[i+1]>ii[i]]
 out=[];valid=fb=0
 for part,n,f in (map(one,jobs) if pool is None else pool.imap_unordered(one,jobs)):
  out.extend(part);valid+=n;fb+=f
 return sorted(out),valid,fb
def candidates(g,name,a):
 X,Y=b.X,b.Y;nx,ny=len(X),len(Y);N,M=X.shape[-1],Y.shape[-1];cap=a.cap
 def sync():g.call('cuCtxSynchronize');return clock()
 t0=sync();log={}
 if name.startswith('cuVS') or name=='GEMM':
  from external import search
  return search(X,Y,name,a.block)
 packet=name.startswith('Packet')
 if packet:import packet as p
 join=name=='PacketSieve'
 if not packet or join:xx=transform(g,X,400)
 if packet:arch=[p.playout(g,p.layout(X,False,e)[0]) for e in range(2)]
 t1=sync()
 if not packet or join:yy=transform(g,Y,400)
 if packet:qry=[p.layout(Y,True,e) for e in range(2)]
 t2=sync()
 cnt=g.alloc(16);buf=g.alloc(16*cap)
 if packet:
  post=g.alloc(16*cap);fin=g.alloc(8);start=len(g.ptrs);pieces=[];counts=[]
  for e in range(2):
   z,c=p.probe(g,arch[e],*qry[e],post,buf,cnt,fin,cap,join,e,X,Y,xx if join else None,yy if join else None)
   pieces.append(z);counts.append(c);p.trim(g,start)
  z=np.concatenate(pieces)
  log.update(dict(zip(['pre_sieve','post_neighbor','pre_neighbor','packets'],map(int,np.sum(counts,axis=0)))))
 else:
  m='Grid' if name in ('CP','Grid') else 'Strip'
  cuts=0 if m=='Grid' else int(name[5:])
  z=scan(g,m,400,2001,95,xx,yy,nx,ny,N,M,cnt,buf,cap,cuts)
 t3=sync();g.free();t4=sync()
 return z,dict(**log,source=t1-t0,query=t2-t1,probe=t3-t2,release=t4-t3)
def run(a):
 info=b.data(a.data,a.n,a.q)
 ref=b.reference(a.truth)
 dest=Path(a.out);dest.mkdir(parents=True,exist_ok=True)
 file=dest/(info['dataset']+'_%dx%d.jsonl'%(len(b.X),len(b.Y)))
 if file.exists():raise FileExistsError(file)
 methods=a.methods.split(',')
 allowed=['Grid','CP','Strip0','Strip1','Strip3','Strip7','Strip15','Strip31','Packet','PacketSieve','cuVSflat','cuVSrange','GEMM']
 assert set(methods)<=set(allowed) and len(methods)==len(set(methods))
 b.warm()
 pool=mp.get_context('fork').Pool(a.workers) if a.workers>1 else None
 try:
  g=Driver();kern=compile_kernels(g,any(m.startswith('Packet') for m in methods))
  meta={**info,**b.version(g,kern),'W':400,'K':2001,'tau':95,'workers':a.workers,'reps':a.reps,'truth_sha':b.digest(repr(ref).encode()),'NVIDIA_TF32_OVERRIDE':os.environ['NVIDIA_TF32_OVERRIDE']}
  if any(m.startswith('cuVS') or m=='GEMM' for m in methods):
   from external import gpu_check
   meta.update(gpu_check())
  for rep in range(a.reps+1):
   order=methods.copy()
   if rep:np.random.default_rng(317+rep).shuffle(order)
   for name in order:
    gc.collect();g.call('cuCtxSynchronize');started=clock()
    z,stages=candidates(g,name,a)
    td=clock();ans,valid,fb=finish(z,name=='CP',pool);end=clock()
    if ans!=ref:raise ValueError((name,'answer disagrees with archive',len(ans),len(ref),len(set(ref)-set(ans)),len(set(ans)-set(ref))))
    row={**meta,**stages,'rep':rep,'method':name,'hits':len(ans),'passing':valid,'fallback':fb,'candidates':len(z),'total':end-started,'verify':end-td,'candidate':td-started,'digest':b.digest(repr(ans).encode())}
    b.append(file,row);print(file.stem,rep,name,len(z),len(ans),round(end-started,4),flush=True)
 finally:
  if pool:pool.close();pool.join()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('data');p.add_argument('truth');p.add_argument('out')
 p.add_argument('--n',type=int,default=0);p.add_argument('--q',type=int,default=0);p.add_argument('--reps',type=int,default=5);p.add_argument('--workers',type=int,default=1);p.add_argument('--cap',type=int,default=4000000)
 p.add_argument('--block',type=int,default=200000);p.add_argument('--methods',default='Grid,CP,Strip0,Strip7,Strip31,Packet,PacketSieve')
 run(p.parse_args())
