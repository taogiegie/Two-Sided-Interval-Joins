"""Pre-specified stress test of cold build+R exact executions; repeat identical inputs without output caching.
Rule fixed before timing on the two blocks. At least four checkpoints per side and at least three uses -> PacketSieve.
At most one query checkpoint -> Strip31, otherwise Strip7. This is an exploratory shape rule."""
from fixed import *
def choose(N,M,R):
 if min(N,M)-399>=4*2001 and R>=3:return 'PacketSieve'
 return 'Strip31' if (M-399)//2001==1 else 'Strip7'
def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('name');ap.add_argument('out');ap.add_argument('--workers',type=int,default=1)
 ap.add_argument('--reps',type=int,default=5);ap.add_argument('--depth',type=int,default=6)
 args=ap.parse_args()
 file=Path(args.out)/(args.name+'.jsonl');file.parent.mkdir(parents=True,exist_ok=True)
 if file.exists():raise FileExistsError(file)
 info=b.data(Path('inputs')/(args.name+'.npz'),0,0)
 truth=b.reference(Path('inputs')/('stream_'+args.name+'.hits'))
 X=b.X;Y=b.Y;N,M=X.shape[-1],Y.shape[-1]
 b.warm()
 pool=mp.get_context('fork').Pool(args.workers) if args.workers>1 else None
 try:
  g=Driver();kh=compile_kernels(g,True);cap=4000000
  meta={**info,**b.version(g,kh),'W':400,'K':2001,'tau':95,'workers':args.workers,'reps':args.reps}
  for rep in range(args.reps+1):
   order=['Strip7','Strip31','Packet','PacketSieve']
   if rep:np.random.default_rng(154+rep).shuffle(order)
   for name in order:
    gc.collect();g.call('cuCtxSynchronize');start=clock()
    cnt=g.alloc(16);out=g.alloc(cap*16)
    xx,yy=None,None
    if name!='Packet':xx,yy=transform(g,X,400),transform(g,Y,400)
    if name.startswith('Packet'):
     post=g.alloc(cap*16);fin=g.alloc(8)
     sides=[keep(g,X,Y,cap,xx,yy,out,post,cnt,fin,e) for e in range(2)]
    g.call('cuCtxSynchronize');setup=clock()-start
    rows=[];cum=setup
    for reuse in range(1,args.depth+1):
     t=clock()
     if name.startswith('Packet'):z=np.concatenate([f(name=='PacketSieve') for f in sides])
     else:z=scan(g,'Strip',400,2001,95,xx,yy,len(X),len(Y),N,M,cnt,out,cap,int(name[5:]))
     g.call('cuCtxSynchronize');mid=clock()
     ans,n,fb=finish(z,False,pool);end=clock()
     cum+=end-t
     assert ans==truth
     rows.append(dict(**meta,method=name,rep=rep,uses=reuse,policy=choose(N,M,reuse),hits=len(ans),digest=b.digest(repr(ans).encode()),setup=setup,cumulative=cum,candidate=mid-t,verify=end-mid,candidates=len(z)))
    g.free()
    for row in rows:b.append(file,row)
    print(args.name,rep,name,round(setup,3),round(cum,3),flush=True)
 finally:
  if pool:pool.close();pool.join()
if __name__=='__main__':main()
