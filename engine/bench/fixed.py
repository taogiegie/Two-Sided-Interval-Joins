"""Both sides and the selected packet plan are prepared on the GPU, with no cached outputs."""
from suite import *
import packet as p
import functools
def keep(g,X,Y,cap,xx,yy,out,post,cnt,fin,e):
 dd=p.playout(g,p.layout(X,False,e)[0])
 y,spans=p.layout(Y,True,e)
 x,(a,sx,px,cx,mx)=dd
 sel=p.plan(x,y,spans,'cost')
 n=len(x['m']);m=len(sel);stride=(n+15)//16
 c=g.push(np.pad(y['c'][sel[:,0]].astype('f2'),((0,(-m)%16),(0,0))))
 t=g.alloc(m*stride*2);ids=g.push(sel)
 sy,py,lo,cy,my=[g.push(z) for z in (y['m'],y['c'],y['l'],y['w'],y['s'])]
 def step(hybrid):
  g.call('cuMemsetD8_v2',cnt,0,ct.c_size_t(16));g.call('cuMemsetD8_v2',fin,0,ct.c_size_t(8))
  g.run('pack80',(n+63)//64,(m+31)//32,256,c,a,m,n,ids,lo,t)
  g.run('gate',(n+255)//256,m,256,n,0,t,sx,sy,px,py,lo,ids,cnt,post,cap)
  pre,passed=map(int,g.pull(cnt,2,'i8'));assert 0<=passed<=cap
  if passed:g.run('refine',passed,1,96,post,cnt,cap,cx,cy,mx,my,sx,sy,out,fin,cap)
  k=int(g.pull(fin,1,'i8')[0]);assert 0<=k<=cap
  if hybrid and k:
   g.call('cuMemsetD8_v2',fin,0,ct.c_size_t(8))
   g.run('sieve',(k+127)//128,1,128,xx[0],yy[0],xx[1],yy[1],X.shape[-1],Y.shape[-1],e,out,k,fin,post)
   h=int(g.pull(fin,1,'i8')[0]);assert 0<=h<=k
   return g.pull(post,(h,4))
  return g.pull(out,(k,4))
 return step
def run_fixed(a):
 dest=Path(a.out);dest.mkdir(parents=True,exist_ok=True)
 info=b.data(a.data,a.n,a.q);X=b.X;Y=b.Y
 truth=b.reference(a.truth)
 file=dest/(info['dataset']+'_%dx%d.jsonl'%(len(X),len(Y)))
 if file.exists():raise FileExistsError(file)
 b.warm()
 pool=mp.get_context('fork').Pool(a.workers) if a.workers>1 else None
 try:
  g=Driver();kern=compile_kernels(g,True);cap=a.cap
  cnt=g.alloc(16);fin=g.alloc(8);out=g.alloc(16*cap);post=g.alloc(16*cap)
  xx,yy=transform(g,X,400),transform(g,Y,400)
  sides=[keep(g,X,Y,cap,xx,yy,out,post,cnt,fin,e) for e in range(2)]
  methods=['Strip7','Strip31','Packet','PacketSieve']
  meta={**info,**b.version(g,kern),'scope':'source, query and selected plan prepared, no output caching','workers':a.workers,'reps':a.reps,'W':400,'K':2001,'tau':95}
  for rep in range(a.reps+1):
   order=methods.copy()
   if rep:np.random.default_rng(331+rep).shuffle(order)
   for name in order:
    g.call('cuCtxSynchronize');t0=clock()
    if name.startswith('Packet'):z=np.concatenate([f(name=='PacketSieve') for f in sides])
    else:z=scan(g,'Strip',400,2001,95,xx,yy,len(X),len(Y),X.shape[-1],Y.shape[-1],cnt,out,cap,int(name[5:]))
    g.call('cuCtxSynchronize');t1=clock()
    ans,valid,fb=finish(z,False,pool);t2=clock()
    assert ans==truth,(name,len(ans),len(truth))
    row=dict(**meta,method=name,rep=rep,hits=len(ans),digest=b.digest(repr(ans).encode()),candidates=len(z),passing=valid,fallback=fb,total=t2-t0,candidate=t1-t0,verify=t2-t1)
    b.append(file,row);print(file.stem,rep,name,len(z),round(t2-t0,4),flush=True)
  g.free()
 finally:
  if pool:pool.close();pool.join()
if __name__=='__main__':
 z=argparse.ArgumentParser();z.add_argument('data');z.add_argument('truth');z.add_argument('out')
 for f,d in [('n',0),('q',0),('cap',4000000),('reps',5),('workers',1)]:z.add_argument('--'+f,type=int,default=d)
 run_fixed(z.parse_args())
