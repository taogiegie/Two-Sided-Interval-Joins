from bench10 import *
import bench10 as b
import csv,statistics
def splitload(g):
 mod=P();g.call('cuModuleLoadData',p.ct.byref(mod),Path('split.cubin').read_bytes())
 for n in ['Grid','compact']:
  h=P();g.call('cuModuleGetFunction',p.ct.byref(h),mod,n.encode());g.func['split'+n]=h
def trim(g,n):
 while len(g.ptrs)>n:g.call('cuMemFree_v2',g.ptrs.pop())
def playout(g,a):
 n=len(a['m'])
 d=[g.push(z) for z in (np.pad(a['c'].astype('f2'),((0,(-n)%16),(0,0))),a['m'],a['c'],a['w'],a['s'])]
 return a,d
def probepkt(g,dd,y,spans,post,out,cnt,fin,cap):
 x,(a,sx,px,cx,mx)=dd
 sel=p.plan(x,y,spans,'cost')
 n=len(x['m']);m=len(sel);stride=(n+15)//16
 c=g.push(np.pad(y['c'][sel[:,0]].astype('f2'),((0,(-m)%16),(0,0))))
 t=g.alloc(m*stride*2);ids=g.push(sel)
 sy,py,lo,cy,my=[g.push(z) for z in (y['m'],y['c'],y['l'],y['w'],y['s'])]
 g.call('cuMemsetD8_v2',cnt,0,p.ct.c_size_t(16));g.call('cuMemsetD8_v2',fin,0,p.ct.c_size_t(8))
 g.run('pack80',(n+63)//64,(m+31)//32,256,c,a,m,n,ids,lo,t)
 g.run('gate',(n+255)//256,m,256,n,0,t,sx,sy,px,py,lo,ids,cnt,post,cap)
 pre,passed=map(int,g.pull(cnt,2,'i8'));assert 0<=passed<=cap
 if passed:g.run('refine',passed,1,96,post,cnt,cap,cx,cy,mx,my,sx,sy,out,fin,cap)
 k=int(g.pull(fin,1,'i8')[0]);assert 0<=k<=cap
 return g.pull(out,(k,4))
def dense(v,isq):
 import torch
 z=torch.as_tensor(v.copy(),device='cuda')
 z=z[:,2000:].unfold(1,400,2001) if isq else z.unfold(1,400,1)
 z=z-z[...,:1];z.sub_(z.mean(-1,keepdim=True));z.div_(z.norm(dim=-1,keepdim=True).clamp_min_(1.e-6))
 return z.flatten(0,1).float()
def make(g,mode,X,M,batch):
 import torch
 N=X.shape[-1];nx=len(X);ny=batch
 if mode=='GEMM':
  n=N-399;k=(M-399)//2001;sz=max(1,560000//n)
  db=[[(i,dense(X[i:i+sz,h],False)) for i in range(0,nx,sz)] for h in range(2)]
  def query(V):
   out=[]
   for h in range(2):
    a=dense(V[:,h],True)
    for i,x in db[h]:
     step=max(1,125000000//len(x))
     for j in range(0,len(a),step):
      r,f=torch.where(torch.mm(a[j:j+step],x.T)>.9499)
      if not len(r):continue
      r=r+j;t=2000+r%k*2001;u=f%n;d=u-t
      out.append(torch.stack([r//k,i+f//n,t,u],1)[(d>=2400-M)&(d<=N-2400)].int().cpu().numpy())
   torch.cuda.synchronize()
   return np.concatenate(out) if out else np.empty((0,4),'i4'),{}
  return query
 cap=16000000;out=g.alloc(cap*16);cnt=g.alloc(16)
 if mode=='Packet':
  arch=[playout(g,p.layout(X,False,e)[0]) for e in range(2)]
  cap=48000000;post=g.alloc(cap*16);out2=g.alloc(cap*16);fin=g.alloc(8);top=len(g.ptrs)
  def query(V):
   z=[]
   for e in [0,1]:
    z.append(probepkt(g,arch[e],*p.layout(V,True,e),post,out2,cnt,fin,cap))
    trim(g,top)
   return np.concatenate(z),{}
  return query
 xx=transform(g,X,400)
 raw=g.alloc(ny*2*M*8);yy=(g.alloc(ny*2*M*4),g.alloc(ny*2*M*16))
 if mode in ['Split','Hybrid']:
  tmp=g.alloc(cap*16)
 def query(V):
  count=len(V)
  v,_=recenter(V,True)
  g.call('cuMemcpyHtoD_v2',raw,P(v.ctypes.data),p.ct.c_size_t(v.nbytes))
  g.run('stats400',(M+127)//128,2*count,128,raw,yy[1],M,yy[0])
  if mode not in ['Split','Hybrid']:
   return scan(g,mode,400,2001,95,xx,yy,nx,count,N,M,cnt,out,cap),{}
  g.call('cuMemsetD8_v2',cnt,0,p.ct.c_size_t(8))
  g.run('splitGrid',(N-399+127)//128,nx*min(count,65535//nx),128,xx[0],yy[0],xx[1],yy[1],nx,count,N,M,2001,95,0,cap,cnt,tmp,gridz=(count+65535//nx-1)//(65535//nx))
  j=int(g.pull(cnt,1,'i8')[0]);assert 0<=j<=cap
  meta=dict(grid=j,refined=False)
  if j==0 or (mode=='Hybrid' and j<=count):
   z=g.pull(tmp,(j,4));z[:,1]//=2
   return z,meta
  g.call('cuMemsetD8_v2',cnt,0,p.ct.c_size_t(8))
  g.run('splitcompact',(16*j+127)//128,1,128,xx[0],yy[0],xx[1],yy[1],N,M,2001,95,j,tmp,cnt,out)
  v=int(g.pull(cnt,1,'i8')[0]);assert 0<=v<=j
  meta['refined']=True
  return g.pull(out,(v,4)),meta
 return query
def batches(name,nq,batch,order):
 ids=list(range(nq))
 if order=='time':
  if name in ('marketviews','holdviews','marketpair','holdpair'):
   rows=list(csv.DictReader(open(''+('data9' if name.startswith('market') else 'hold9')+'/'+name+'.csv')))
   ids=sorted(ids,key=lambda i:(rows[i]['y_start'],i))
  elif name=='vintage':
   rows=list(csv.DictReader(open('vintage.csv')))
   ids=sorted(ids,key=lambda i:(int(rows[i]['block']),i))
  else:assert name=='autumn'
 elif order=='random':
  ids=np.random.default_rng(36829).permutation(ids).tolist()
 else:assert order=='file'
 assert sorted(ids)==list(range(nq))
 return [np.array(ids[j:j+batch]) for j in range(0,nq,batch)]
def piece(job):
 # Each work unit holds a slice of one query. A (query,file,lag) is atomic.
 i,z=job
 return verify((400,2001,95,int(i),z))
def balanced(pool,w,k,t,z):
 if not len(z):return [],0,0
 assert (w,k,t)==(400,2001,95)
 assert z.min()>=0 and z[:,0].max()<len(b.Y) and z[:,1].max()<len(b.X) and z[:,2].max()<=b.Y.shape[2]-w and z[:,3].max()<=b.X.shape[2]-w
 d=z[:,3]-z[:,2];idx=np.lexsort((z[:,2],d,z[:,1],z[:,0]))
 z=z[idx];d=d[idx]
 start=np.r_[0,1+np.flatnonzero((z[1:,0]!=z[:-1,0])|(z[1:,1]!=z[:-1,1])|(d[1:]!=d[:-1]))]
 # Dynamic queue, target at least three pieces per worker when enough work exists.
 per=(len(start)+56)//57
 qs=z[start,0];ii=np.r_[0,1+np.flatnonzero(np.diff(qs)),len(qs)]
 start=np.r_[start,len(z)]
 jobs=[(int(qs[j]),z[start[j]:start[min(j+per,v)],1:]) for u,v in zip(ii,ii[1:]) for j in range(u,v,per)]
 ans=[];valid=fb=0
 for hits,n,f in pool.imap_unordered(piece,jobs):
  ans+=hits;valid+=n;fb+=f
 return sorted(ans),valid,fb
def main():
 tag,name,q,order,r,methods=sys.argv[1:];modes=methods.split(',');batch=int(q);reps=int(r)
 info=load(name,0);X=b.X;Y=b.Y
 orig=prior(name,0);groups=batches(name,len(Y),batch,order)
 warm()
 with mp.get_context('fork').Pool(19) as pool:
  g=driver();splitload(g)
  import torch
  torch.backends.cuda.matmul.allow_tf32=False
  u,_=p.layout(X[:1],False,0);v,sp=p.layout(X[:1],True,0);p.plan(u,v,sp,'cost')
  gemm(X[:1],X[:1],400,2001,95)
  for rep in range(reps+1):
   j=rep%len(modes)
   for m in modes[j:]+modes[:j]:
    ledger=[];hits=[];t0=clock();go=make(g,m.removesuffix('B'),X,Y.shape[-1],batch);g.call('cuCtxSynchronize');prep=clock()-t0
    for num,ids in enumerate(groups):
     t=clock();z,meta=go(Y[ids]);z[:,0]=ids[z[:,0]];mid=clock()
     a,valid,fb=(balanced if m.endswith('B') else finish)(pool,400,2001,95,z);end=clock()
     hits.extend(a)
     ledger.append(dict(batch=num,queries=len(ids),hits=len(a),probes=len(z),kernel=mid-t,verify=end-mid,elapsed=end-t,**meta))
    total=clock()-t0;del go;g.free();torch.cuda.empty_cache()
    hits.sort()
    if orig is None:orig=hits
    assert hits==orig,(name,m,rep,len(hits),len(orig),list(set(orig)-set(hits))[:1])
    if rep==0 and m==modes[0]:
     Path('res/'+tag+'.hits').write_text(json.dumps(hits))
     Path('res/'+tag+'.batches').write_text(json.dumps([a.tolist() for a in groups]))
    row=dict(**info,method=m,rep=rep,batch=batch,order=order,prep=prep,total=total,service=total-prep,p95=float(np.percentile([z['elapsed'] for z in ledger],95)),hits=len(hits),digest=digest(repr(hits).encode()),ledger=ledger)
    with open('res/'+tag+'.jsonl','a') as f:print(json.dumps(row),file=f)
    print(m,rep,len(hits),round(total,4),round(prep,4),round(row['p95'],4))
if __name__=='__main__':main()

