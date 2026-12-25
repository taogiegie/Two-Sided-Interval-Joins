import numpy as np,ctypes as ct,sys
from numba import njit
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'rigor/new'))
from merge import proxy,bound,shortest,M
@njit
def policy(sel,meta,rate):
    for j in range(len(sel)):
        y,g=sel[j];f,t,n=meta[y]
        # min marginal upper bound on the cost of testing the union
        first=0;second=0;best=1.e99
        limit=min(12,(2001-g)//160)
        if limit:
            for i in range(1,limit+1):
                p=rate[y+2*i] if t+160*i<n else -1.
                if p<best:best=p;first=i
        else:
            a=1.e99;b=0
            for i in range(11,0,-1):
                k=12-i
                p=rate[y+2*i] if t+160*i<n else 0.
                q=rate[y-2*k] if t>=160*k else 0.
                if q<a:a=q;b=k
                if a+p<best:best=a+p;first=i;second=b
        sel[j,1]=g+(first<<16)+(second<<20)
    return sel
@njit
def bestnext(j,s,k,ex,t,n,c):
    val=1.e99;pick=0
    for h in range(1,k+1):
        if h==ex:continue
        p=c[j+2*h*s] if 0<=t+s*h*160<n else -1.
        if p<val:val=p;pick=h
    return pick
@njit(cache=True)
def branch(sel,meta,cost):
    for i in range(len(sel)):
        j,p=sel[i];g=p&2047
        a=(p>>16)&15;b=(p>>20)&15
        _,t,n=meta[j]
        # A failed -b makes every +h with h<=12-b mandatory.
        # A failed +a makes every -h with h<=12-a mandatory.
        r=bestnext(j,1,(12-b if b else (2001-g)//160),a,t,n,cost)
        l=bestnext(j,-1,12-a,b,t,n,cost) if b else 0
        sel[i,1]=p|(r<<11)|(l<<24)
    return sel
def layout(v,q,e):
    codes=[];stats=[];samples=[];limits=[];meta=[];spans=[];h=0
    for i,b in enumerate(v):
        n=b.shape[1]-399
        w,c,z,s,l=proxy(b[e],n,80 if q else 160,0,q)
        a,bad=bound(c,z,not q);a=np.pad(a,((0,0),(0,6))).astype('i2')
        assert a.min()>=0 and a.max()<=2048
        codes.append(a);stats.append(s if q else s[:,0])
        samples.append(np.pad(w,((0,0),(0,1))) if q else w[:,:400])
        if q:
            l=np.ceil(l/(M*M)).astype('i4');l[bad]=0;limits.append(l)
        k=len(a)
        meta.append(np.column_stack([np.full(k,i),np.arange(k)*(80 if q else 160),np.full(k,n)]).astype('i4'))
        spans.append((h,h+k,n));h+=k
    result={key:np.ascontiguousarray(np.concatenate(arr)) for key,arr in zip('cswm',[codes,stats,samples,meta])}
    if q:result['l']=np.concatenate(limits)
    return result,spans
def plan(x,y,spans,mode):
    sample=x['c'][::max(1,len(x['c'])//128)][:128].astype('f4')
    d=(y['c'].astype('f4')@sample.T-y['l'].astype('f4')[:,None])/np.float32(4194304)
    rate=1+1200*(np.clip(d,-.025,.025)+np.float32(.025)).mean(1,dtype='f8')
    z=[]
    for h,t,n in spans:
        w=rate[h:t]
        if mode=='few':w=w+64*(len(w)+1)
        ii,g=shortest(w,n)
        z.append(np.column_stack([ii+h,g]))
    return branch(policy(np.concatenate(z).astype('i4'),y['m'],rate),y['m'],rate)
def trim(g,n):
 while len(g.ptrs)>n:g.call('cuMemFree_v2',g.ptrs.pop())
def playout(g,a):
 n=len(a['m'])
 d=[g.push(z) for z in (np.pad(a['c'].astype('f2'),((0,(-n)%16),(0,0))),a['m'],a['c'],a['w'],a['s'])]
 return a,d
def probe(g,dd,y,spans,post,out,cnt,fin,cap,hybrid,e,X,Y,xx,yy):
 x,(a,sx,px,cx,mx)=dd
 sel=plan(x,y,spans,'cost')
 n=len(x['m']);m=len(sel);stride=(n+15)//16
 c=g.push(np.pad(y['c'][sel[:,0]].astype('f2'),((0,(-m)%16),(0,0))))
 t=g.alloc(m*stride*2);ids=g.push(sel)
 sy,py,lo,cy,my=[g.push(z) for z in (y['m'],y['c'],y['l'],y['w'],y['s'])]
 g.call('cuMemsetD8_v2',cnt,0,ct.c_size_t(16));g.call('cuMemsetD8_v2',fin,0,ct.c_size_t(8))
 g.run('pack80',(n+63)//64,(m+31)//32,256,c,a,m,n,ids,lo,t)
 g.run('gate',(n+255)//256,m,256,n,0,t,sx,sy,px,py,lo,ids,cnt,post,cap)
 pre,passed=map(int,g.pull(cnt,2,'i8'));assert 0<=passed<=cap
 if passed:g.run('refine',passed,1,96,post,cnt,cap,cx,cy,mx,my,sx,sy,out,fin,cap)
 k=int(g.pull(fin,1,'i8')[0]);assert 0<=k<=cap
 initial=k
 if hybrid and k:
  g.call('cuMemsetD8_v2',fin,0,ct.c_size_t(8))
  g.run('sieve',(k+127)//128,1,128,xx[0],yy[0],xx[1],yy[1],X.shape[-1],Y.shape[-1],e,out,k,fin,post)
  k=int(g.pull(fin,1,'i8')[0])
  assert 0<=k<=initial
  out=post
 return g.pull(out,(k,4)),(initial,passed,pre,m)
