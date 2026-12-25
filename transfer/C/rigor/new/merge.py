"""Integer upper codes, bidirectional tests, and intersection over feasible interval starts."""
import os,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
os.environ['NUMBA_CACHE_DIR']=str(HERE/'.numba')
sys.path.insert(0,str(HERE.parent))
from windows import *
from fast import quick
from numba.typed import List
U=2048
M=S//U
I=A//G
TILES=4096
@njit(cache=True)
def shortest(jobs,n):
    last=n//G;cost=np.empty(last);past=np.empty(last,np.int32)
    keep=np.zeros(last,np.bool_);gaps=np.empty(last,np.int32)
    for b in range(I):
        low=1.e99;stop=-1
        for j in range(b,last,I):
            val=0.;prev=-1
            if (j+1)*G>K:
                val=1.e99
                for t in range(j-I,max(-1,j-K//G-1),-I):
                    if cost[t]<val:val=cost[t];prev=t
            cost[j]=val+jobs[j];past[j]=prev
            if j*G>=n-K and cost[j]<low:low=cost[j];stop=j
        assert stop>=0
        while stop>=0:
            keep[stop]=True
            v=past[stop]
            gaps[stop]=(stop-v)*G if v>=0 else (stop+1)*G
            assert 0<gaps[stop]<=K
            stop=v
    chosen=np.flatnonzero(keep)
    return chosen,gaps[chosen]

def bound(ctr,e,source):
    high=bins(ctr,e)
    a=np.ceil(high/M).astype('i8')
    mask=(np.einsum('ij,ij->i',a,a)>2*U*U)|(e<MIN)
    a[mask]=0
    flag=(mask if source else np.ones(len(mask),bool))*U
    z=np.column_stack((a,flag))
    return z.astype('u2' if source else 'f4'),mask
@njit(cache=True,fastmath={'contract','reassoc'},inline='always')
def pass_dot(a,b,x,y,limit):
    h=np.float32(0.)
    for t in range(D+2):
        h+=a[x,t]*b[y,t]
    return h>=limit[y]

@njit(cache=True,inline='always')
def domain(n,N,u,j,gap,L,R):
    # t=j*G+r is the selected anchor. d=t-start of the desired length-K run.
    bottom=max(0,u+K-N,K-(R+1)*A)
    top=min(K-1,u,gap-1,(L+1)*A-1)
    if bottom>top:return 1,0
    return max(0,bottom-j*G),min(G-1,n-K+top-j*G)
@njit(cache=True)
def walk(flat,l,ids,gaps,src,dst,lo,meta,n,width,tight):
    m=len(ids);out=[];visits=survive=tried=0
    for z in flat:
        x=z//m+l;v=z%m;j=ids[v];f=meta[x,0];u=meta[x,1];N=meta[x,2]
        L=R=0
        # Test right until first failure or all possible forward steps are present.
        lim=(gaps[v]-1)//A
        for h in range(1,(K-1)//A+1 if tight else K//A):
            if x+h>=len(meta) or meta[x+h,0]!=f or j+h*I>=len(dst):break
            visits+=1
            if not pass_dot(src,dst,x+h,j+h*I,lo):break
            R+=1
        if 1+R+lim<K//A:continue
        for h in range(1,lim+1):
            if not tight and 1+L+R>=K//A:break
            if x-h<0 or meta[x-h,0]!=f or j-h*I<0:break
            visits+=1
            if not pass_dot(src,dst,x-h,j-h*I,lo):break
            L+=1
        if 1+L+R<K//A:continue
        survive+=1
        r,s=domain(n,N,u,j,gaps[v],L,R) if tight else (0,G-1)
        if r<=s:
            out.append((x,j,r,s))
            tried+=s-r+1
    return out,visits,survive,tried

@njit(cache=True)
def unfold(candidates,raw,meta,qs,stats):
    pairs=[];a=np.empty(W,np.int64);last=-1
    sx=ex=0
    for x,j,r,s in candidates:
        f=meta[x,0];u=meta[x,1]
        if x!=last:
            row=raw[f];top=0.;base=row[u]
            for k in range(W):top=max(top,abs(row[u+k]-base))
            sx=ex=0
            if top>0 and math.isfinite(top):
                p=19-math.frexp(top)[1]
                for k in range(W):
                    val=int(round(math.ldexp(row[u+k]-base,p)))
                    a[k]=val;sx+=val;ex+=val*val
                ex=ex*W-sx*sx
            last=x
        rx=root(ex)
        for phase in range(r,s+1):
            sy=stats[j,phase,0]
            ey=stats[j,phase,1]
            if min(ex,ey)<MIN:
                pairs.append((f,j*G+phase,u));continue
            dot=0
            for k in range(W):dot+=a[k]*qs[j,phase+k]
            c=dot*W-sx*sy
            if c>0 and (c//rx+1)*Q>=root(ey)*TAU:pairs.append((f,j*G+phase,u))
    return pairs

class Combined:
    def __init__(self,src):
        self.I=[];self.bytes=0
        files=[(i,t.shape[1]-W+1) for i,t in enumerate(src) if t.shape[1]>=K+W-1]
        if not files:return
        self.meta=np.vstack([np.column_stack((np.full((n+A-1)//A,f),np.arange(0,n,A),np.full((n+A-1)//A,n))) for f,n in files]).astype('i8')
        self.bytes+=self.meta.nbytes
        for e in (0,1):
            raw=List()
            for x in src:raw.append(x[e])
            s=[]
            for f,n in files:
                z=proxy(src[f][e],n,A,0,False)
                s.append(bound(z[1],z[2],True)[0])
            a=np.concatenate(s)
            self.I.append((a,raw));self.bytes+=a.nbytes
    def get(self,y,kind='closed'):
        pairs=[];n=y.shape[1]-W+1
        planning=scan=refine=0.;packets=cells=pre=post=visits=attempted=after=0
        for e,(packed,raw) in enumerate(self.I):
            if n<K:break
            t=clock()
            src=packed.astype('f4')
            windows,ctr,E,stats,lo=proxy(y[e],n,G,0,True)
            dst,bad=bound(ctr,E,False)
            lo=np.ceil(lo/(M*M)).astype('f4')
            lo[bad]=0
            if kind=='static':fees=np.ones(len(lo))
            else:
                sample=src[::max(1,len(src)//128)][:128]
                delta=(dst@sample.T-lo[:,None])/(U*U)
                fees=1.+1200.*np.mean(np.clip(delta,-.025,.025)+.025,axis=1,dtype='d')
            sel,gaps=shortest(fees,n)
            packets+=len(sel)
            planning+=clock()-t
            for i in range(0,len(sel),192):
                ids=sel[i:i+192]
                q=dst[ids].T
                for l in range(0,len(src),TILES):
                    t=clock()
                    z=src[l:l+TILES]@q
                    cells+=z.size
                    flat=np.flatnonzero(z>=lo[ids])
                    pre+=len(flat)
                    c,nu,m,v=walk(flat,l,ids,gaps[i:i+192],src,dst,lo,self.meta,n,len(ids),kind!='chain')
                    post+=m;visits+=nu;attempted+=v;after+=len(c)
                    scan+=clock()-t
                    t=clock()
                    if c:pairs.extend(unfold(c,raw,self.meta,windows,stats))
                    refine+=clock()-t
        return pairs,dict(planning=planning,scan=scan,refine=refine,cells=cells,pre=pre,post=post,visits=visits,tried=attempted,kept=after,packets=packets)
def setup():
    v=np.random.default_rng(175).normal(size=(6,3000))
    x=Exact(v);p,c=Combined([v]).get(v)
    out,_n,_m=quick([x],x,p)
    assert len(out)==4
if __name__=='__main__':setup();print('ok')
