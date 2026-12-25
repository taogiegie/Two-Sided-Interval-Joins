"""Integer EEG verifier. Comparators, weakest(), layout and pyvalid() from work/L/multi/multi.py."""
from fractions import Fraction as F
import math, itertools
import numpy as np
from numba import njit,types
from numba.extending import intrinsic
from llvmlite import ir

@intrinsic
def le2(typingctx,a,b,c,d):
    # Inputs nonnegative, int64. Unsigned multiply after extension.
    sig=types.boolean(a,b,c,d)
    def codegen(ctx,bld,sig,v):
        a,b,c,d=[bld.zext(t,ir.IntType(128)) for t in v]
        return bld.icmp_unsigned('<=',bld.mul(a,b),bld.mul(c,d))
    return sig,codegen

@intrinsic
def lt_score(typingctx,c,e,f,r,s,t):
    # Compare c^2/(ef) to r^2/(st), exact for six positive 63-bit integers.
    sig=types.boolean(c,e,f,r,s,t)
    def codegen(ctx,bld,sig,v):
        c,e,f,r,s,t=[bld.zext(h,ir.IntType(256)) for h in v]
        m=bld.mul
        return bld.icmp_unsigned('<',m(m(c,c),m(s,t)),m(m(r,r),m(e,f)))
    return sig,codegen
@njit
def test_mul(a,b,c,d,e,f):
    return le2(a,b,c,d),lt_score(a,b,c,d,e,f)

@njit(inline='always')
def initial(X,Q,i,j,u,t,w):
    sx=sy=xx=yy=xy=0
    for h in range(w):
        a=X[i,u+h]-X[j,u+h];b=Q[i,t+h]-Q[j,t+h]
        sx+=a;sy+=b;xx+=a*a;yy+=b*b;xy+=a*b
    return sx,sy,xx,yy,xy
@njit(inline='always')
def passed(c,e,f):
    return c>0 and e>0 and f>0 and le2(e*361,f,c*400,c)

@njit
def weakest(X,Q,i,j,u,t,w,n):
    sx,sy,xx,yy,xy=initial(X,Q,i,j,u,t,w)
    mc=me=mf=1
    for a in range(n):
        if a:
            v=u+a-1;z=t+a-1
            x0=X[i,v]-X[j,v];x1=X[i,v+w]-X[j,v+w]
            y0=Q[i,z]-Q[j,z];y1=Q[i,z+w]-Q[j,z+w]
            sx+=x1-x0;sy+=y1-y0;xx+=(x1-x0)*(x1+x0);yy+=(y1-y0)*(y1+y0);xy+=x1*y1-x0*y0
        c=w*xy-sx*sy;e=w*xx-sx*sx;f=w*yy-sy*sy
        if c==e and e==f:continue
        if lt_score(c,e,f,mc,me,mf):mc=c;me=e;mf=f
    return mc,me,mf

def layout(C):
    # 0,1 | 2,3 reproduces v5. For odd channel counts use a balanced cut.
    groups=([(i//2)%2 for i in range(C)] if C%4==0 else [i%2 for i in range(C)])
    full=list(itertools.combinations(range(C),2))
    keep=[(i,j) for i,j in full if groups[i]==groups[j]]
    return np.array(full,dtype=np.int64),np.array(keep,dtype=np.int64)

def canonical(ans):
    for lag,i,j,b,l,r,c,e,f in ans:
        num=c*c;den=e*f;g=math.gcd(num,den)
        yield (lag,i,j,b,l,r,num//g,den//g)
def pyvalid(X,Q,w,k):
    n=X.shape[1]-w+1;ext=n-k
    out=[]
    for d in range(-ext,ext+1):
        t=max(0,-d);u=t+d
        vals={}
        for i,j in itertools.combinations(range(len(X)),2):
            vals[i,j]=[]
            for p in range(n-abs(d)):
                x=list(map(int,X[i,u+p:u+p+w]-X[j,u+p:u+p+w]))
                y=list(map(int,Q[i,t+p:t+p+w]-Q[j,t+p:t+p+w]))
                e=w*sum(a*a for a in x)-sum(x)**2; f=w*sum(a*a for a in y)-sum(y)**2
                c=w*sum(a*b for a,b in zip(x,y))-sum(x)*sum(y)
                score=F(c*c,e*f) if c>0 and e>0 and f>0 else F(0)
                vals[i,j].append(score if score>=F(361,400) else F(0))
        for i,j,b in itertools.combinations(range(len(X)),3):
            m=[min(a) for a in zip(vals[i,j],vals[i,b],vals[j,b])]
            s=0
            for pos,v in enumerate(m+[F(0)]):
                if not v:
                    if pos-s>=k:
                        r=min(m[s:pos]);out.append((d,i,j,b,s+t,pos+t+w-1,r.numerator,r.denominator))
                    s=pos+1
    return out

@njit
def runs(X,Q,i,j,u,t,w,k,n,L,R):
    sx,sy,xx,yy,xy=initial(X,Q,i,j,u,t,w)
    start=count=0
    for a in range(n):
        if a:
            v=u+a-1;z=t+a-1
            x0=X[i,v]-X[j,v];x1=X[i,v+w]-X[j,v+w]
            y0=Q[i,z]-Q[j,z];y1=Q[i,z+w]-Q[j,z+w]
            sx+=x1-x0;sy+=y1-y0;xx+=(x1-x0)*(x1+x0);yy+=(y1-y0)*(y1+y0);xy+=x1*y1-x0*y0
        if not passed(w*xy-sx*sy,w*xx-sx*sx,w*yy-sy*sy):
            if a-start>=k:
                L[i,j,count]=start; R[i,j,count]=a
                count+=1
            start=a+1
    if n-start>=k:
        L[i,j,count]=start; R[i,j,count]=n
        count+=1
    return count

@njit
def verify(X,Q,lags,w,k):
    """Scan every edge on retained diagonals. Merge three disjoint run lists."""
    C=len(X); n=X.shape[1]-w+1
    L=np.empty((C,C,n//k),np.int64); R=np.empty_like(L)
    counts=np.empty((C,C),np.int64)
    cache=np.empty((C,C,5),np.int64)
    out=[]; scored=0
    for lag in lags:
        t=max(0,-lag);u=t+lag;length=n-abs(lag)
        for i in range(C):
            for j in range(i+1,C):
                counts[i,j]=runs(X,Q,i,j,u,t,w,k,length,L,R)
                cache[i,j,0]=-1
        for i in range(C-2):
            for j in range(i+1,C-1):
                if not counts[i,j]:continue
                for b in range(j+1,C):
                    a=d=g=0
                    while a<counts[i,j] and d<counts[i,b] and g<counts[j,b]:
                        l=max(L[i,j,a],L[i,b,d],L[j,b,g])
                        r=min(R[i,j,a],R[i,b,d],R[j,b,g])
                        if r-l>=k:
                            mc=me=mf=1
                            for s,z in ((i,j),(i,b),(j,b)):
                                if cache[s,z,0]!=l or cache[s,z,1]!=r:
                                    c,e,f=weakest(X,Q,s,z,u+l,t+l,w,r-l)
                                    scored+=r-l
                                    cache[s,z,0]=l;cache[s,z,1]=r
                                    cache[s,z,2]=c;cache[s,z,3]=e;cache[s,z,4]=f
                                else:c,e,f=cache[s,z,2],cache[s,z,3],cache[s,z,4]
                                if lt_score(c,e,f,mc,me,mf):mc=c;me=e;mf=f
                            out.append((lag,i,j,b,t+l,t+r+w-1,mc,me,mf))
                        if R[i,j,a]==r:a+=1
                        if R[i,b,d]==r:d+=1
                        if R[j,b,g]==r:g+=1
    return out,scored

def checkpoints(n,k):
    # Query t=m*k-1. Restrict u so that lag u-t allows at least k starts.
    return [(t,max(0,t-(n-k)),min(n,t+(n-k)+1)) for t in range(k-1,n,k)]

@njit
def reference_mask(X,Q,w,k):
    """Small controls only. Direct all-edge integer checkpoint test."""
    C=len(X); n=X.shape[1]-w+1
    adj=np.zeros((C,C),dtype=np.bool_)
    mask=np.zeros(2*(n-k)+1,dtype=np.bool_)
    passed_edges=0; hits=0
    for t in range(k-1,n,k):
        for u in range(max(0,t-(n-k)),min(n,t+(n-k)+1)):
            for i in range(C):
                for j in range(i+1,C):
                    sx,sy,xx,yy,xy=initial(X,Q,i,j,u,t,w)
                    adj[i,j]=passed(w*xy-sx*sy,w*xx-sx*sx,w*yy-sy*sy)
                    passed_edges+=int(adj[i,j])
            found=False
            for i in range(C-2):
                for j in range(i+1,C-1):
                    if not adj[i,j]:continue
                    for b in range(j+1,C):
                        if adj[i,b] and adj[j,b]:
                            found=True
            if found:
                mask[u-t+n-k]=True;hits+=1
    return np.nonzero(mask)[0]-(n-k),passed_edges,hits

def validate():
    rng=np.random.default_rng(713)
    for z in range(8192):
        a,b,c,d,e,f=map(int,rng.integers(1,2**62-1,size=6))
        if z%4==0:d,e,f=a,b,c
        if z%4==1:d,e,f=a+1,b,c
        assert test_mul(a,b,c,d,e,f)==(a*b<=c*d,a*a*e*f<d*d*b*c)
    cells=answers=multiple=0
    for C in (4,5,8):
        for w,k in ((4,5),(7,8)):
            for n in (k,2*k-1,2*k,4*k+1):
                for mode in range(4):
                    X=rng.integers(-8000,8000,size=(C,n+w-1),dtype=np.int64)
                    Q=rng.integers(-8000,8000,size=X.shape,dtype=np.int64)
                    if mode==1:Q[:3]=X[:3]+rng.integers(-100,101,size=X[:3].shape)
                    if mode==2:Q[:]=np.roll(X,1,axis=1);Q[0]=Q[1]
                    if mode==3:Q[:]=X;Q[1,Q.shape[1]//2]=32767
                    ref=pyvalid(X,Q,w,k)
                    lags,_,_=reference_mask(X,Q,w,k)
                    for cand in (np.arange(k-n,n-k+1,dtype=np.int64),lags):
                        out,_=verify(X,Q,cand,w,k)
                        assert ref==list(canonical(out)),(C,w,k,n,mode)
                    cells+=1;answers+=len(ref)
                    multiple+=int(len({a[:4] for a in ref})<len(ref))
    assert multiple>0
    return dict(product_checks=8192,cells=cells,answers=answers,multiple_run_cells=multiple)

if __name__=='__main__':
    print(validate())
