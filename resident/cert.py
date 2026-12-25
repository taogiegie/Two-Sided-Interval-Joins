"""Integer outward-rounded Orbit variant with exact binary64-value final predicates.
Run only on finite binary64 difference signals. Official predicate is 19/20 and SSE > 10^-12.
"""
import os
for env in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[env]='1'
import math,numpy as np
from numba import njit
from fractions import Fraction
from functools import lru_cache
from time import perf_counter as clock

W=400
K=2001
G=25
A=125
B=325
HOPS=3
STEP=1<<23
BND=1<<19
Q=1<<20
S=4*Q
EPS=4096
MIN=(2*W*EPS)**2
TAU=19*Q//20-2*Q//EPS
TRI=((0,2,4),(0,3,5),(1,2,3),(1,4,5))
D=72
@lru_cache(None)
def fourier():
    # Standard Machin formula and alternating-series arithmetic; certify each LUT entry.
    def atan(z):
        terms=[Fraction((-1)**i,(2*i+1)*z**(2*i+1)) for i in range(17)]
        return sum(terms[:-1]),sum(terms)
    l0,u0=atan(5); l1,u1=atan(239)
    pi=Fraction(3141592653589793,10**15)
    assert pi<16*l0-4*u1<16*u0-4*l1<pi+Fraction(1,10**15)
    table=[]
    for k in range(101):
        a=pi*k/200
        term=Fraction(1);c=term
        for j in range(1,14):
            term*=-a*a/((2*j-1)*(2*j))
            c+=term
        error=abs(term)*a*a/(27*28)+Fraction(1,10**15)
        code=round(c*STEP)
        assert abs(code-c*STEP)+error*STEP<1
        table.append(code)
    def value(k):
        k%=W
        if k>200:k=400-k
        return table[k] if k<=100 else -table[200-k]
    return np.array([[value(i*j+r) for j in range(1,D+1) for r in (0,100)] for i in range(W)],'d')

@njit(cache=True)
def root(x):
    z=int(math.sqrt(x))
    while z*z>x:z-=1
    while (z+1)*(z+1)<=x:z+=1
    return z
@njit(cache=True)
def proxy(x,n,step,offset,packet):
    num=(n+step-1)//step
    samples=np.zeros((num,W+G-1),np.int32)
    ctr=np.zeros((num,W),np.float64)
    energy=np.zeros(num,np.int64)
    ss=np.zeros((num,G,2),np.int64)
    lo=np.zeros(num,np.int64)
    for i in range(num):
        t=i*step+offset
        last=min(G-1,n-1-i*step) if packet else 0
        peak=0.
        for j in range(W+last):
            value=abs(x[t+j]-x[t])
            if value>peak:peak=value
        # No proxy if exact differences vanish or binary64 subtraction overflows.
        if not math.isfinite(peak) or peak==0.:continue
        exponent=19-math.frexp(peak)[1]
        vals=samples[i]
        for j in range(W+last):
            vals[j]=int(round(math.ldexp(x[t+j]-x[t],exponent)))
        mass=square=cs=cc=prod=0
        for j in range(W):
            v=np.int64(vals[j]);mass+=v;square+=v*v
            m=(v+vals[j+W] if j<last else 2*v) if packet else v
            cs+=m;cc+=m*m;prod+=m*v;ctr[i,j]=m
        ec=W*cc-cs*cs;energy[i]=ec
        base=root(ec)+1;gam=Q if ec>=MIN else 0
        for j in range(last+1):
            if j:
                out=np.int64(vals[j-1]);inc=np.int64(vals[j-1+W])
                mass+=inc-out;square+=(inc-out)*(inc+out)
                prod+=(inc-out)*int(ctr[i,j-1])
            e=W*square-mass*mass
            ss[i,j,0]=mass;ss[i,j,1]=e
            cov=W*prod-mass*cs
            if cov<=0 or e<MIN:gam=0
            if gam:gam=min(gam,((cov//base)*Q)//(root(e)+1))
        if not packet or gam==0:continue
        temp=TAU*gam-(root(Q*Q-TAU*TAU)+1)*(root(Q*Q-gam*gam)+1)
        lo[i]=max(0,temp*16)
    return samples,ctr,energy,ss,lo

@njit(cache=True)
def codes(uv,energy):
    out=np.empty((len(uv),D+1),'d')
    for i in range(len(uv)):
        e=energy[i]
        if e<MIN:
            # Source low norm must pass all cap tests, even disabled query caps.
            for j in range(D+1):out[i,j]=S
            continue
        den=root(e)
        remain=S*S
        err=2*BND*W
        for j in range(D):
            u=abs(int(uv[i,2*j]));v=abs(int(uv[i,2*j+1]))
            u0=max(0,u-err)//STEP;v0=max(0,v-err)//STEP
            u1=(u+err+STEP-1)//STEP;v1=(v+err+STEP-1)//STEP
            low=(S*root(2*(u0*u0+v0*v0)))//(den+1)
            high=(S*(root(2*(u1*u1+v1*v1))+1))//den+1
            out[i,j]=min(S,high)
            remain-=low*low
        assert remain>=0
        out[i,D]=min(S,root(remain)+1)
    return out

def bins(ctr,energy):
    # By construction both operands represent integers. Every partial sum lies within 53 bits.
    return codes(ctr@fourier(),energy)
@njit(cache=True)
def survivors(ix,src,qc,lo,nq,hop):
    k=0
    for z in ix:
        row=z//nq+hop;col=z%nq
        p=0
        for j in range(D+1):p+=int(src[row,j])*int(qc[col,j])
        if p>=lo[col]:ix[k]=z;k+=1
    return ix[:k]
@njit(cache=True)
def expand(ix,nq,raw,span,qs,qs_stat,meta,n):
    ans=[]
    for z in ix:
        i=span+z//nq;j=z%nq
        f=meta[i,0];u=meta[i,1];a=meta[i,2];v=meta[i,3]
        for r in range(min(G,n-j*B)):
            b=qs_stat[j,r,0];w=qs_stat[j,r,1]
            t=B*j+r
            if v<MIN or w<MIN:ans.append((f,t,u));continue
            dot=0
            for k in range(W):dot+=np.int64(raw[i,k])*qs[j,k+r]
            cov=W*dot-a*b
            # Compare with an outward lower rounded threshold using truncating
            # integer division, moving the exact same-to-nearest bound to both sides.
            if cov>0 and (cov//root(v)+1)*Q >= root(w)*TAU:ans.append((f,t,u))
    return ans

class Index:
    def __init__(self,src):
        self.index=[];self.bytes=0
        for edge in (0,1):
            parts=[]
            for f,x in enumerate(src):
                n=x.shape[1]-W+1
                if n<=HOPS*A:continue
                raw,ctr,e,ss,lo=proxy(x[edge],n,A,0,False)
                spec=bins(ctr,e)
                meta=np.column_stack((np.full(len(e),f,np.int64),np.arange(len(e),dtype=np.int64)*A,ss[:,0,:]))
                mask=np.arange(len(e))<len(e)-HOPS
                parts.append((spec,raw[:,:W],meta,mask))
            if not parts:continue
            info=tuple(np.concatenate(a) for a in zip(*parts))
            self.index.append(info)
            self.bytes+=sum(a.nbytes for a in info)
    def get(self,y):
        n=y.shape[1]-W+1-HOPS*A
        ans=[];cells=pre=post=0
        if n+HOPS*A<K:return [],(0,0,0)
        for edge,(spec,raw,meta,sel) in enumerate(self.index):
            caps=[]
            for hop in range(HOPS+1):
                sm,ctr,e,ss,lo=proxy(y[edge],n,B,hop*A,True)
                if hop==0:windows,stats=sm,ss
                caps.append((bins(ctr,e),lo))
            for l in range(0,len(raw),4096):
                t=min(l+4096,len(raw))
                for j in range(0,len(windows),256):
                    end=min(len(windows),j+256)
                    m=end-j
                    p=spec[l:t]@caps[0][0][j:end].T
                    cells+=p.size
                    ok=p>=caps[0][1][j:end]
                    ok[~sel[l:t]]=False
                    candidates=np.flatnonzero(ok)
                    pre+=len(candidates)
                    for h in range(1,HOPS+1):
                        c,lo=caps[h]
                        candidates=survivors(candidates,spec[l:],c[j:end],lo[j:end],m,h)
                    post+=len(candidates)
                    if len(candidates):
                        # keep global q packet index across tiles
                        ids=(candidates//m)*len(windows)+j+candidates%m
                        ans.extend(expand(ids,len(windows),raw,l,windows,stats,meta,n))
        return ans,(cells,pre,post)

def dyadic(row):
    # Retain the exact value represented by every input bit.
    m,e=np.frexp(row)
    if not np.isfinite(m).all():raise ValueError('finite input required')
    emin=min(0,int(e.min()))
    a=np.ldexp(m,53).astype(np.int64).tolist()
    shifts=(e-emin).tolist();base=a[0]<<shifts[0]
    a=[(v<<i)-base for v,i in zip(a,shifts)]
    # lower bound on integer E. W times unnormalized SSE > W/10^12
    return a,(W<<(2*(53-emin)))//(10**12)
class Exact:
    def __init__(self,a):
        if a.dtype!=np.float64 or a.ndim!=2 or a.shape[0]!=6 or not np.isfinite(a).all():
            raise ValueError('expected finite (6,N) binary64 array')
        self.a=a;self.data={}
    def row(self,h):
        if h not in self.data:self.data[h]=dyadic(self.a[h])
        return self.data[h]
def stats(x,y,i,j):
    a=x[i:i+W]; b=y[j:j+W]
    return sum(a),sum(b),sum(v*v for v in a),sum(v*v for v in b),sum(v*w for v,w in zip(a,b))
def point(x,y,i,j,h):
    a,fx=x.row(h);b,fy=y.row(h)
    sx,sy,xx,yy,xy=stats(a,b,i,j)
    e=W*xx-sx*sx;f=W*yy-sy*sy;c=W*xy-sx*sy
    return e>fx and f>fy and c>0 and 400*c*c>=361*e*f
def hit(x,y,i,j,h):
    valid={}
    def test(h):
        if h not in valid:valid[h]=point(x,y,i,j,h)
        return valid[h]
    if h>=0 and not test(h):return False
    return any(all(test(k) for k in g) for g in TRI if h<0 or h in g)
def diagonal(x,y,lag):
    t=max(0,-lag);u=t+lag
    n=min(x.a.shape[1]-u,y.a.shape[1]-t)-W+1
    if n<K:return []
    # Store exact squared scores of passing windows. Compare quotients by cross products.
    scores=[]
    for h in range(6):
        a,fx=x.row(h);b,fy=y.row(h)
        sx,sy,xx,yy,xy=stats(a,b,u,t)
        row=[None]*n;scores.append(row)
        for r in range(n):
            if r:
                i=u+r-1;j=t+r-1;x0=a[i];x1=a[i+W];y0=b[j];y1=b[j+W]
                sx+=x1-x0;sy+=y1-y0
                xx+=(x1-x0)*(x1+x0);yy+=(y1-y0)*(y1+y0);xy+=x1*y1-x0*y0
            e=W*xx-sx*sx;f=W*yy-sy*sy;c=W*xy-sx*sy
            if c<=0 or e<=fx or f<=fy:continue
            top=c*c;bot=e*f
            if 400*top>=361*bot:row[r]=(top,bot)
    out=[]
    for j,g in enumerate(TRI):
        s=-1;num=den=1
        for r,(a,b,c) in enumerate(zip(*(scores[k] for k in g))):
            if a and b and c:
                if s<0:s=r
                for p,q in (a,b,c):
                    if p*den<num*q:num=p;den=q
            elif s>=0:
                if r-s>=K:out.append((lag,j,t+s,t+r+W-1,num,den))
                s=-1;num=den=1
        if s>=0 and n-s>=K:out.append((lag,j,t+s,t+n+W-1,num,den))
    return out
def verify(src,y,pairs):
    valid=set();tested=set();out=[]
    for f,t,u in pairs:
        key=(f,u-t)
        if key in valid or (f,t,u) in tested:continue
        tested.add((f,t,u))
        if hit(src[f],y,u,t,-1):valid.add(key)
    for f,d in sorted(valid):
        for r in diagonal(src[f],y,d):out.append((f,*r))
    return sorted(out),len(valid)
def warm():
    rng=np.random.default_rng(761)
    a=rng.normal(size=(6,3000));x=Exact(a)
    p,_=Index([a]).get(a)
    r,n=verify([x],x,p)
    assert len(r)==4 and all(z[-1]==z[-2] for z in r)
