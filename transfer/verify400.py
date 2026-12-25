import numpy as np,math
from numba import njit
TRI=((0,2,4),(0,3,5),(1,2,3),(1,4,5))
W=400
K=2001
T=95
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
    return e>fx and f>fy and c>0 and 10000*c*c>=T*T*e*f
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
            if 10000*top>=T*T*bot:row[r]=(top,bot)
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
GUARD=6.e-9
SPACING=1.e-12
BLOCK=256
@njit(cache=True)
def enclosed(a,b,u,t,z): # same signed interval for the whole represented dot only if uncertain
    aa=np.empty(BLOCK+W-1);bb=np.empty(BLOCK+W-1)
    for start in range(0,len(z),BLOCK):
        n=min(len(z)-start,BLOCK);length=n+W-1
        ax=a[u+start];bx=b[t+start]
        maxa=maxb=0.
        for j in range(length):
            aa[j]=a[u+start+j]-ax;bb[j]=b[t+start+j]-bx
            maxa=max(maxa,abs(aa[j]));maxb=max(maxb,abs(bb[j]))
        if not math.isfinite(maxa) or not math.isfinite(maxb):
            for i in range(start,start+n):z[i,0]=-2.;z[i,1]=2.
            continue
        p=math.frexp(maxa)[1];q=math.frexp(maxb)[1]
        if maxa==0. or maxb==0. or p < -64 or q < -64:
            for i in range(start,start+n):z[i,0]=-2.;z[i,1]=-1.
            continue
        cuta=math.ldexp(1.e-12,-2*min(0,p));cutb=math.ldexp(1.e-12,-2*min(0,q))
        for j in range(length):
            aa[j]=math.ldexp(aa[j],-p);bb[j]=math.ldexp(bb[j],-q)
        sx=sy=xx=yy=xy=0.
        for j in range(W):
            a0=aa[j];b0=bb[j]
            sx+=a0;sy+=b0;xx+=a0*a0;yy+=b0*b0;xy+=a0*b0
        for j in range(n):
            if j:
                a0=aa[j-1];b0=bb[j-1];a1=aa[j+W-1];b1=bb[j+W-1]
                sx+=a1-a0;sy+=b1-b0;xx+=a1*a1-a0*a0;yy+=b1*b1-b0*b0
                xy+=a1*b1-a0*b0
            vx=xx-sx*sx/W;vy=yy-sy*sy/W;p0=xy-sx*sy/W
            lo=-2.;hi=2.
            if p0<-GUARD:hi=-1.
            elif vx>GUARD+cuta*1.0000000001 and vy>GUARD+cutb*1.0000000001:
                # Strict extra guard keeps the denominator away from underflow if a rounded
                # subtraction leaves only a few ulps.
                hi=min(1.,(p0+GUARD)/math.sqrt((vx-GUARD)*(vy-GUARD))+SPACING)
                if p0>GUARD:lo=(p0-GUARD)/math.sqrt((vx+GUARD)*(vy+GUARD))-SPACING
            z[start+j,0]=lo;z[start+j,1]=hi
@njit(cache=True)
def broad(a,b,u,t,threshold):
    z=np.empty((1,2))
    s=np.empty(6)
    for h in range(6):
        enclosed(a[h],b[h],u,t,z)
        s[h]=z[0,1]
    for i in range(4):
        h,j,k=TRI[i]
        if min(s[h],s[j],s[k])>=threshold-SPACING:return True
    return False
@njit(cache=True)
def table(a,b,u,t,n):
    z=np.empty((6,n,2))
    for h in range(6):enclosed(a[h],b[h],u,t,z[h])
    return z

def precise_one(a,b,i,j):
    x,_=dyadic(a[i:i+W]);y,_=dyadic(b[j:j+W])
    sx,sy,xx,yy,xy=stats(x,y,0,0)
    e=W*xx-sx*sx;f=W*yy-sy*sy;c=W*xy-sx*sy
    return c*c,e*f
P=20
H=1<<P
Z=(W*H)**2
EPS=2.**-17
@njit(cache=True)
def gap_bounds(a,b):
    # Bound 1-rho^2 after rescaling x,y together and their residual separately.
    length=len(a);n=length-W+1
    p=q=0.
    for i in range(length):
        p=max(p,abs(a[i]),abs(b[i]))
        q=max(q,abs(b[i]-a[i]))
    if q==0.:return np.zeros(n),np.zeros(n)
    ex=math.frexp(p)[1];er=math.frexp(q)[1]
    if not math.isfinite(q) or abs(ex)>400 or abs(er)>400 or not -100<=er-ex<=-4:
        return np.zeros(n),np.ones(n)
    low=np.zeros(n);high=np.ones(n)
    x=np.empty(length,np.int64);y=np.empty_like(x);r=np.empty_like(x)
    for i in range(length):
        x[i]=int(round(math.ldexp(a[i],P-ex)))
        y[i]=int(round(math.ldexp(b[i],P-ex)))
        r[i]=int(round(math.ldexp(b[i]-a[i],P-er)))
    sx=sy=sr=xx=yy=rr=xr=0
    for i in range(length):
        u,v,d=x[i],y[i],r[i]
        sx+=u;sy+=v;sr+=d;xx+=u*u;yy+=v*v;rr+=d*d;xr+=u*d
        if i>=W:
            u,v,d=x[i-W],y[i-W],r[i-W]
            sx-=u;sy-=v;sr-=d;xx-=u*u;yy-=v*v;rr-=d*d;xr-=u*d
        if i<W-1:continue
        A=(W*xx-sx*sx)/Z
        B=(W*yy-sy*sy)/Z
        D=(W*rr-sr*sr)/Z
        J=abs((W*xr-sx*sr)/Z)
        if min(A,B)<=2*EPS:continue
        bot=(A-EPS)*(B-EPS)
        l=(A-EPS)*(D-EPS)-(J+EPS)**2
        h=(A+EPS)*(D+EPS)-max(0.,J-EPS)**2
        low[i-W+1]=math.ldexp(max(0.,(l-1.e-13)/((A+EPS)*(B+EPS)))*(1.-1.e-12),2*(er-ex))
        high[i-W+1]=math.ldexp(max(0.,(h+1.e-13)/bot)*(1.+1.e-12),2*(er-ex))
    return low,high
def residual(x,y,lag,metrics):
    t=max(0,-lag);u=t+lag
    n=min(x.a.shape[1]-u,y.a.shape[1]-t)-W+1
    if n<K:return []
    scores=table(x.a,y.a,u,t,n)
    lo=scores[:,:,0];hi=scores[:,:,1]
    uncertain=(hi>=(T/100.)-SPACING)&(lo<=(T/100.)+SPACING)
    if np.count_nonzero(uncertain)>max(8,n//1000):
        metrics['fallback']+=1
        return diagonal(x,y,lag)
    good=lo>(T/100.)+SPACING
    for h,a in zip(*np.nonzero(uncertain)):
        i=u+int(a);j=t+int(a)
        good[h,a]=point(Exact(x.a[:,i:i+W]),Exact(y.a[:,j:j+W]),0,0,int(h))
    out=[];cache={}
    for h,g in enumerate(TRI):
        m=good[list(g)].all(axis=0)
        d=np.diff(np.r_[0,m.astype('i1'),0])
        for i,j in zip(np.flatnonzero(d==1).tolist(),np.flatnonzero(d==-1).tolist()):
            if j-i<K:continue
            u0=min(hi[e,i:j].min() for e in g)
            num=den=1
            for e in g:
                idx=np.flatnonzero(lo[e,i:j]<=u0)
                if len(idx)>max(16,n//500):
                    metrics['tied_edges']+=1;metrics['before']+=len(idx)
                    a=x.a[e,u+i:u+j+W-1];b=y.a[e,t+i:t+j+W-1]
                    left,right=gap_bounds(a,b)
                    if not right.any():idx=idx[:1]
                    else:idx=idx[right[idx]>=left.max()]
                    metrics['after']+=len(idx)
                    if len(idx)>max(16,n//500):
                        metrics['fallback']+=1
                        return diagonal(x,y,lag)
                for pos in idx.tolist():
                    key=(e,i+pos)
                    if key not in cache:
                        cache[key]=precise_one(x.a[e],y.a[e],u+i+pos,t+i+pos)
                        metrics['exact_min_windows']+=1
                    p,q=cache[key]
                    if p*den<num*q:num,den=p,q
            out.append((lag,h,t+i,t+j+W-1,num,den))
    return out
def solve(src,y,pairs):
    valid=set();tested=set();out=[]
    m=dict(tied_edges=0,before=0,after=0,fallback=0,exact_min_windows=0)
    for f,t,u in pairs:
        key=(f,u-t)
        if key in valid or (f,t,u) in tested:continue
        tested.add((f,t,u))
        if broad(src[f].a,y.a,u,t,T/100.):valid.add(key)
    for f,lag in sorted(valid):
        for r in residual(src[f],y,lag,m):out.append((f,*r))
    return sorted(out),len(valid),m
