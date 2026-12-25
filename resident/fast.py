"""Certified trigger plus interval screening and exact fallback. Score minimizers remain rational."""
from cert import *
GUARD=2.e-9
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
def broad(a,b,u,t):
    z=np.empty((1,2))
    s=np.empty(6)
    for h in range(6):
        enclosed(a[h],b[h],u,t,z)
        s[h]=z[0,1]
    for i in range(4):
        h,j,k=TRI[i]
        if min(s[h],s[j],s[k])>=.95-SPACING:return True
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
