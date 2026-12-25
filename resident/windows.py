# Query-side proxy from ../cert.py, with packet size G=80.
from cert import *
G=80
A=160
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
