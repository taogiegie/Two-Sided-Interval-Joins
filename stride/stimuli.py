"""Exact dyadic oracle and stress pairs from the archived boundary suite."""
import math
import numpy as np
from fractions import Fraction

def exact(x,y,tau):
    w=len(x)
    def dyad(x):
        pairs=[float(a).as_integer_ratio() for a in x];d=max(q for p,q in pairs)
        return [p*(d//q) for p,q in pairs],d
    x,a=dyad(x);y,b=dyad(y)
    e=w*sum(z*z for z in x)-sum(x)**2
    f=w*sum(z*z for z in y)-sum(y)**2
    c=w*sum(m*n for m,n in zip(x,y))-sum(x)*sum(y)
    ok=e*10**12>w*a*a and f*10**12>w*b*b and c>0
    score=Fraction(c*c,e*f) if ok else None
    equal=bool(ok and 10000*c*c==tau*tau*e*f)
    return bool(ok and 10000*c*c>=tau*tau*e*f),equal,score
def stimuli(w,t):
    v={90:[1,3,3,1],95:[1,6,1,1,1],99:[1,13,5,2,1]}[t]
    x=np.zeros(w);x[:2*len(v):2]=v;x[1:2*len(v):2]=-np.asarray(v)
    y=x.copy();y[:2]*=-1
    assert exact(x,y,t)[1]
    rng=np.random.default_rng(w*100+t)
    for offset in (0,2**25,2**39):
        for exponent in (-23,-8,0,12,24):
            scale=math.ldexp(1.0,exponent)
            for j in range(3):
                frame=rng.permutation(w)
                a=offset+scale*x;b=offset+scale*y
                for d in (-1,0,1):
                    c=b.copy()
                    if d:c[0]=np.nextafter(b[0],np.inf if d>0 else -np.inf)
                    yield f'dc{offset}_p{exponent}_perm{j}_{d}',a[frame],c[frame]
    z=np.resize(np.array([1.,-1.]),w)
    q=math.sqrt(1e-12/w)
    for i in range(-8,9):
        val=q
        for j in range(abs(i)):val=np.nextafter(val,np.inf if i>0 else 0.)
        a=z*val
        yield f'energy_{i}',a,a.copy()
    yield 'anticorrelation',z,-z
    yield 'constant',z,z*0
    yield 'subnormal',z*np.nextafter(0.,1.),z*np.nextafter(0.,1.)
    yield 'mixed_scales',z*2.**-17,z*2.**38
    yield 'high_dc',2.**39+z*0.0001220703125,2.**39+z*0.0001220703125
