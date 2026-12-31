"""CPU boundary regression. Static arithmetic uses the standard library.
Dynamic tests need NumPy and Numba, with compilation caches disabled.
Use --scalar for static checks only, or run all tests using ../verify{W}.py.
"""
from pathlib import Path
from fractions import Fraction as F
from hashlib import sha256
from argparse import ArgumentParser
from types import ModuleType

HERE = Path(__file__).resolve().parent
WINS = (128,256,400,800)
TAUS = (90,95,99)
CODE = dict(zip(WINS,[
    "c32d05bc51288df18090af996d60a6c626a0073cc474b97fea5d27c5b675340a",
    "ddffa39b9a18196671836353fe39faa5a2fcd82b970b90d03937e1efff665e6d",
    "6d8f230f216622ad283aed8558287ad347c80f76bd9e7440fa2993b165a6ec1d",
    "b70f426873312f0e67517ede799b7d4540866bd43886d433bade0c11ad95634e"]))


def check(b, msg):
    if not b:
        raise ValueError(msg)


def scalar():
    u=F(1,2**53)
    g=(1+u)**1100-1
    eps=F(1,2**17)
    H=2**20
    # Each of W initial terms and 2*255 subsequent signed terms in a block
    # sees at most 1100 factors. Tiny underflow errors are covered separately.
    m=F("1.8e-10")
    check(1310*((1+4*u)**2*g+11*u)+5000*F("1e-300") < m, "moment budget")
    corr_error=2*(1+4*u)*m+m*m/128+((1+u)**3-1)*(1+4*u+m/128)**2*800
    check(m+corr_error+2000*u+10*F("1e-300") < F("6e-10"), "centered moment")
    check(800*F(1,2**128)*(1+4*u)**2 < F("1e-12"), "tiny block")
    check((1-u)**5*F("1.0000000001") > 1, "energy cutoff")
    check((1+u)**8/(1-u)**8-1 < F("1e-12")*(1-u), "ratio allowance")
    e=F(1,2*H)+4*u
    check(2*(1+4*u)*e + e*e + 5*u < F("1e-6") < eps, "quantized covariance")
    check(32*((1+u)**8-1) < F("1e-13")*(1-u), "gap numerator allowance")
    check((1+u)**12/(1-u)**12-1 < F("1e-12")*(1-u), "gap quotient")
    check(F(1,2**200)*F("1e-13")/4 > F(1,2**1022), "positive upper gap")
    for w in WINS:
        Z=(w*H)**2
        bound=max((w+1)*H**2,2*Z)
        check(bound<2**63, "signed arithmetic")
        print(f"PASS W={w} max intermediate bound {bound:,} < 2^63")
    print("PASS centered moment, gap, cutoff, binary64 margins")


def verifier(w, folder):
    def digest(s):
        return sha256(s.strip().encode()).hexdigest()
    path=folder/("verify%d.py"%w)
    source=path.read_text(encoding="utf8")
    check(digest(source)==CODE[w],f"verify{w}.py digest")
    mod=ModuleType("audited"+str(w))
    exec(compile(source.replace("cache=True","cache=False"),str(path),"exec"),vars(mod))
    return mod


def asints(arr):
    # Convert via as_integer_ratio, independently of the verifier's frexp.
    pairs=[float(a).as_integer_ratio() for a in arr]
    scale=max(b for a,b in pairs)
    return [a*(scale//b) for a,b in pairs],scale


def exact(a,b,w):
    x,p=asints(a)
    y,q=asints(b)
    # Prefix sums of exact raw moments, unshifted and unnormalized.
    sums=[[0] for _ in range(5)]
    for s,t in zip(x,y):
        for v,k in zip((s,t,s*s,t*t,s*t),sums):
            k.append(k[-1]+v)
    for j in range(len(x)-w+1):
        sx,sy,xx,yy,xy=[k[j+w]-k[j] for k in sums]
        e=w*xx-sx*sx
        f=w*yy-sy*sy
        c=w*xy-sx*sy
        valid=(10**12*e>w*p*p and 10**12*f>w*q*q)
        yield valid,c,e*f


def compare(v,case,a,b):
    w=v.W
    n=len(a)-w+1
    z=np.empty((n,2),np.float64)
    v.enclosed(a,b,0,0,z)
    lo,hi=v.gap_bounds(a,b)
    check(np.isfinite(z).all() and np.isfinite(lo).all() and np.isfinite(hi).all(),case)
    below=above=equal=cuts=0
    for j,(ok,c,d) in enumerate(exact(a,b,w)):
        l,h=map(float,z[j])
        key=(w,case,j)
        if d>0:
            g=F(d-c*c,d)
            check(F(float(lo[j]))<=g<=F(float(hi[j])),("gap",key,g,lo[j],hi[j]))
        if ok and c>0:
            check(h>0 and (l<=0 or F(l)**2*d<=c*c) and c*c<=F(h)**2*d,("rho",key,l,h))
        for t in TAUS:
            truth=ok and c>0 and 10000*c*c>=t*t*d
            check(not (h<t/100.-v.SPACING and truth),("false reject",key,t))
            check(not (l>t/100.+v.SPACING and not truth),("false accept",key,t))
            equal+=int(ok and c>0 and 10000*c*c==t*t*d)
        below+=int(not ok)
        above+=int(ok)
        cuts+=int(hi[j]<1.)
    return below,above,equal,cuts


def tests(v):
    w=v.W
    rng=np.random.default_rng(418+w)
    n=w+514
    a=rng.standard_normal(n)
    b=rng.standard_normal(n)
    alt=np.where(np.arange(n)%2==0,1.,-1.)
    floor=1e-6/w**.5
    cases=[
        ("constants",alt*0.+1,a),("subnormals",alt*5e-324,alt),
        ("opposite",a,-a),("equal",a,a.copy()),("unrelated",a,b),
        ("high-offset",1e11+a,1e11+a+.0001*b),
        ("saturated-quantizer",alt*np.nextafter(1.,0.),alt*(1.-2.**-8)),
        ("near-degenerate",1+1e-10*a,1+1e-10*b),
        ("extreme-magnitude",alt*1e12,alt*1e12-b),
        ("mixed-block",np.r_[1e12,alt[1:]*floor*2],np.r_[1e12,alt[1:]*floor*2]),
        ("scaled-cancellation",np.r_[0.,1.+1e-9*a[1:]],np.r_[0.,1.+1e-9*b[1:]])]
    for s in (np.nextafter(floor,0.),floor,np.nextafter(floor,np.inf)):
        cases.append(("boundary-energy",alt*s,alt*s))
    for d in (-3,-4,-5,-15,-32,-50,-64,-100,-101):
        cases.append((f"gap2^{d}",a,a+2.**d*b))
    for exp in (-70,-64,-60,-31,-25,-24,0,30):
        cases.append((f"scale2^{exp}",a*2.**exp,(a+.01*b)*2.**exp))
    # Integer vectors have means zero and true correlations t/100.
    for tau,sq in [(90,[43,7,1,1]),(95,[31,3,2,1]),(99,[14,1,1,1])]:
        check(sum(u*u for u in sq)+tau*tau==10000,"sum of squares")
        for direction in (-1,0,1):
            x=np.zeros(w)
            y=x.copy()
            x[:2]=1,-1
            y[:10]=[r for v0 in [tau]+sq for r in (v0,-v0)]
            if direction:
                y[0]=np.nextafter(y[0],np.inf if direction==1 else 0.)
            a0,b0=[np.resize(row,n) for row in (x,y)]
            cases.append((f"rho={tau}, direction={direction}",a0,b0))
            v.T=tau
            v.K=501
            x6=np.tile(a0,(6,1))
            y6=np.tile(b0,(6,1))
            z,_,m=v.solve([v.Exact(x6)],v.Exact(y6),[(0,0,0)])
            ok,cc,dd=next(exact(a0,b0,w))
            pass0=ok and cc>0 and 10000*cc*cc>=tau*tau*dd
            check(pass0==(direction>=0),("threshold truth",w,tau,direction))
            check(len(z)==(4 if pass0 else 0),("solve count",w,tau,direction))
            for f,d,h,i,j,num,den in z:
                check((f,d,i,j)==(0,0,0,n) and F(num,den)==F(cc*cc,dd),
                      ("solve boundary/score",w,tau,direction))
    # Directly exercise the repeated-score minimizer and identical-window shortcuts.
    for y1 in (a.copy(),a+2.**-24*b):
        v.T=99
        v.K=501
        x6=np.tile(a,(6,1))
        y6=np.tile(y1,(6,1))
        z,_,m=v.solve([v.Exact(x6)],v.Exact(y6),[(0,0,0)])
        weakest=min(F(c*c,e) for ok,c,e in exact(a,y1,w))
        check(len(z)==4 and all((i,j)==(0,n) and F(num,den)==weakest
              for f,d,h,i,j,num,den in z),("tie minimizer",w))
        check(m['tied_edges']>0,("tie path missed",w))
    ans=[compare(v,*case) for case in cases]
    totals=tuple(map(sum,zip(*ans)))
    print(f"PASS W={w} rows={len(ans)} windows={sum(totals[:2])} "
          f"low_energy={totals[0]} valid_energy={totals[1]} "
          f"threshold_ties={totals[2]} nontrivial_gap={totals[3]} solver_trials=11")
    return totals


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--scalar",action="store_true")
    parser.add_argument("--folder",type=Path,default=HERE.parent)
    args=parser.parse_args()
    scalar()
    if not args.scalar:
        import numpy as np
        import numba
        print("NumPy",np.__version__,"Numba",numba.__version__)
        totals=[]
        for w in WINS:
            totals.append(tests(verifier(w,args.folder)))
        print("TOTAL low, valid, ties, tightened",*map(sum,zip(*totals)))
