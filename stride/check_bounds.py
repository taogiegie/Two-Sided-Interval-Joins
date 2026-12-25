"""Recheck A10 scalar inequalities and finite cases. Python 3.10+, standard library.
Optional --cuda compares the reviewed source. Does not run CUDA or certify CPU scoring.
"""
import argparse
from fractions import Fraction as F
from hashlib import sha256
from math import gcd, isqrt
from pathlib import Path

WINDOWS = (128, 148, 256, 296, 400, 592, 800)
THRESHOLDS = (90, 95, 99)
MAXIMA = {90:F("0.200846"), 95:F("0.100597"), 99:F("0.020266")}
SOURCE = "281288777c5e026a15d07383901b0d714f959a97cf5998e313ded5c88feec4bf"


def require(cond, text):
    if not cond:
        raise ValueError(text)


def upper_root(x):
    n = 10**18
    y = F(isqrt(x.numerator*n*n//x.denominator)+1, n)
    require(0 < x < y*y, "rational square root upper bound")
    return y


def arithmetic():
    u, p = F(1, 2**53), F(1, 2**24)
    eta, lam = F("1e-300"), F("1e-35")
    floor, r0, r1 = F("1e-12"), F("1e-6"), 3*10**13
    require(F(1,2**1022) < eta and F(1,2**126) < lam, "normal minima")
    require(r0*r0 == floor and 800*10**24 < r1*r1, "norm limits")
    g = (1+u)**810-1
    a, b, k = F("1e-13"), F("1.1e-13"), F("2.1e-13")
    require(g < a and g + 1600*(1+g)*eta/floor < b, "sum and squares")
    require(1-b > F(".99")*(1+u), "negative sentinel impossible")
    f = (1+u)**3-1
    require(2*a+a*a+f*(1+a)**2 + 4*eta/floor < k, "squared sum correction")
    ee = b+k+u*(2+b+k)+eta/floor
    eps = F("2.64e-10")
    require(ee < F("3.3e-13") and 800*ee <= eps, "energy error")
    require(1-eps > F(".1")*(1+u), "positive branch")
    require((1+eps)*800*10**24 < 10**27, "upper energy")
    v = F("2e-9")
    require(((1-u)/(1+u))**2 > (1-v)**2*(1+eps), "scale lower")
    require(((1+u)/(1-u))**2 < (1+v)**2*(1-eps), "scale upper")
    require((128+eta)/((1-u)*(1-v)) < 129, "mean guard")
    dm = F("1.2e-13")
    require(a+f*(1+a)+4*eta/r0+(129*u+eta/r0)/(1-u) < dm, "mean error")
    require(129+dm+1 < 131, "sample magnitude")
    cast, scale = F("8e-6"), F("7e-8")
    require(131*p+lam/r0 < cast and 129*p+dm+lam/r0 < cast, "sample/mean cast")
    require(v+p*(1+v)+lam*r1 < scale, "scale cast")
    sub, prod, delta = F("16.1e-6"), F("16.3e-6"), F("33e-6")
    require(2*cast+p*(1+2*cast)+lam/r0 < sub, "subtraction")
    require(sub+(scale+p*(1+scale))*(1+sub)+lam < prod, "product")
    require(2*prod+p*(2+2*prod)+lam < delta, "coordinate difference")
    # tau/100 may use a rounded binary64 reciprocal. Bound 1 - tau/100
    # in absolute error, then multiply by two exactly and add the literal.
    ratio = (1+u)**2-1
    error = ratio + u*(1+ratio)
    err_limit = 2*error+F(".006")*u+u*(2*(1+error)+F(".006")*(1+u))
    require(err_limit < F("1e-14"), "threshold error before cast")
    for w in WINDOWS:
        step = 1 if w%37 == 0 else 37
        require(gcd(w,step)==1 and len({step*i % w for i in range(w)})==w, "permutation")
        for tau in THRESHOLDS:
            budget = 2*(1-F(tau,100))
            length = upper_root(budget) + upper_root(F(w))*delta
            bound = (1+p)**(w+1)*(length**2 + 2*w*lam)
            lower = (budget+F(".006")-F("1e-14"))*(1-p)
            require(bound < MAXIMA[tau] < lower, "prefix distance")
            # Decimal output is rounded upwards using integer arithmetic.
            milli = (bound.numerator*10**9+bound.denominator-1)//bound.denominator
            print(f"PASS W={w:3d} tau={tau}  every prefix d < 0.{milli:09d}")
    print("PASS all scalar checks used rational arithmetic")


def offsets(k):
    for j in range(1,8):
        depth = j.bit_length()-1
        h = ((2*(j-(1<<depth))+1)*k) >> (depth+1)
        require(0 <= h < k, "legal cut")
        yield h


def cuts():
    count = single = 0
    # Translate a to zero. Bits at failed window starts are set.
    for k in range(1,8):
        hs = tuple(offsets(k))
        for b in range(k):
            valid_mask = (1<<k)-1
            for w in range(b,k):
                common = (1<<w)|(1<<b)|(1<<(k-1))
                for failed in range(1<<(b+k)):
                    count += 1
                    left, right = 0, b
                    mask = failed & common
                    if mask:
                        left = right+1
                    else:
                        for h in hs:
                            r = b-h
                            if r >= left and (failed >> r) & 1:
                                left = r+1
                            if r < right and (failed >> (r+k)) & 1:
                                right = r
                            if left > right:
                                break
                    # Oracle intersects every failed tested position,
                    # including those skipped by interval pruning.
                    for h in hs:
                        r = b-h
                        for pos in (r,r+k):
                            if 0 <= pos < b+k:
                                mask |= failed & (1<<pos)
                    expected = [s for s in range(b+1) if not ((mask>>s)&valid_mask)]
                    require(expected == list(range(left,right+1)), "cut oracle mismatch")
                    single += len(expected)==1
    print(f"PASS {count:,} truth patterns including {single:,} one-start survivors")


def enumeration(A,D,k,grid):
    plans = []
    for tid in range((A+k-1 if grid else A+D)+1):
        lo = 0 if grid else max(0,D-tid)
        hi = D if grid else min(D,A+D-tid)
        for base in range(lo,hi+1,k):
            w = base+k-1 if grid else min(base+k-1,hi)
            d = tid-w if grid else tid-D
            if d < -D or d > A:
                continue
            a = max(base,-d) if grid else base
            b = min(D,base+k-1,A-d) if grid else w
            if b < a:
                continue
            require(0<=a<=b<=D and 0<=a+d<=b+d<=A, "legal interval")
            require(b<=w<=a+k-1 and 0<=w+d<=A+k-1, "common witness")
            plans.append((d,a,b,w))
    return plans


def geometry():
    shapes = starts = 0
    for k in range(1,8):
        for A in range(13):
            for D in range(13):
                shapes += 1
                expected = [(p,u) for p in range(D+1) for u in range(A+1)]
                for grid in (False, True):
                    seq = enumeration(A,D,k,grid)
                    actual = [(p,p+d) for d,a,b,w in seq for p in range(a,b+1)]
                    require(sorted(actual)==expected, "start-pair multiplicity")
                    starts += len(actual)
    print(f"PASS {shapes:,} small shapes, {starts:,} start pairs summed over both alignments")
    # For each K in the host range, check clipped slabs at extremal
    # start combinations and unique grid thread by inverse mapping.
    total = 0
    for k in range(501,3002):
        tuple(offsets(k))
        for A,D in [(0,0),(0,k-1),(k-1,0),(k,k+1),(2*k+1,3*k-1),(3*k-1,2*k+1)]:
            for p in {0,D//2,D,min(k-1,D),min(k,D)}:
                for u in {0,A//2,A,min(k-1,A),min(k,A)}:
                    d = u-p
                    lo,hi = max(0,-d),min(D,A-d)
                    for grid in (True,False):
                        origin = 0 if grid else lo
                        base = origin+((p-origin)//k)*k
                        a,b = max(lo,base), min(hi,base+k-1)
                        w = base+k-1 if grid else b
                        tid = w+d if grid else D+d
                        require(a<=p<=b<=w<=a+k-1, "truncated coverage")
                        require(0<=tid<=(A+k-1 if grid else A+D), "thread range")
                        total += 1
    print(f"PASS {total:,} clipped-boundary checks across K=501..3001")
    I = 2**31-1
    require(7*3001<=I and 2*10**6+128<=I and 37*799<=I, "32-bit small products")
    require(I*I < 2*2**61, "unsigned counter bound")



def compact_check(filename):
    body = filename.read_text(encoding="utf8").strip()
    require(sha256(body.encode()).hexdigest() ==
            "1fc024662aac68ab033160566c7bfc0077a31fa6b3b29d14dbdd9e60d1ac4e22",
            "split.cu differs from the reviewed source")
    # Every h=1..7 has 0<off<K under this specialization. Set a=0
    # by translation. Failed witnesses are already rejected by Grid.
    k = 2001
    hs = tuple(offsets(k))
    require(min(hs)>0 and max(hs)<k, "proper split offsets")
    patterns = groups = 0
    for b in (0,1,249,250,500,999,1000,1500,1750,1999,2000):
        for w in sorted({b,(b+k-1)//2,k-1}):
            groups += 1
            lane_tests = [(k-1,b+1,b),(b,b+1,b)]
            for off in hs:
                r = b-off
                if r>=0:
                    lane_tests.append((r,r+1,b))
                lane_tests.append((r+k,0,r))
            require(all(0<=t<=b+k-1 for t,l,u in lane_tests), "illegal lane")
            bits = {t:1<<i for i,t in enumerate(sorted({t for t,l,u in lane_tests if t!=w}))}
            bits[w] = 0
            for failures in range(1<<(len(bits)-1)):
                patterns += 1
                # Independent run-membership oracle, one bit per start.
                valid = (1<<(b+1))-1
                for t,bit in bits.items():
                    if failures&bit:
                        low,high=max(0,t-k+1),min(t,b)
                        valid &= ~(((1<<(high-low+1))-1)<<low)
                # Simultaneous max/min of constraints from all active lanes.
                L,U=0,b
                for t,l,u in lane_tests:
                    if failures&bits[t]:
                        L,U=max(L,l),min(U,u)
                require(valid==(((1<<(U-L+1))-1)<<L if L<=U else 0), "compact survivor set")
                # Original order can skip tests whose restriction is redundant.
                L,U=0,b
                if failures&(bits[k-1]|bits[b]):
                    L=b+1
                for h in hs:
                    if L>U:
                        break
                    r=b-h
                    if r>=L and failures&bits[r]:
                        L=r+1
                    if r<U and failures&bits[r+k]:
                        U=r
                require(bool(valid)==(L<=U), "Strip decision")
    for half in (0,16):
        mask=65535<<half
        sources = [{half+i} for i in range(16)]
        for offset in (8,4,2,1):
            require(all(mask & (1<<((half+i)^offset)) for i in range(16)), "mask membership")
            sources=[s|sources[i^offset] for i,s in enumerate(sources)]
        require(all(len(s)==16 for s in sources), "full reduction")
    print(f"PASS reviewed split.cu, {patterns:,} outcomes on {groups} clipped blocks, two shuffle masks")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda",type=Path,help="Compare filter10.cu with the reviewed source")
    parser.add_argument('--split',type=Path,help='Check split.cu and simultaneous pruning')
    args=parser.parse_args()
    if args.split:
        compact_check(args.split)
    if args.cuda:
        # Normalize LF vs CRLF and trim leading/trailing blank space only.
        check = sha256(args.cuda.read_text(encoding="utf8").strip().encode()).hexdigest()
        require(check==SOURCE,"filter10.cu differs from the reviewed template")
        print("PASS reviewed filter10.cu source")
    arithmetic()
    cuts()
    geometry()


if __name__=="__main__":
    main()

