"""Recompute numerical margins for screening and verification. Python 3.9+, standard library.

This checks scalar inequalities and the construction of the trigonometric
table, independently of any measured GPU outputs or vendor library behavior.
"""
from decimal import Decimal as D, getcontext
from fractions import Fraction as F
from math import gcd
from struct import pack, unpack

getcontext().prec = 72
u, v = D(2) ** -53, D(2) ** -24

def gamma(n, unit=u):
    return n * unit / (1 - n * unit)

def binary32(d):
    return D.from_float(unpack("<f", pack("<f", float(d)))[0])

def quick():
    delta = D('33e-6')
    elementary_error = 2 * (264*v + D('1e-9')) + D('2.1') * v
    assert elementary_error < delta
    maximum = D(0)
    for w in range(2, 801):
        step = 37 if gcd(w, 37) == 1 else 1
        assert len({i * step % w for i in range(w)}) == w
        # Error of the two sums and their subtraction, in units of V.
        square = (1+gamma(w+1))**2 * (1+gamma(2)) - 1
        variance = gamma(w+3) + square + (2 + gamma(w+3) + square) * u
        assert variance < 4 * gamma(w+8)
        assert 4 * w * gamma(w+8) < D('2.88e-10')
        assert gamma(w+3)+129*u/(1-u) < D('2e-13')
        for t in (90, 95, 99):
            threshold = D(t) / 100
            gap = 2 * (1 - threshold)
            total = (1+v)**(w+1) * ((gap.sqrt()+D(w).sqrt()*delta)**2 + 2*w*D('1e-35'))
            maximum = max(maximum, total-gap)
            assert total-gap < D('0.000846')
            assert binary32(gap+D('0.006')) - total > D('0.005')
    print("Full-grid difference error", float(elementary_error))
    print("Largest excess for widths 2..800", float(maximum))

def table():
    def atan(z):
        terms = [F((-1)**i, (2*i+1) * z**(2*i+1)) for i in range(17)]
        return sum(terms[:-1]), sum(terms)
    la, ua = atan(5)
    lb, ub = atan(239)
    pi = F(3141592653589793, 10**15)
    assert pi < 16*la-4*ub < 16*ua-4*lb < pi + F(1,10**15)
    scale = 1<<23
    max_error = F(0)
    for k in range(101):
        a = pi*k/200
        term = value = F(1)
        for i in range(1,14):
            term *= -a*a/((2*i-1)*(2*i))
            value += term
        radius = abs(term)*a*a/(27*28) + F(1,10**15)
        error = abs(round(value*scale)-value*scale)+radius*scale
        assert error < 1
        max_error = max(error,max_error)
    print("Maximum certified table error in stored integer units", float(max_error))

def packet():
    w, L, Q, B, H, kappa = 400, 4096, 1<<20, 1<<19, 1<<23, 2048
    assert (2*w*L)**2 == 10737418240000
    assert 19*Q//20 - 2*Q//L == 995635
    assert 2*Q//L == 512
    assert 2*B*w*H < 1<<52
    assert 2*w*w*(2*B)**2 < 1<<59
    assert (1<<59)*Q < (2*w*L)*(1<<58)
    assert 2*kappa*kappa == 1<<23
    assert all(unpack("<e",pack("<e",i))[0]==i for i in range(kappa+1))
    print("Packet energy floor, threshold, table range and integer code range verified")

def verifier():
    for w in range(2,801):
        a = 2*(w+510)*gamma(w+267)
        err = 3*a+a*a/w+gamma(4)*((w+a)**2/w+w+a)
        assert err < D('9.4e-10')
        if w <= 400:
            assert err < D('4.1e-10')
        if w in (400,800):
            print("Centered sum bound at width",w,float(err))
    # Width-sweep residual filter, including the generated W=400 verifier.
    eta = D(2)**-20
    assert 4*eta+2*eta*eta+D("1e-13") < D(2)**-17
    assert 2*800**2*(1<<20)**2 < 1<<61

    # Numerical companion, Section 6: original fixed-width residual filter
    # in resident/residual.py and transfer/C/residual.py (W=400).
    # Half a grid step plus an allowance for binary64 residual subtraction.
    eta400 = D(2)**-23 + D(2)**-52
    error400 = 4*eta400 + 2*eta400**2 + D("1e-13")
    radius400 = D(2)**-20
    integer_bound400 = 2*400**2*(1 << 22)**2
    assert error400 < radius400, "Fixed-width covariance bound exceeds the radius"
    assert integer_bound400 < (1 << 63), "Fixed-width numerator exceeds int64"
    print("Resident residual filter (W=400, grid=2^-22): covariance error bound",
          float(error400), "< radius", float(radius400))
    print("Resident residual filter (W=400): integer numerator bound",
          integer_bound400, "<", 1 << 63)

def external():
    alpha = D('1e-7')
    for operations, limit in [(401,"2.42e-5"),(800,"4.8e-5")]:
        delta = 2*alpha+alpha**2+gamma(operations,v)*(1+alpha)**2
        assert delta < D(limit)
        assert delta < D("0.95") - binary32("0.9499")
        print("Conditional dot error with", operations,"roundings",float(delta))

if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable arithmetic checks.")
    quick()
    table()
    packet()
    verifier()
    external()

