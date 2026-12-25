"""Supplementary test. Independently recompute rational scores on selected stored post-filter arrays."""
from score6 import *
from fractions import Fraction
def chosen(z):
    order=ints(z/'truth_checks.csv');runs=ints(z/'truth_runs.csv');rows=ints(z/'answers.csv')
    for v in order:
        k=v['query'];n=v['processed']
        elig=[]
        for j,r in enumerate(rows):
            if r['query']!=k or r['mode']!='split':continue
            p=r['phase'];a=r['start'];b=r['end']
            t,=[t for t in runs if t['query']==k and 2*t['start']<=5*a+p and 5*b+p<=2*t['end']]
            delta=abs(5*r['lag']-p-2*(t['source_start']-t['start']))
            elig.append((r['source']==k and delta<=5,b-a,j,r,delta,t))
        if not elig:continue
        for m,(ok,l,j,r,err,t) in enumerate(sorted(elig)):
            if m and ok:break
            yield j,r,err,t
def dyadic(v):
    pairs=[f.as_integer_ratio() for f in v.tolist()]
    scale=max(d for n,d in pairs)
    return [n*(scale//d) for n,d in pairs],scale
def exact(z,r,t):
    import numpy as np
    leads=[v['leads'].split() for v in read('groups.csv')]
    order=sorted(set(sum(leads,[])))
    u,v,w=[order.index(leads[r['group']][j]) for j in ((0,1,2),(0,1,3),(0,2,3),(1,2,3))[r['triangle']]]
    p=r['phase'];a=r['start'];b=r['end'];d=r['lag']
    X=np.load(Path('scratch')/('r'+r['source']+'0.npy'),mmap_mode='r')
    Y=np.load(Path('scratch')/('d'+r['query']+str(p)+'.npy'),mmap_mode='r')
    left=(a+d>0 and (a-1)*5+p>=2*t['start'])
    right=(b+d<X.shape[1] and (b+1)*5+p<=2*t['end'])
    lo=a-int(left);hi=b+int(right)
    best=(1,1);count=0;fl=fr=0
    for e,f in [(u,v),(u,w),(v,w)]:
        x,cx=dyadic(X[e,lo+d:hi+d]-X[f,lo+d:hi+d])
        y,cy=dyadic(Y[e,lo:hi]-Y[f,lo:hi])
        A=B=C=D=E=0
        for j,(s,q) in enumerate(zip(x,y)):
            A+=s;B+=q;C+=s*s;D+=q*q;E+=s*q
            if j<399:continue
            if j>=400:
                x0=x[j-400];y0=y[j-400]
                A-=x0;B-=y0;C-=x0*x0;D-=y0*y0;E-=x0*y0
            vx=400*C-A*A;vy=400*D-B*B;xy=400*E-A*B
            valid=xy>0 and vx*10**12>400*cx*cx and vy*10**12>400*cy*cy and 400*xy*xy>=361*vx*vy
            if j+lo-399<a:fl+=int(not valid);continue
            if j+lo>=b:fr+=int(not valid);continue
            assert valid;count+=1
            if xy*xy*best[1]<vx*vy*best[0]:best=(xy*xy,vx*vy)
    assert best[0]*r['den']==best[1]*r['num'] and count==3*(b-a-399)
    assert (not left or fl>0) and (not right or fr>0)
    return dict(windows=count,min_num=best[0],min_den=best[1],left='boundary' if not left else fl,right='boundary' if not right else fr)
def run(z,check):
    rows=[]
    for i,r,e,t in chosen(z):
        rows.append(dict(index=i,query=r['query'],abs_error_ms=e,source=r['source']))
    if not check:
        for m,(i,r,e,t) in zip(rows,chosen(z)):m.update(exact(z,r,t))
        write(z/'exact.csv',rows)
    a=read(z/'exact.csv')
    assert len(rows)==len(a)
    for v,b,(i,r,e,t) in zip(rows,a,chosen(z)):
        assert all(str(v[k])==b[k] for k in v)
        assert int(b['min_num'])*r['den']==int(b['min_den'])*r['num']
        assert int(b['windows'])==3*(r['end']-r['start']-399)
        assert b['left'] in ('boundary','1','2','3') and b['right'] in ('boundary','1','2','3')
    print(z,len(rows),sum(int(a0['windows']) for a0 in a))
if __name__=='__main__':
    for q in sys.argv[1:]:run(Path('wave'+q),False)
