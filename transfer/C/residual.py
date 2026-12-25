"""A certified minimizer filter for near copies. Additional ablation separate from frozen fast.py."""
from search import *
from fast import table,TRI,SPACING,point,diagonal,precise_one,broad,njit
from time import perf_counter
P=22
H=1<<P
Z=(W*H)**2
EPS=2.**-20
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
    uncertain=(hi>=.95-SPACING)&(lo<=.95+SPACING)
    if np.count_nonzero(uncertain)>max(8,n//1000):
        metrics['fallback']+=1
        return diagonal(x,y,lag)
    good=lo>.95+SPACING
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
        if broad(src[f].a,y.a,u,t):valid.add(key)
    for f,lag in sorted(valid):
        for r in residual(src[f],y,lag,m):out.append((f,*r))
    return sorted(out),len(valid),m
def run(kind='closed',folder='tie'):
    import json,psutil
    from big.test import arrays,rows
    p=psutil.Process()
    if 4 in p.cpu_affinity():p.cpu_affinity([4])
    setup()
    v=np.random.default_rng(444).normal(size=(6,2700))
    solve([Exact(v)],Exact(v),[(0,0,0)])
    x,fs=arrays('sources','src');y,qs=arrays('queries','qry')
    dst=ROOT/folder;dst.mkdir(exist_ok=True)
    t=perf_counter();db=Combined(x);build=perf_counter()-t
    logs=[];hits=[]
    for key,b in zip(qs,y):
        t=perf_counter();pairs,meta=db.get(b,kind);mid=perf_counter()
        out,num,m=solve([Exact(z) for z in x],Exact(b),pairs)
        elapsed=perf_counter()-t
        logs.append(dict(query=key,seconds=elapsed,verify=elapsed-(mid-t),hits=len(out),**m))
        for f,d,h,i,j,top,bot in out:
            hits.append(dict(query=key,source=fs[f],lag=d,triangle=h,start=i,end=j,num=str(top),den=str(bot)))
    truth=rows(ROOT/'big/closed_hits.csv')
    assert len(hits)==len(truth)
    for a,b in zip(hits,truth):
        assert all(str(a[k])==b[k] for k in ('query','source','lag','triangle','start','end'))
        assert int(a['num'])*int(b['den'])==int(a['den'])*int(b['num'])
    save(dst/'queries.csv',logs);save(dst/'hits.csv',hits)
    res={k:sum(z[k] for z in logs) for k in logs[0] if k!='query'}
    res.update(build=build,total=build+res['seconds'],peak=p.memory_info().peak_wset)
    (dst/'summary.json').write_text(json.dumps(res,indent=2))
    print(res)
if __name__=='__main__':
    if '--paired' in sys.argv:
        for method,folder in [('closed','tie1'),('static','tie2'),('static','tie3'),('closed','tie4')]:
            run(method,folder)
    else:run()
