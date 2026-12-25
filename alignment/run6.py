"""Exact A5 predicate on whole real AHEPA recordings, with independent per-field metadata checks."""
from fetch6 import *
from concurrent.futures import ProcessPoolExecutor
sys.path[:0]=[str(R/'kernel/rigor/new'),str(R/'kernel')]
from merge import Combined,Exact,quick,setup
from workload import contrast,np,sg
from scipy.io import loadmat
IDS=['086','032','056','074','003','030','066','070']
GROUPS=[x.split() for x in ['C3 C4 O1 O2','F3 F4 P3 P4','F7 F8 T3 T4','Fp1 Fp2 T5 T6','C3 C4 P3 P4','Fz Cz Pz O1']]
LEADS=sorted(set(sum(GROUPS,[])))
assert len(LEADS)==19
A=R/'scratch';A.mkdir(exist_ok=True)
def filtered(x,p):
    # Time of resampled index j relative to the unpadded series is 5*j-2*z ms.
    z=(-3*p)%5
    i=(2*z+p)//5
    assert 5*i-2*z==p
    u=sg.resample_poly(np.pad(x,((0,0),(z,0))),2,5,axis=-1)[:,i:]
    u=u[:,:((x.shape[1]*2-p)//5)]
    return sg.sosfiltfilt(sg.butter(3,[3,32],fs=200,btype='bandpass',output='sos'),u)
def prepare(k):
    inputs=[];boundary=[]
    for t in 'rd':
        name=t+k
        f=D/(name+'.set');b=f.read_bytes()
        assert len(b)==int(db[name]['size']) and sha(b)==db[name]['sha256']
        d=loadmat(f,simplify_cells=True,variable_names=['data','srate','pnts','trials','chanlocs','nbchan','event'])
        labels=[r['labels'] for r in d['chanlocs']]
        assert d['srate']==500 and d['trials']==1 and d['nbchan']==len(labels)==19 and sorted(labels)==LEADS
        x=d['data'][[labels.index(c) for c in LEADS]].astype(float)
        n=x.shape[1]
        assert d['pnts']==n and np.isfinite(x).all()
        ev=d['event']
        if isinstance(ev,dict):ev=[ev]
        for e in ev:
            if e['type']=='boundary':
                assert t=='d' and int(e['latency']-.5)==e['latency']-.5
                boundary.append(int(e['latency']-.5))
        inputs.append(dict(name=name,bytes=len(b),sha256=sha(b),pnts=n,fs=500,leads=' '.join(labels),boundaries=len(boundary)))
        for p in range(1 if t=='r' else 5):
            f=A/(name+str(p)+'.npy')
            np.save(f,filtered(x,p))
    (A/(k+'.json')).write_text(json.dumps(dict(inputs=inputs,cuts=boundary)))
    print('prepped',k,len(boundary),flush=True)
def truth(k):
    r=json.loads((A/(k+'.json')).read_text())
    a,b=[e['pnts'] for e in r['inputs']]
    d=loadmat(D/('d'+k+'.set'),simplify_cells=True,variable_names=['etc','event'])
    ev=d['event'];ev=[ev] if isinstance(ev,dict) else ev
    boundaries=[(e['latency']-.5,e['duration']) for e in ev if e['type']=='boundary']
    mask=d['etc'].get('clean_sample_mask')
    status='missing_mask';runs=[];gaps=[]
    if mask is not None:
        assert mask.shape==(a,) and int(mask.sum())==b and np.isin(mask,[0,1]).all()
        p=0
        for j,l in np.flatnonzero(np.diff(np.r_[0,mask,0])).reshape(-1,2).tolist():
            runs.append(dict(query=k,start=p,end=p+l-j,source_start=j,source_end=l))
            p+=l-j
        for j,l in np.flatnonzero(np.diff(np.r_[1,mask,1])).reshape(-1,2).tolist():
            gaps.append((int(mask[:j].sum()),l-j))
        assert p==b
        status='validated' if gaps==boundaries else 'inconsistent'
        if status!='validated':print('WARNING',k,gaps,boundaries)
    checks=dict(query=k,raw=a,processed=b,deleted=a-b,mask_length=len(mask) if mask is not None else 0,kept=int(mask.sum()) if mask is not None else 0,gaps=len(gaps),boundaries=len(boundaries),status=status,mask_sha256=sha(mask.astype('u1').tobytes()) if mask is not None else '')
    return checks,runs,[dict(query=k,cut=int(j),duration=int(l)) for j,l in boundaries]
def intervals(boundary,n,p):
    b=[0]+boundary+[n]
    for lo,hi in zip(b,b[1:]):
        s=max(0,(2*lo-p+4)//5);e=(2*hi-p)//5
        if e-s>=2400:yield s,e
def run_task(task):
    g,ids,out,*subset=task
    idx=[LEADS.index(c) for c in GROUPS[g]]
    def sel(n):
        return contrast(np.load(A/(n+'.npy'),mmap_mode='r')[idx])
    start=time.perf_counter()
    x=[sel('r'+k+'0') for k in ids]
    xx=[Exact(u) for u in x];dbase=Combined(x)
    rows=[];stats=[]
    for k in (subset[0] if subset else ids):
        m=json.loads((A/(k+'.json')).read_text())
        n=m['inputs'][1]['pnts']
        for p in range(5):
            val=sel('d'+k+str(p))
            assert val.shape==(6,(2*n-p)//5)
            for mode in ['direct','split']:
                ranges=[(0,val.shape[1])] if mode=='direct' else list(intervals(m['cuts'],n,p))
                count=probes=lags=0
                for lo,hi in ranges:
                    y=np.ascontiguousarray(val[:,lo:hi])
                    pairs,meta=dbase.get(y)
                    z,nvalid,info=quick(xx,Exact(y),pairs)
                    probes+=len(pairs);lags+=nvalid
                    count+=len(z)
                    for f,d,h,a,b,num,den in z:
                        rows.append(dict(mode=mode,group=g,query=k,phase=p,source=ids[f],lag=d-lo,triangle=h,start=a+lo,end=b+lo,num=num,den=den))
                stats.append(dict(mode=mode,group=g,query=k,phase=p,pieces=len(ranges),probes=probes,lags=lags,answers=count))
        print(out,g,k,len(rows),round(time.perf_counter()-start,2),flush=True)
    return rows,stats
