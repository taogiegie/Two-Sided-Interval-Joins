"""Additional disjoint groups. One time raw realization. Verified 30 s simulated queries."""
from extend import *
from time import perf_counter as now

from pathlib import Path
def one(key):
    folder=Path('data/ultra');path=folder/(key+'.json')
    if path.exists():return json.loads(path.read_text())
    names,fs,z=load_edf(key)
    entries=[]
    for g in range(1,16):
        name='M_'+key+'g%02d'%g
        x=filt(z[4*g:4*g+4],fs)
        rng=np.random.default_rng(8392+int(key[1:4])*10000+int(key[5:7])*100+g)
        t=int(rng.integers(0,x.shape[1]-6000+1))
        v=x[:,t:t+6000].copy();v-=v.mean(0)
        bad=int(rng.integers(4))
        noise=sg.sosfiltfilt(sg.butter(3,[3,32],fs=200,output='sos',btype='bandpass'),rng.normal(size=(4,6000)))
        noise*=np.median(v.std(1))/noise.std(1)[:,None]
        for e in range(4):v[e]+=noise[e]*(1. if e==bad else .05)
        b=np.ascontiguousarray(contrast(v),'<f8')
        dst=folder/(name+'.bin')
        b.tofile(dst)
        r=dict(id=name,pos=0,length=6000,bytes=b.nbytes,input_sha256=hashes[key],blob_sha256=hashlib.sha256(b).hexdigest(),side=1,path=str(dst),idx=str(dst.with_suffix('.npz')))
        r['packets']=process(r)
        entries.append((r,dict(query=name,start=t,bad=bad)))
    path.write_text(json.dumps(entries))
    return entries
def build():
    Path('data/ultra').mkdir(exist_ok=False)
    assert len(hashes)==1526
    warm()
    start=now()
    with mp.get_context('fork').Pool(20) as p:
        data=list(p.imap(one,sorted(hashes),chunksize=4))
    save('output/ultra.csv',[v[0] for f in data for v in f])
    save('output/ultra_truth.csv',[v[1] for f in data for v in f])
    Path('output/ultra_prep.json').write_text(json.dumps(dict(seconds=now()-start,files=len(data)*15)))
    print('ready',now()-start,flush=True)
