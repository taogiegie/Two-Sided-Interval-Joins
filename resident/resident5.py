"""Shared CPU-side waveform cache. Fill in recording order before fork. No query answers used."""
import numpy as np, hashlib
import gpu,coalesce,extend
from collections import defaultdict
from time import perf_counter as clock
from pathlib import Path
import json
original=gpu.raw
def get(s):
    o,n=spans[s]
    return vec[o:o+6*n].reshape(6,n)
def wave(r):
    return get(r['id']) if int(r['side'])==0 else original(r)
def fill(entries):
    data=None
    for r in entries:
        if r['path'].startswith('virtual:'):
            _,key,g=r['path'].split(':');g=int(g)
            if data is None:_,fs,data=extend.load_edf(key)
            a=extend.contrast(extend.filt(data[4*g:4*g+4],fs))
        else:a=original(r)
        v=get(r['id']);v[:]=a
        assert hashlib.sha256(v).hexdigest()==r['blob_sha256']
    return len(entries)
def prepare(X,out):
    global spans,vec
    t=clock();spans={};group=defaultdict(list);size=0
    for r in X:
        n=int(r['length'])
        spans[r['id']]=size,n;size+=n*6
        group[r['path'].split(':')[1] if r['path'].startswith('virtual:') else r['id']].append(r)
    assert len(spans)==len(X)
    vec=coalesce.shared((size,),'f8')
    with gpu.mp.get_context('fork').Pool(24) as p:
        count=sum(p.imap_unordered(fill,group.values(),chunksize=4))
    assert count==len(X)
    gpu.raw=wave
    m=dict(count=count,nbytes=vec.nbytes,prepare=clock()-t)
    Path(out+'_cache.json').write_text(json.dumps(m));print(m,flush=True)
