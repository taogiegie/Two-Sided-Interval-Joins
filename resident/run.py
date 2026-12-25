"""Resident measurement with archived 20-run schedule."""
import gpu, ctypes as ct, functools, json, os, statistics, csv
from gpu import now,split,sync,mp,save,rows
from pathlib import Path
from collections import defaultdict
import coalesce as co
from coalesce import layout,populate
from planner import policy,branch,np
def main():
    if not __debug__: raise RuntimeError('Enable assertions')
    assert Path('output/ready').read_text()=='verified'
    Path('results').mkdir(exist_ok=False)
    name,so,which='main7','./branch.so,./team16.so','all'
    modes='branch branch:1 prob_512_500:1 few:1 branch branch:1 few:1 prob_512_500:1 branch:1 prob_512_500:1 branch few:1 prob_512_500:1 few:1 branch:1 branch few:1 branch prob_512_500:1 branch:1'.split()
    policy(np.array([[0,80]],dtype='i4'),np.array([[0,0,2001]],dtype='i4'),np.ones(1))
    branch(np.array([[0,65616]],dtype='i4'),np.array([[0,0,2001]],dtype='i4'),np.ones(1))
    X,Q=split('wide');Q.extend(rows('output/ultra.csv'))
    ranges=[(0,1766)]+[(i,i+1526) for i in range(1766,len(Q),1526)]
    assert len(X)==24656 and len(Q)==24656
    selected={q['id'] for q in Q}
    assert len(selected)==len(Q)
    gpu.records=[X,Q]
    gpu.exact=functools.lru_cache(maxsize=96)(gpu.exact.__wrapped__)
    gpu.init()
    import resident5
    resident5.prepare(X,'results/'+name)
    pool=mp.get_context('fork').Pool(21)
    try:
        t=now();co.groups=[];co.tasks=[]
        for k,r in enumerate([X]+[Q[l:h] for l,h in ranges]):
            co.groups.append(layout(r,k>0))
            co.tasks.extend((int(k>0),k,j,row) for j,row in enumerate(r))
        with mp.get_context('fork').Pool(24) as readers:
            total=sum(readers.imap_unordered(populate,range(len(co.tasks)),chunksize=32))
        u=now();gpu.boot();v=sync()
        libs={p:ct.CDLL(p) for p in so.split(',')}
        devices=[gpu.transfer(z) for z in co.groups];ready=sync()
        out='results/'+name
        setup=dict(load=u-t,boot=v-u,transfer=ready-v,device=gpu.torch.cuda.memory_allocated(),to_ready=ready-t)
        Path(out+'_setup.json').write_text(json.dumps(setup))
        print(setup,flush=True)
        src=co.groups[0];x=devices[0]
        for trial,mode in enumerate(modes,1):
            method,idx=mode.split(':') if ':' in mode else (mode,0)
            sofile=list(libs)[int(idx)];lib=libs[sofile]
            gpu.torch.cuda.reset_peak_memory_stats()
            t=sync();logs=[];jobs=[];answers=[]
            for k,(lo,hi) in enumerate(ranges,1):
                z=sync();grouped=defaultdict(list);info=[]
                a,b=co.groups[k],devices[k]
                for e in '01':
                    start=sync();sel=gpu.plan(src,a,e,method,x,b)
                    dt=sync()-start
                    pairs,stat=gpu.gpu(x,b,e,sel,'bit',lib);stat.update(plan=dt)
                    for j,f,u0,v0 in pairs.tolist():grouped[j+lo].append((f,u0,v0))
                    info.append(stat)
                ready=sync()
                jobs0=sorted(((j,grouped[j]) for j in range(lo,hi)),key=lambda v:-len(v[1]))
                jobs.append(pool.map_async(gpu.verify,jobs0,chunksize=2))
                logs.append(dict(start=lo,end=hi,produce=ready-z,**{n:sum(r[n] for r in info) for n in info[0]}))
            for fut in jobs:
                for j,hit,_,dt in fut.get():
                    for f,d,h,l,b,num,den in hit:answers.append((Q[j]['id'],X[f]['id'],d,h,l,b,num,den))
            elapsed=sync()-t
            answers.sort()
            prefix=out+'_%02d'%trial
            save(prefix+'.csv',logs)
            import hashlib
            h=hashlib.sha256()
            for row in answers:h.update(repr(row).encode()+b'\n')
            summary=dict(trial=trial,method=method,lib=sofile,scope=which,nq=len(selected),hits=len(answers),seconds=elapsed,peak=gpu.torch.cuda.max_memory_allocated(),digest=h.hexdigest(),**{key:sum(v[key] for v in logs) for key in list(logs[0])[2:]})
            assert len(answers)==24383 and h.hexdigest()=='57415a999bb9f7e4eaaeef1d8c9ba064c8e7d276bfecb43e0339fae45966e809', 'Output mismatch. Check preprocessing and machine versions'
            print(name,trial,mode,round(elapsed,4),round(summary['scan'],3),summary['packets'],summary['pre'],summary['probes'],len(answers),flush=True)
            Path(prefix+'.json').write_text(json.dumps(summary,indent=2))
    finally:pool.close();pool.join()

    by=defaultdict(list)
    for trial in range(5,21):
        d=json.loads(Path(f'results/main7_{trial:02}.json').read_text())
        by[(d['lib'],d['method'])].append(d)
    assert len(by)==4 and all(len(x)==4 for x in by.values())
    save('results/summary.csv',[dict(kernel=Path(lib).stem,method=method,**{
        key:statistics.median(d[key] for d in group) for key in ('seconds','scan','plan','packets','cells','pre','post','probes','hits')
    }) for (lib,method),group in sorted(by.items())])
if __name__=='__main__':main()
