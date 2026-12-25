"""Benchmark exact all-edge and completed seed-edge checkpoint filters."""
import os
for env in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[env]='1'
from pathlib import Path
from time import perf_counter_ns as tick
from statistics import geometric_mean,median
import argparse,csv,hashlib,json,math,platform,sys
import numpy as np
import numba,llvmlite
from gpu import Cupy,Filter
from exact import verify,canonical,validate,reference_mask,checkpoints,layout
from inputs import cases,SIZES,N,K,W,PAD

HERE=Path(__file__).resolve().parent
METHODS=('allclose','close')
def sha(buf):return hashlib.sha256(buf).hexdigest()
def writejson(path,rows):path.write_text(json.dumps(rows,indent=2,sort_keys=True),encoding='utf8')
def writecsv(path,rows):
    with path.open('w',encoding='utf8',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

def gpu_controls(g):
    # W=400. Exactly 10 balanced sign flips yield correlation 19/20.
    count=boundary=0
    for C in SIZES:
        for flips in (0,8,10,12,400):
            x=np.tile(np.array([-1,1],dtype=np.int64),200)
            y=x.copy();y[:flips]*=-1
            X=np.zeros((C,W),np.int64);Q=np.zeros_like(X)
            for i,a in zip(range(C-3,C),[-32767,1,32767]):
                X[i]=x*a;Q[i]=y*a
            if flips==0:
                # No triangle among the designated channels if one edge is constant.
                X[-1]=X[-2];Q[-1]=Q[-2]
            ids,edge_hits,tris=reference_mask(X,Q,W,1)
            if flips==10:
                assert tris==1;boundary+=1
            if flips>10:assert not tris
            job=Filter(g,X,Q,1)
            for mode in (0,1):
                out=job.run(mode)
                assert np.array_equal(job.decode(out),ids) and int(out[2])==tris
                if not mode:assert int(out[0])==edge_hits
            g.free()
            count+=1
    return dict(boundary_cells=boundary,gpu_controls=count)

def summarize(rows):
    groups=[]
    for C in SIZES:
        for condition in ('all',*dict.fromkeys(r['case'] for r in rows)):
            cells=[r for r in rows if r['C']==C and (condition=='all' or r['case']==condition)]
            if not cells:continue
            a=sum(r['checks_all'] for r in cells)
            b=sum(r['checks_seed'] for r in cells)
            extra=sum(r['extra'] for r in cells)
            groups.append(dict(C=C,case=condition,cells=len(cells),checks_all=a,checks_seed=b,
                extra=extra,saved_fraction=1-(b+extra)/a,candidates=sum(r['candidates'] for r in cells),
                answers=sum(r['answers'] for r in cells),aligned_cells=sum(r['aligned']>0 for r in cells),
                filter_speedup=geometric_mean(r['filter_speedup'] for r in cells),
                total_speedup=geometric_mean(r['total_speedup'] for r in cells),
                all_filter_ms=median(r['allclose_filter_ns']/1e6 for r in cells),
                seed_filter_ms=median(r['close_filter_ns']/1e6 for r in cells)))
    return groups

def benchmark(g,X,Q,tag,subj,delta,reps):
    C=len(X)
    job=Filter(g,X,Q,K)
    sizes=[a[1] for a in job.edges]
    assert sizes[1]==math.comb(C,2)-C*C//4
    warm=[job.run(i) for i in (0,1)]
    assert np.array_equal(warm[0][2:],warm[1][2:]),(C,subj,tag,'GPU lag mismatch')
    lags=job.decode(warm[0])
    if C==4:
        ids,hits,tris=reference_mask(X,Q,W,K)
        assert np.array_equal(lags,ids) and int(warm[0][0])==hits and int(warm[0][2])==tris
    trials=[];ref=None
    for rep in range(reps):
        for place in (0,1):
            mode=(subj+rep+place)%2
            g.sync()
            t0=tick()
            raw=job.run(mode)
            ids=job.decode(raw)
            t1=tick()
            ans,scored=verify(X,Q,ids,W,K)
            t2=tick()
            assert np.array_equal(raw,warm[mode])
            checked=list(canonical(ans))
            if ref is None:ref=checked
            assert ref==checked,(C,subj,tag,'verified answer mismatch')
            key=sha(repr(checked).encode())
            trials.append(dict(subject=subj+1,case=tag,C=C,method=METHODS[mode],rep=rep+1,place=place+1,
                               filter_ns=t1-t0,verify_ns=t2-t1,total_ns=t2-t0,answers=len(ans),answer_sha=key))
            del ans,checked
    g.free()
    aligned=sum(r[:4]==(delta,0,1,2) for r in ref)
    found={r[0] for r in ref}
    assert found<=set(lags.tolist())
    if tag=='all_channels':assert aligned>=1
    row=dict(subject=subj+1,case=tag,C=C,N=N,W=W,K=K,tau='19/20',injected=delta,aligned=aligned,
             valid_lags=2*job.ext+1,checkpoint_slots=job.slots,edges_all=sizes[0],edges_seed=sizes[1],
             checks_all=job.slots*sizes[0],checks_seed=job.slots*sizes[1],extra=int(warm[1][1]),
             hits_all=int(warm[0][0]),hits_seed=int(warm[1][0]),triangle_slots=int(warm[0][2]),
             candidates=len(lags),lags=json.dumps(lags.tolist()),answer_lags=len(found),answers=len(ref),
             verify_windows=sum((N-W+1-abs(d))*sizes[0] for d in lags.tolist()),score_windows=scored,
             lag_sha=sha(lags.astype('<i8').tobytes()),answer_sha=key,x_sha=sha(X.tobytes()),q_sha=sha(Q.tobytes()))
    for name in METHODS:
        for label in ('filter_ns','verify_ns','total_ns'):
            row[f'{name}_{label}']=median(r[label] for r in trials if r['method']==name)
    for phase in ('filter','total'):
        row[phase+'_speedup']=row['allclose_'+phase+'_ns']/row['close_'+phase+'_ns']
    return row,trials

def main():
    if not __debug__:raise RuntimeError('Assertions are mandatory. Disable -O.')
    p=argparse.ArgumentParser()
    p.add_argument('archive',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--reps',type=int,default=4)
    p.add_argument('--backend',choices=('cupy','windows'),default='cupy')
    args=p.parse_args()
    if args.reps<2 or args.reps%2:p.error('Use a positive even number of trials.')
    dest=args.out
    dest.mkdir(parents=True,exist_ok=True)
    if any(dest.iterdir()):raise ValueError('Use an empty output folder.')
    start=tick()
    with np.load(args.archive,allow_pickle=False) as z:
        data=z['data'];sources=json.loads(str(z['records']))
    assert data.shape==(2,data.shape[1],64,N+2*PAD) and data.dtype==np.int16
    assert 4<=data.shape[1]<=8 and len(sources)==2*data.shape[1]
    writejson(dest/'sources.json',sources)
    control=validate()
    if args.backend=='windows':
        from windriver import Windows
        g=Windows()
    else:g=Cupy()
    control.update(gpu_controls(g))
    n=N-W+1
    report=dict(N=N,n=n,W=W,K=K,tau='19/20',subjects=data.shape[1],channels=SIZES,reps=args.reps,
                checkpoints=checkpoints(n,K),controls=control,platform=platform.platform(),
                python=sys.version.split()[0],numpy=np.__version__,numba=numba.__version__,
                llvmlite=llvmlite.__version__,gpu=g.info,archive_sha=sha(args.archive.read_bytes()),
                raw_sha=sha(data.tobytes()),source_sha={p.name:sha(p.read_bytes()) for p in HERE.iterdir()
                                                    if p.suffix in ('.py','.cu')})
    print(g.info,control,flush=True)
    rows=[];trials=[]
    for tag,a,d,X,Q in cases(data):
        for C in SIZES:
            row,tm=benchmark(g,X[:C],Q[:C],tag,a,d,args.reps)
            rows.append(row);trials.extend(tm)
        writecsv(dest/'cells.csv',rows);writecsv(dest/'timings.csv',trials)
        print(a+1,tag,len(rows),'cells',round((tick()-start)/1e9,2),'s',flush=True)
    groups=summarize(rows)
    writecsv(dest/'aggregate.csv',groups)
    report.update(cells=len(rows),paired_trials=len(trials)//2,
        checkpoint_candidates=sum(r['candidates'] for r in rows),
        retained_by_seed=sum(r['candidates'] for r in rows),mismatches=0,
        checkpoint_recall=1.0 if any(r['candidates'] for r in rows) else None,
        answers=sum(r['answers'] for r in rows),
        aligned_three=sum(r['aligned']>0 for r in rows if r['case']=='three_channels'),
        triple_cells=sum(r['case']=='three_channels' for r in rows),
        cpu_checkpoint_cells=sum(r['C']==4 for r in rows),
        full_run_seconds=(tick()-start)/1e9)
    writejson(dest/'summary.json',report)
    print('Verified:',len(rows),'cells,',report['answers'],'answers.',flush=True)
    for row in groups:
        if row['case']=='all':print(row,flush=True)

if __name__=='__main__':main()
