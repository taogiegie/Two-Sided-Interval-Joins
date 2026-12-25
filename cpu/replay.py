"""Rebuild archival CPU inputs and rerun external range methods with exact verification."""
import sys,os,hashlib,statistics,struct,argparse,subprocess,time,gc
from pathlib import Path
from fractions import Fraction
from verify import ROOT,read
for k in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS','BLIS_NUM_THREADS']:os.environ[k]='1'
sys.path.insert(0,str(ROOT.parent/'resident'))
import prepare,gpu
import numpy as np
clock=time.perf_counter

def load(task,root):
    a={r['id']:r for r in read('../resident/sources.csv') if r['id'].startswith('A_')}
    b={r['id']:r for r in read('../resident/queries.csv') if r['id'].startswith('A_')}
    assert len(a)==len(b)==240
    keys=sorted([s[2:] for s in a],key=lambda s:(s[4:],s[:3]))[:16 if task=='full16' else 240]
    crops={(r['side'],r['key']):r for r in read('crops.csv')}
    prepare.pair.root=root
    x=[];y=[]
    for key in keys:
        for z,target,side in zip(prepare.check_pair(a['A_'+key],b['A_'+key]),[x,y],['sources','queries']):
            if task=='clips240':
                r=crops[side,key];i=int(r['begin']);z=z[:,i:i+3000]
                assert hashlib.sha256(z.tobytes()).hexdigest()==r['crop']
            target.append(z.copy())
    return x,y,keys

def java(x,y,mode):
    ms=ROOT.parent/'transfer/ms9'
    sys.path.insert(0,str(ms))
    from adapter import _classpath
    cp=_classpath()
    # Compile the Section 7.2 entry class separately to preserve its EEG configuration key.
    subprocess.run(['javac','--release','17','-encoding','UTF-8','-cp',cp,'-d','.',str(ms/'RangeBench.java')],check=True)
    with open('input.bin','xb') as f:
        f.write(struct.pack('<4i',len(x),len(y),400,2001))
        for z in x+y:
            f.write(struct.pack('<i',z.shape[1]));z[:2].tofile(f)
    subprocess.run(['java','-XX:ActiveProcessorCount=1','-Djava.util.concurrent.ForkJoinPool.common.parallelism=0',
                    '-Xmx2350m','-cp','.'+os.pathsep+cp,'io.github.algorithms.msindex.RangeBench','input','results','0.95',mode,'0.40','3'],check=True)

def trial(mode,x,y,keys,rep):
    gc.collect();pairs=[[] for _ in y]
    t=clock();sx=[gpu.Exact(z) for z in x];build=clock()-t;lookup=0.
    if mode in ('direct','sweep'):
        stem=Path.cwd()/f'results_r{rep}'
        for z in read(str(stem)+'.csv'):
            pairs[int(z['q'])].append(tuple(int(z[k]) for k in ['f','t','u']))
        build+=sum(float(z['build_s']) for z in read(str(stem)+'_stats.csv'))
        lookup=sum(float(z['seconds']) for z in read(str(stem)+'_times.csv'))
    else:
        import flat
        step=8 if mode=='flat400' else len(x)
        for edge in range(2):
            for i in range(0,len(x),step):
                part=x[i:i+step]
                t=clock();index,off=flat.build(part,edge);build+=clock()-t
                t=clock();seeds,_=flat.search(index,off,part,y,edge)
                for z in seeds:pairs[z['q']].append((z['f']+i,z['t'],z['u']))
                lookup+=clock()-t
                del index,off
    t=clock()
    out=[gpu.solve(sx,gpu.Exact(z),p)[0] for z,p in zip(y,pairs)]
    verify=clock()-t
    results=[]
    for q,hits in enumerate(out):
        for f,d,h,l,u,num,den in hits:
            v=Fraction(int(num),int(den))
            results.append(((keys[q],keys[f],int(d),int(h),int(l),int(u)),v.numerator,v.denominator))
    digest=hashlib.sha256(str(sorted(results)).encode()).hexdigest()
    return dict(rep=rep,build=build,lookup=lookup,verify=verify,total=build+lookup+verify,answers=len(results),digest=digest)

def main():
    if not __debug__:raise RuntimeError('Enable assertions')
    import psutil
    p=argparse.ArgumentParser()
    p.add_argument('task',choices=['full16','clips240','full240'])
    p.add_argument('mode',choices=['direct','sweep','faiss','flat400'])
    p.add_argument('auditory',type=Path);p.add_argument('dest',type=Path)
    p.add_argument('--core',type=int,default=3)
    a=p.parse_args();psutil.Process().cpu_affinity([a.core])
    isjava=a.mode in ['direct','sweep']
    assert isjava==(a.task!='full240')
    x,y,keys=load(a.task,a.auditory)
    a.dest.mkdir(parents=True,exist_ok=False);os.chdir(a.dest)
    gpu.init()
    if isjava:java(x,y,a.mode)
    else:
        import flat
        if a.mode=='flat400':
            flat.D=400;flat.paa=flat.norm
            flat.faiss.cvar.distance_compute_blas_database_bs=16384
            flat.faiss.cvar.distance_compute_blas_query_bs=256
            trial(a.mode,x[:2],y[:2],keys[:2],-1)
    expected=read(a.task+'.csv')[0]
    runs=[]
    for r in range(1 if a.mode=='flat400' else 0,4):
        z=trial(a.mode,x,y,keys,r)
        assert z['answers']==int(expected['answers']) and z['digest']==expected['hits_sha256'],z
        print(z,flush=True);runs.append(z)
    gpu.save('new.csv',runs)
    print('Median seconds',statistics.median(z['total'] for z in runs if z['rep']>0))
if __name__=='__main__':main()
