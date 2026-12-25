"""Whole-record AHEPA held-out evaluation. Only the cohort schedule differs from A6."""
from cohort import *
from run6 import *
from datetime import datetime
def ready(k):return all((D/(t+k+'.set')).exists() for t in 'rd')
def one(g,ids,out,qs,j):
    rows,stats=run_task((g,ids,out,qs))
    path=out/f'{j:02}.partial'
    path.write_text(json.dumps(dict(g=g,ids=ids,qs=qs,rows=rows,stats=stats)))
    path.replace(out/f'{j:02}.checkpoint')
    return j
def batch(m,pool):
    new=group(m);ids=old+new
    out=Path(f'wave{m}');out.mkdir(exist_ok=True)
    prepared={}
    for k in new: prepared[k]=pool.submit(prepare,k)
    for f in prepared.values():f.result()
    write(out/'inputs.csv',[v for k in ids for v in json.loads((A/(k+'.json')).read_text())['inputs']])
    print('run',m,datetime.now(),flush=True)
    tasks=[(g,ids,out,new[i:i+4]) for g in range(len(GROUPS)) for i in range(0,len(new),4)]
    jobs=[pool.submit(one,*t,j) for j,t in enumerate(tasks) if not (out/f'{j:02}.checkpoint').exists()]
    for f in jobs:print('done',f.result(),flush=True)
    rr=[]
    for j,(g,src,path,qs) in enumerate(tasks):
        d=json.loads((out/f'{j:02}.checkpoint').read_text())
        assert d['g']==g and d['ids']==src and d['qs']==qs
        rr.append(d)
    write(out/'answers.csv',(r for z in rr for r in z['rows']))
    write(out/'stats.csv',(r for z in rr for r in z['stats']))
    audit=[truth(k) for k in new]
    write(out/'truth_checks.csv',(z[0] for z in audit))
    write(out/'truth_runs.csv',(r for z in audit for r in z[1]))
    write(out/'boundaries.csv',(r for z in audit for r in z[2]))
    print('finished',m,datetime.now(),flush=True)
if __name__=='__main__':
    assert list(map(int,sys.argv[1:]))==[1,2,3]
    if not all(ready(k) for k in old+order[:24]):
        raise FileNotFoundError('Run python fetch6.py first')
    if any(Path('wave'+str(i)).exists() for i in (1,2,3)):
        raise FileExistsError('Start a fresh replay in a clean copy')
    assert IDS+['025','035']==old
    setup()
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(prepare,old))
        for m in (1,2,3): batch(m,pool)
