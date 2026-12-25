"""Offline Section 7.2 table audit. Python standard library only."""
from pathlib import Path
import statistics,csv,math
ROOT=Path(__file__).resolve().parent
def read(path):
    with (ROOT/path).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def main():
    if not __debug__:raise RuntimeError('Enable assertions')
    archive={'full16':(66,[53.765,3.572,.259,.271]),'clips240':(920,[76.332,4.330,.569,.497]),'full240':(986,[477.351,81.649,6.631,6.090])}
    for task,(n,target) in archive.items():
        source=read(task+'.csv')
        assert len({a['hits_sha256'] for a in source})==1
        methods=['direct','sweep','cut1','cut16']
        if task=='full240':methods[:2]=['flat400','faiss']
        for method,expected in zip(methods,target):
            rows=read('../tables/cpu-full.csv') if method=='flat400' else [a for a in source if a['method']==method]
            assert sorted(int(a.get('run',a.get('rep'))) for a in rows)==[1,2,3]
            values=[]
            for a in rows:
                assert int(a['answers'])==n and int(a['core'])==3
                seconds=lambda k:float(a[k] if k in a else a[k+'_s'])
                assert math.isclose(seconds('total'),sum(map(seconds,['build','lookup','verify'])),abs_tol=1e-7)
                values.append(seconds('total'))
            med=statistics.median(values)
            assert round(med,3)==expected
            print(task,method,f'{med:.3f}',n)
if __name__=='__main__':main()
