"""Offline standard-library validation of held-out AHEPA intervals, labels and paired statistics."""
from cohort import *
from vote import replay,score,ints,equalrows
from random import Random
import exact7
from contextlib import redirect_stdout
import io
if not __debug__:raise RuntimeError('Enable assertions')
def validate(nd,check):
    names=[];tab={};truth={};num=0
    modes=['direct','split','single','supported','extended']
    for i in range(1,nd+1):
        z=Path(f'wave{i}');keys=group(i);names+=keys
        assert len(keys)==8 and [v['name'] for v in read(z/'inputs.csv')]==[t+k for k in old+keys for t in 'rd']
        t=ints(z/'truth_checks.csv')
        assert [v['query'] for v in t]==keys and all(v['status']=='validated' for v in t)
        truth.update({v['query']:v for v in t})
        with redirect_stdout(io.StringIO()):score(z,True);replay(z,True)
        exact7.run(z,True)
        raw=read(z/'native.csv')
        for v in read(z/'participants.csv'):
            if v['groups']=='6' and (v['phases']=='5' or v['mode']=='split'):
                m=v['mode'] if v['phases']=='5' else 'single'
                tab[m,v['query']]=v
        for v in read(z/'by_query.csv'):
            if v['mode'] in ('supported','extended'):tab[v['mode'],v['query']]=v
        assert len(raw)==len(modes)*len(keys) and len(set((r['query'],r['mode']) for r in raw))==len(raw)
        for r in raw:
            v=tab[r['mode'],r['query']]
            for f in ('correct','missing','wrong','worst_ms'):assert float(r[f])==float(v[f])
            assert r['mixed']==v.get('mixed','0') and len(r['labels'])==64
            assert int(v['wrong'])==int(r['mixed'])+int(r['only_wrong'])
            assert int(v['points'])==sum(int(v[h]) for h in ('correct','wrong','missing'))
        num+=len(read(z/'answers.csv'))
    assert len(set(names))==len(names)
    main=[];details=[];pairs=[]
    for k in names:
        for m in modes:
            r=tab[m,k]
            details.append(dict(query=k,mode=m,gaps=truth[k]['gaps'],deleted=truth[k]['deleted'],**{x:int(r.get(x,'0')) for x in ['points','correct','wrong','missing','mixed','foreign_pairs']},worst_ms=float(r['worst_ms'])))
    for m in modes:
        rr=[v for v in details if v['mode']==m]
        sums={x:sum(v[x] for v in rr) for x in ('points','correct','wrong','missing','mixed','foreign_pairs')}
        main.append(dict(mode=m,people=len(names),with_gaps=sum(v['gaps']>0 for v in rr),gaps=sum(v['gaps'] for v in rr),deleted=sum(v['deleted'] for v in rr),other_pairs=len(names)*17,**sums,all_correct_pct=round(100*sums['correct']/sums['points'],6),any_wrong=sum(v['wrong']>0 for v in rr),any_mixed=sum(v['mixed']>0 for v in rr),worst_ms=max(v['worst_ms'] for v in rr)))
    random=Random(7117)
    draws=[[random.randrange(len(names)) for _ in names] for j in range(5000)]
    for a,b in [('direct','split'),('split','single'),('split','supported'),('single','supported'),('supported','extended')]:
        for x in ['correct','wrong','missing']:
            delta=[int(tab[b,k][x])-int(tab[a,k][x]) for k in names]
            n=[truth[k]['processed'] for k in names]
            boot=sorted(100*sum(delta[j] for j in q)/sum(n[j] for j in q) for q in draws)
            pairs.append(dict(before=a,after=b,measure=x,point_change=sum(delta),increase=sum(d>0 for d in delta),tie=delta.count(0),decrease=sum(d<0 for d in delta),pp=round(100*sum(delta)/sum(n),7),pp025=round(boot[124],7),pp975=round(boot[4874],7)))
    equalrows('summary.csv',main,check);equalrows('paired.csv',pairs,check);equalrows('people.csv',details,check)
    print('PASS',nd,'batches',len(names),'held-out people',num,'reported intervals',main[0]['points'],'native points')
    print(*main,sep='\n')
if __name__=='__main__':
    validate(3,False)
    assert read('summary.csv')==read('../tables/clock.csv')
    print('Verified summary against tables/clock.csv')
