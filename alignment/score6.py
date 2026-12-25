"""Standard-library replay of per-native-sample scoring with a sweep over interval endpoints."""
from fetch6 import *
from collections import Counter,defaultdict
import itertools
def ints(path):
    return [{k:(v if k in ('query','source','mode','name','status','mask_sha256','leads','sha256') else int(v)) for k,v in r.items()} for r in read(path)]
def equalrows(f,rows,check):
    rows=list(rows)
    if check:assert read(f)==[{k:str(v) for k,v in r.items()} for r in rows],str(f)
    else:write(f,rows)
def validate(folder):
    records=ints(folder/'inputs.csv');targets=ints(folder/'truth_checks.csv')
    subs=[v['query'] for v in targets]
    lengths={v['name']:v['pnts'] for v in records}
    sources={k[1:] for k in lengths if k.startswith('r')}
    assert len(lengths)==len(records)==2*len(sources) and set(subs)<=sources
    for r in records:
        assert r['bytes']==int(db[r['name']]['size']) and r['fs']==500 and r['sha256']==db[r['name']]['sha256']
    runs=ints(folder/'truth_runs.csv');events=ints(folder/'boundaries.csv')
    for v in targets:
        k=v['query']
        assert lengths['d'+k]==v['processed'] and lengths['r'+k]==v['raw']
        if v['status']!='validated':continue
        m=bytearray(v['raw']);pos=prior=0;gaps=[]
        for r in runs:
            if r['query']!=k:continue
            a,b=r['start'],r['end'];s,t=r['source_start'],r['source_end']
            assert a==pos and s>=prior and b-a==t-s>0 and t<=len(m)
            if s>prior:gaps.append((a,s-prior))
            m[s:t]=bytes([1])*(t-s)
            pos=b;prior=t
        if prior<len(m):gaps.append((pos,len(m)-prior))
        assert v['gaps']==len(gaps)==v['boundaries'] and gaps==[(e['cut'],e['duration']) for e in events if e['query']==k]
        assert pos==v['processed']==v['kept']==sum(m) and len(m)==v['mask_length']
        assert sha(m)==v['mask_sha256'] and sum(b for a,b in gaps)==v['deleted']
    ans=ints(folder/'answers.csv')
    count=Counter()
    allkeys=set();expanded=set();split=set()
    for r in ans:
        g,k,p,f,d,h,a,b,u,v=(r[t] for t in 'group query phase source lag triangle start end num den'.split())
        assert 0<=g<6 and k in subs and f in sources and 0<=p<5 and 0<=h<4 and 0<361*v<=400*u<=400*v
        assert b-a>=2400 and 0<=a and b*5+p<=2*lengths['d'+k]
        assert a+d>=0 and (b+d)*5<=lengths['r'+f]*2
        key=g,k,p,f,d,h
        tag=(r['mode'],)+key+(a,b)
        assert tag not in allkeys;allkeys.add(tag)
        count[r['mode'],g,k,p]+=1
        if r['mode']=='split':
            split.add(key+(a,b))
        else:
            assert r['mode']=='direct'
            bounds=[0]+[e['cut'] for e in events if e['query']==k]+[lengths['d'+k]]
            for lo,hi in zip(bounds,bounds[1:]):
                s=max(a,(2*lo-p+4)//5);t=min(b,(2*hi-p)//5)
                if t-s>=2400:expanded.add(key+(s,t))
    assert expanded==split
    stats=ints(folder/'stats.csv')
    assert len(stats)==60*len(subs)
    assert {tuple(r[x] for x in ('mode','group','query','phase')) for r in stats}==set(itertools.product(('direct','split'),range(6),subs,range(5)))
    for r in stats:
        assert count[r['mode'],r['group'],r['query'],r['phase']]==r['answers']
    return targets,ans,runs
def evaluate(target,answers,runs,mode,groups,phases):
    k=target['query'];n=target['processed']
    rows=[r for r in answers if r['mode']==mode and r['group']<groups and r['phase']<phases and r['query']==k]
    events=defaultdict(Counter);truth={}
    for r in runs:
        if r['query']!=k:continue
        a,b=r['start'],r['end']
        truth[a]=(2*(r['source_start']-a), b-a<6000)
        events[a];events[b]
    if mode=='zero':
        events[0][(k,0)]+=1;events[n][(k,0)]-=1
    for r in rows:
        p=r['phase'];key=(r['source'],5*r['lag']-p)
        events[(5*r['start']+p+1)//2][key]+=1
        events[(5*r['end']+p+1)//2][key]-=1
    cnt=Counter();active=Counter();worst=0
    cuts=sorted(events)
    assert cuts[0]==0 and cuts[-1]==n
    for a,b in zip(cuts,cuts[1:]):
        if a in truth:delta,short=truth[a]
        active.update(events[a]);assert all(y>=0 for y in active.values())
        active=+active
        errors=[abs(l-delta) for (f,l) in active if f==k]
        worst=max(worst,max(errors,default=0))
        bad=bool(len(errors)<len(active) or max(errors,default=0)>5)
        good=bool(min(errors,default=6)<=5)
        state='wrong' if bad else 'correct' if good else 'missing'
        cnt[state]+=b-a
        if bad and good:cnt['conflict']+=b-a
        if len(errors)<len(active):cnt['foreign']+=b-a
        if short:
            cnt['short']+=b-a
            if not active:cnt['short_unanswered']+=b-a
    assert cnt['correct']+cnt['wrong']+cnt['missing']==n
    if mode=='split':assert cnt['short']==cnt['short_unanswered']
    return dict(query=k,mode=mode,groups=groups,phases=phases,points=n,correct=cnt['correct'],wrong=cnt['wrong'],missing=cnt['missing'],mixed=cnt['conflict'],short=cnt['short'],short_unanswered=cnt['short_unanswered'],worst_ms=worst,queries_hit=int(any(r['source']==k for r in rows)),foreign_pairs=len(set(r['source'] for r in rows if r['source']!=k)),foreign_points=cnt['foreign'],intervals=len(rows))
def score(folder,check=False):
    targets,ans,runs=validate(folder)
    tables=[];details=[]
    for g,p,m in [(0,0,'zero')]+list(itertools.product([1,6],[1,5],['direct','split'])):
        rr=[evaluate(t,ans,runs,m,g,p) for t in targets if t['status']=='validated']
        details.extend(rr)
        agg={k:sum(r[k] for r in rr) for k in list(rr[0])[4:]}
        agg['worst_ms']=max(r['worst_ms'] for r in rr)
        tables.append(dict(mode=m,groups=g,phases=p,queries=len(rr),other_pairs=(len(read(folder/'inputs.csv'))//2-1)*len(rr),**agg))
    equalrows(folder/'participants.csv',details,check)
    equalrows(folder/'summary.csv',tables,check)
    for row in tables:
        print(row['mode'],row['groups'],row['phases'],row['correct'],row['wrong'],row['missing'],row['worst_ms'],row['foreign_pairs'])
if __name__=='__main__':score(Path(sys.argv[1]),'--check' in sys.argv)
