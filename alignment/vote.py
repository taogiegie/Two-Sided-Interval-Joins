"""Frozen secondary output. Build the consensus in the absence of truth annotations, then score it."""
from score6 import *
from statistics import median
import math
def merge(rr):
    out=[]
    for a,b in sorted(rr):
        if a>=b:continue
        if out and a<=out[-1][1]:out[-1][1]=max(out[-1][1],b)
        else:out.append([a,b])
    return out
def choose(k,n,lengths,cuts,rows):
    names=[r['leads'].split() for r in read('groups.csv')]
    triples=((0,1,2),(0,1,3),(0,2,3),(1,2,3))
    bounds=[0]+cuts+[n]
    for lo,hi in zip(bounds,bounds[1:]):
        if lo>=hi:continue
        buckets=defaultdict(set);orig=[]
        for r in rows:
            s=5*r['start']+r['phase'];t=5*r['end']+r['phase']
            if not (2*lo<=s and t<=2*hi):continue
            tri=tuple(sorted(names[r['group']][i] for i in triples[r['triangle']]))
            lag=5*r['lag']-r['phase'];f=r['source']
            buckets[tri].add((f,lag))
            orig.append((f,lag,(s+1)//2,(t+1)//2))
        votes=defaultdict(list)
        for z in buckets.values():
            src={f for f,d in z}
            if len(src)==1:votes[next(iter(src))].append(median(d for f,d in z))
        total=sum(map(len,votes.values()))
        winner=next((f for f,ds in votes.items() if 2*len(ds)>total),None)
        delta='';agree=0;accept=False;local=[];whole=[]
        if winner:
            delta=median(votes[winner]);agree=sum(abs(u-delta)<=5 for u in votes[winner])
            accept=agree>=2 and 2*agree>total
            if accept:
                a=max(lo,math.ceil(-delta/2));b=min(hi,math.ceil(lengths[winner]-delta/2))
                local=merge((max(a,l),min(b,u)) for f,d,l,u in orig if winner==f and abs(d-delta)<=5)
                whole=merge([(a,b)])
        yield dict(query=k,start=lo,end=hi,triangles=len(buckets),votes=total,agree=agree,accepted=int(accept),winner=winner or '',lag_ms=delta,supported=json.dumps(local),extended=json.dumps(whole))
def replay(folder,check=False):
    inp=ints(folder/'inputs.csv');rows=ints(folder/'answers.csv');ev=ints(folder/'boundaries.csv')
    lengths={r['name'][1:]:r['pnts'] for r in inp if r['name'][0]=='r'}
    names=sorted(set(r['query'] for r in ints(folder/'stats.csv')))
    assert len(names)==len(set(names))
    seg=[]
    for k in names:
        n=next(r['pnts'] for r in inp if r['name']=='d'+k)
        seg+=list(choose(k,n,lengths,[e['cut'] for e in ev if e['query']==k],[a for a in rows if a['query']==k and a['mode']=='split']))
    equalrows(folder/'votes.csv',seg,check)
    meta=ints(folder/'truth_checks.csv');truth=ints(folder/'truth_runs.csv')
    out=[]
    for k in names:
        z=next(v for v in meta if v['query']==k)
        assert z['status']=='validated'
        rr=[r for r in truth if r['query']==k];part=[s for s in seg if s['query']==k]
        assert len(rr)==len(part)
        for mode in ['direct','split','supported','extended']:
            if mode in ('direct','split'):
                result=evaluate(z,rows,rr,mode,6,5)
                correct=result['correct'];wrong=result['wrong']
                foreign=result['foreign_pairs'];worst=result['worst_ms'];accepted=''
            else:
                correct=wrong=worst=0;other=set();accepted=sum(s['accepted'] for s in part)
                for r,s in zip(rr,part):
                    assert r['start']==s['start'] and r['end']==s['end']
                    if not s['accepted']:continue
                    length=sum(b-a for a,b in json.loads(s[mode]))
                    if not length:continue
                    err=abs(s['lag_ms']-2*(r['source_start']-r['start']))
                    if s['winner']!=k:
                        other.add(s['winner']);wrong+=length
                    else:
                        worst=max(worst,err)
                        if err>5:wrong+=length
                        else:correct+=length
                foreign=len(other)
            n=z['processed']
            out.append(dict(query=k,mode=mode,segments=len(rr),accepted=accepted,points=n,correct=correct,wrong=wrong,missing=n-correct-wrong,coverage_pct=round(100*(correct+wrong)/n,4),foreign_pairs=foreign,worst_ms=worst))
    equalrows(folder/'by_query.csv',out,check)
    summaries=[]
    for m in ('direct','split','supported','extended'):
        sel=[r for r in out if r['mode']==m]
        s={k:sum(r[k] for r in sel) for k in ['segments','points','correct','wrong','missing','foreign_pairs']}
        acc=sum(r['accepted'] for r in sel) if m in ('supported','extended') else ''
        summaries.append(dict(mode=m,queries=len(sel),other_pairs=len(sel)*(len(lengths)-1),accepted=acc,**s,coverage_pct=round(100*(s['correct']+s['wrong'])/s['points'],4),worst_ms=max(r['worst_ms'] for r in sel)))
    equalrows(folder/'vote_summary.csv',summaries,check)
    print(*summaries,sep='\n')
if __name__=='__main__':replay(Path(sys.argv[1]),'--check' in sys.argv)
