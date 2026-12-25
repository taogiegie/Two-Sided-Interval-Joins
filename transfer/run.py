"""Replay one table group sequentially and validate each result against archived digests."""
import csv,json,sys,subprocess,statistics
from pathlib import Path
from prepare import validate
R=Path("res")
R.mkdir(exist_ok=True)
with open("../tables/transfer.csv",encoding="utf-8-sig") as f:
    manifest=list(csv.DictReader(f))
def execute(group,name,rows):
    validate(name)
    first=rows[0]
    tag=group+"_"+name
    log=R/(tag+".jsonl")
    if log.exists(): raise FileExistsError(str(log)+" already exists, use a fresh working copy")
    timed=int(first["reps"])
    if group in ["sweep","axes","base","wide"]:
        methods="Quick,Grid,Cert,Strip,GEMM" if group in ["sweep","base"] else "Quick,Cert,Strip,GEMM"
        args=['bench10.py',tag,name,'0','eight' if group=='wide' else group,str(timed),methods]
    else:
        methods={"stream":"Grid,Cert,Strip,Split,Hybrid,Packet,GEMM",
                 "bal":"Strip,StripB,CertB,GridB,GEMMB"}.get(group,"Grid,Strip,Split,GEMM")
        args=['balance10.py' if group=='bal' else 'stream10.py',tag,name,first['batch'],first['order'],str(timed),methods]
    print(*args,flush=True)
    subprocess.run([sys.executable,"-B",*args],check=True)
    parsed=[json.loads(s) for s in log.read_text().splitlines()]
    for row in rows:
        key=tuple(int(row[k]) for k in ('W','K','tau'))
        for m in methods.split(','):
            sub=[r for r in parsed if r['method']==m and (r.get('W',400),r.get('K',2001),r.get('tau',95))==key]
            assert sorted(r['rep'] for r in sub)==list(range(timed+1)), (tag,m,key)
            assert all(r['digest']==row['digest'] and r['hits']==int(row['hits']) for r in sub), (tag,m,key,'answer mismatch')
            print('verified',tag,key,m,'median total seconds',statistics.median(r['total'] for r in sub if r['rep']))
if __name__=='__main__':
    if len(sys.argv)<2: raise SystemExit("python run.py GROUP [DATASET ...]")
    group=sys.argv[1]
    rows=[r for r in manifest if r['group']==group]
    assert rows,group
    for name in sys.argv[2:] or list(dict.fromkeys(r['dataset'] for r in rows)):
        subset=[r for r in rows if r['dataset']==name]
        if not subset:raise ValueError(name)
        execute(group,name,subset)

