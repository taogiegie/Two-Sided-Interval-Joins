"""Check the entire autumn job with the independent oracle10 implementation."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from oracle10 import verify,digest,check
import numpy as np


def shard(start):
    expected = json.loads((HERE / 'expected10.json').read_bytes())['autumn']
    with np.load(HERE/'autumn.npz', allow_pickle=False) as data:
        x,y = data['X'],data['Y']
    for label,v in [('X',x),('Y',y)]:
        check(v.shape==(420,6,4096) and v.dtype==np.float64, label)
        check(sha256(v.tobytes()).hexdigest()==expected[label],label)
    rows,stats = verify(x,y[start:start+105],400,2001,95)
    return [(q+start,*rest) for q,*rest in rows],stats


if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4) as pool:
        chunks = list(pool.map(shard,[0,105,210,315]))
    rows = sorted(r for rs,info in chunks for r in rs)
    stats = {k:sum(t[k] for _,t in chunks) for k in chunks[0][1]}
    stats['grid_points'] = 1
    expected = json.loads((HERE/'expected10.json').read_bytes())['autumn']
    record = dict(dataset='autumn', W=400, K=2001, tau=95, nx=420, ny=420,
                  N=4096, M=4096, x=expected['X'], y=expected['Y'], **stats,
                  integer_grid=False, hits=len(rows), digest=digest(rows))
    print(record)
    with (HERE/'oracle_autumn.jsonl').open('w',encoding='utf-8') as f:
        print(json.dumps(dict(**record,rows=rows), separators=(',',':')),file=f)
