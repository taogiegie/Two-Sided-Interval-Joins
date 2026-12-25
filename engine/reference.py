"""Build stream_NAME.hits from NPZ with an independent fixed-grid CPU oracle."""
import argparse,json,sys
from pathlib import Path
from hashlib import sha256
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base.parent/'transfer'))
from oracle10 import verify,digest
import numpy as np

def main():
    if not __debug__:raise RuntimeError('Run without -O')
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('npz',type=Path)
    cli.add_argument('out',type=Path)
    cli.add_argument('--integer-grid',action='store_true',help='Use integer tests on the entire grid, including candidates')
    cli.add_argument('--prefix',type=int,help='Restrict both sides. Use only with matching --n and --q.')
    args=cli.parse_args()
    if args.out.exists():raise FileExistsError(args.out)
    with np.load(args.npz,allow_pickle=False) as d:
        x,y=(np.ascontiguousarray(d[t]) for t in ('X','Y'))
    for a in (x,y):
        assert a.dtype==np.float64 and a.ndim==3 and a.shape[1]==6 and a.shape[2]>=2400
        assert np.isfinite(a).all()
    name=args.npz.stem
    known=name in ('autumn','eegcheck','eegnext')
    if known:
        spec=[len(x),len(y),x.shape[-1],y.shape[-1],sha256(x).hexdigest(),sha256(y).hexdigest()]
        assert spec==json.loads((base.parent/'transfer/input.json').read_text())[name],('unexpected X or Y',spec)
    if args.prefix is not None:
        assert 1<=args.prefix<=min(len(x),len(y))
        x,y=x[:args.prefix],y[:args.prefix]
    rows,counts=verify(x,y,400,2001,95,args.integer_grid)
    print(name,len(x),len(y),counts,'hits',len(rows),'digest',digest(rows))
    if known:
        trial=base.parent/'trials/cold'
        match=False
        for log in sorted(trial.glob('*.jsonl')):
            with log.open(encoding='utf8') as f:r=json.loads(next(f))
            if (r['dataset'],r['nx'],r['ny'])==(name,len(x),len(y)):
                assert (r['digest'],r['hits'])==(digest(rows),len(rows)),r['dataset']
                match=True
        if args.prefix is None: assert match
        if match:print('Matched the archived count and exact result digest.')
    args.out.parent.mkdir(exist_ok=True,parents=True)
    with args.out.open('x',encoding='utf8') as f:json.dump(rows,f)
if __name__=='__main__':main()

