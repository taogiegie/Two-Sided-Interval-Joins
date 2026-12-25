"""Build both 96-record auditory inputs. No motor archive is required."""
from pathlib import Path
import argparse,csv,sys,json
from hashlib import sha256
base=Path(__file__).resolve().parent
res=base.parent/'resident'
sys.path.insert(0,str(res))
import prepare as p
import numpy as np

def index(name):
    with (res/(name+'.csv')).open(encoding='utf8',newline='') as f:
        return {r['id']:r for r in csv.DictReader(f) if r['id'].startswith('A_')}

def main():
    if not __debug__:raise RuntimeError('Run without -O')
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('auditory',type=Path,help='PhysioNet auditory-eeg/1.0.0 root')
    cli.add_argument('--out',type=Path,default=base/'inputs')
    cli.add_argument('--flat',action='store_true',help='Read a local mirror with / replaced by _ in the relative paths')
    args=cli.parse_args()
    p.pair.root=args.auditory
    if args.flat:
        def flat(root,key,track):
            dat=root/('WFDB_Files_'+track+'_Data_'+key+'.dat')
            if key!='s01_ex01_s01':return dat.read_bytes()
            q=root/(track+'_Data_'+key+('.txt' if track=='Raw' else '.csv'))
            return np.loadtxt(q,skiprows=1,usecols=(1,2,3,4),delimiter=',').astype('<i4').tobytes()
        p.auditory=flat
    x,y=index('sources'),index('queries')
    assert len(x)==240 and x.keys()==y.keys()
    keys=sorted(k for k in x if min(int(v[k]['length']) for v in (x,y))>=24000)
    assert len(keys)==237
    target=json.loads((base.parent/'transfer/input.json').read_text())
    args.out.mkdir(parents=True,exist_ok=True)
    for n,name in enumerate(['eegcheck','eegnext']):
        path=args.out/(name+'.npz')
        if path.exists():raise FileExistsError(path)
        group=keys[96*n:96*(n+1)]
        arrays=[np.empty((96,6,min(int(v[k]['length']) for k in group)),dtype='<f8') for v in (x,y)]
        for i,k in enumerate(group):
            for a,u in zip(arrays,p.check_pair(x[k],y[k])):
                a[i]=u[:,:a.shape[-1]]
        spec=[96,96,*(a.shape[-1] for a in arrays),*(sha256(a).hexdigest() for a in arrays)]
        assert spec==target[name],(name,spec)
        print(name,'verified',spec,flush=True)
        with path.open('xb') as dst:np.savez(dst,X=arrays[0],Y=arrays[1])
if __name__=='__main__':main()

