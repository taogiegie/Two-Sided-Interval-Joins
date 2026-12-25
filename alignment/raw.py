"""Independent native-point arrays from the public sample mask, interval and vote files."""
from vote import *
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[name]='1'
from scipy.io import loadmat
import numpy as np
def arrays(folder):
    files=read(folder/'inputs.csv')
    for u in files:
        assert sha((D/(u['name']+'.set')).read_bytes())==u['sha256']
    ans=ints(folder/'answers.csv');seg=read(folder/'votes.csv')
    taps=[]
    for m in ints(folder/'truth_checks.csv'):
        k=m['query'];n=m['processed']
        assert m['status']=='validated'
        d=loadmat(D/('d'+k+'.set'),simplify_cells=True,variable_names=['etc','event'])
        gate=d['etc']['clean_sample_mask']
        assert sha(gate.astype('u1').tobytes())==m['mask_sha256']
        native=np.flatnonzero(gate)
        delta=2*(native-np.arange(n))
        assert len(native)==n and (delta>=0).all()
        labels={}
        for mode in ['direct','split','single','supported','extended']:
            y=np.zeros(n,'u1');worst=0
            if mode in ('direct','split','single'):
                ranges=[]
                for r in ans:
                    if r['query']!=k or r['mode']!=('split' if mode=='single' else mode):continue
                    p=r['phase']
                    if mode=='single' and p:continue
                    a,b=[math.ceil((5*r[j]+p)/2) for j in ('start','end')]
                    ranges.append((a,b,r['source'],5*r['lag']-p))
            else:
                ranges=[(a,b,z['winner'],float(z['lag_ms'])) for z in seg if z['query']==k for a,b in json.loads(z[mode])]
            for a,b,src,lag in ranges:
                assert 0<=a<b<=n
                if src!=k:y[a:b]|=2;continue
                err=np.abs(delta[a:b]-lag)
                worst=max(worst,float(err.max()))
                y[a:b]|=np.where(err>5,2,1).astype('u1')
            h=np.bincount(y,minlength=4)
            taps.append(dict(query=k,mode=mode,missing=h[0],correct=h[1],only_wrong=h[2],mixed=h[3],wrong=h[2]+h[3],worst_ms=worst,labels=sha(y.tobytes())))
            labels[mode]=y
    write(folder/'native.csv',taps)
if __name__=='__main__':arrays(Path(sys.argv[1]))
