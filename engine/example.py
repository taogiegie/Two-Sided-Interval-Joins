"""Small, deterministic end-to-end inputs and oracle answers for the GPU suite."""
import argparse
import json
from pathlib import Path
from reference import verify, np

def main():
    if not __debug__:raise RuntimeError('Run without -O')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    dst=parser.parse_args().directory
    dst.mkdir(parents=True,exist_ok=False)
    # Discrete measurements avoid tiny near-zero differences in this example.
    rng=np.random.default_rng(1207)
    a=rng.integers(-4096,4097,(4,4,4096)).astype('float64')
    v=a[[1,0,3,2],:,256:3840].copy()
    def contrasts(x):
        return np.stack([x[:,i]-x[:,j] for i,j in [(0,1),(2,3),(0,2),(0,3),(1,2),(1,3)]],axis=1)
    X,Y=contrasts(a),contrasts(v)
    rows,counts=verify(X,Y,400,2001,95)
    expected=[(j,f,256,h,0,3584,'1') for j,f in enumerate([1,0,3,2]) for h in range(4)]
    assert rows==expected
    np.savez(dst/'demo.npz',X=X,Y=Y)
    (dst/'stream_demo.hits').write_text(json.dumps(rows),encoding='utf8')
    print('Oracle checked',len(rows),'maximal intervals. Lag +256, score 1.')
if __name__=='__main__':main()

