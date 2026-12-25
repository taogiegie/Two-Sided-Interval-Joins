"""Run the CPU adapter and exact verification on a synthetic identity join."""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys, json, os

if not __debug__:
    raise RuntimeError("Run without -O to enable comparison checks.")
sys.path.insert(0, str(Path(__file__).resolve().parent/"bench"))

def main(folder):
    os.environ["NUMBA_CACHE_DIR"] = str(folder/"jit")
    from adapter_checks import simulate, ex, lib, b, np
    from suite import finish
    ex.check(np, lib)
    # One eligible lag and K=2,001 starts. Identical inputs score exactly one.
    v = np.random.default_rng(102).normal(size=(4,2400))
    edges = [(0,1),(2,3),(0,2),(0,3),(1,2),(1,3)]
    a = np.stack([v[i]-v[j] for i,j in edges])[None]
    ref = [(0,0,0,h,0,2400,"1") for h in range(4)]
    np.savez(folder/"identity.npz", X=a, Y=a)
    truth = folder/"stream_identity.hits"
    truth.write_text(json.dumps(ref))
    b.data(folder/"identity.npz",0,0)
    assert b.reference(truth)==ref
    first = None
    for mode in ("cuVSflat","cuVSrange"):
        key, rows, count, stats = simulate(b.X,b.Y,mode)
        assert rows == ref and count==2
        assert first is None or first==key
        first=key
    candidates = np.array([[0,0,2000,2000]]*2, dtype=np.int32)
    for cp in (False,True):
        assert finish(candidates,cp,None)[0]==ref
    print("PASS NumPy saturation, cutoff, both simulated adapters and both CPU verifiers.")
    print("Identity join: two witnesses, four exact intervals with score one.")

if __name__=="__main__":
    with TemporaryDirectory() as folder:
        main(Path(folder))
