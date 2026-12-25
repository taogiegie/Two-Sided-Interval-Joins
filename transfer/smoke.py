"""Independent CPU smoke. No downloads or dataset files."""
import numpy as np
from oracle10 import verify
from pathlib import Path
from tempfile import TemporaryDirectory
import os
if not __debug__:
    raise RuntimeError("Run without -O")
with TemporaryDirectory() as tmp:
    # Candidate verifier caches compiled functions alongside its module by default.
    os.environ["NUMBA_CACHE_DIR"]=tmp
    import verify400 as verifier
    rng = np.random.default_rng(371)
    raw = rng.standard_normal((4,2400))
    x = np.array([raw[i]-raw[j] for i,j in [(0,1),(2,3),(0,2),(0,3),(1,2),(1,3)]])
    exact, stats = verify(x[None], x[None], 400, 2001, 95, integer_grid=True)
    src = verifier.Exact(x)
    found, _, _ = verifier.solve([src], src, [(0,2000,2000)])
    from fractions import Fraction
    rows=sorted((0,int(f),int(d),int(h),int(l),int(r),str(Fraction(int(v),int(b)))) for f,d,h,l,r,v,b in found)
    assert rows==list(exact) and len(rows)==4 and all(a[-1]=='1' for a in rows), (rows, exact)
    print('Identity test passed: 4 maximal intervals, scores exactly 1.')

