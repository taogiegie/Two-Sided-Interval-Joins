"""Single-process CPU extension for the Grid:0 GPU witnesses.
Add the directory of this file to sys.path, then 'from cp_gpu import verify_gpu_job'.
Dependencies are checkpoint.py and the unmodified A10 verify400.py. No CUDA imports.
"""
from checkpoint import finish,v,K,T,W
def verify_gpu_job(task, X, Y):
    """Return (canonical_rows, accepted_diagonals, integer_fallback_diagonals).
    task=(i,t,k,z), where z has columns (source id, query start, source start)
    for query i and comes from the unshifted fixed-interval grid.
    """
    i,t,k,z=task
    if (t,k)!=(95,2001) or z.ndim!=2 or z.shape[1]!=3:
        raise ValueError('requires W=400, K=2001, tau=95 and three input columns')
    v.T=t;v.K=k
    i=int(i)
    valid=set();seen=set()
    for f,q,u in z.tolist():
        if q%K!=K-1:raise ValueError('expected a Grid:0 checkpoint at j*K-1')
        key=(i,f,u-q)
        if key in valid or (f,q,u) in seen:continue
        seen.add((f,q,u))
        if v.broad(X[f],Y[i],u,q,T):valid.add(key)
    ans,counts=finish(X,Y,sorted(valid),K-1,True)
    return ans,len(valid),int(counts[8])

