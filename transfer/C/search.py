"""Public entry point. A record has four aligned physical channels and samples in columns. Use Python without -O."""
from pathlib import Path
import os,sys,csv,math
if not __debug__:raise RuntimeError('Do not disable assertions')
ROOT=Path(__file__).resolve().parent
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS']:os.environ[k]='1'
sys.path.insert(0,str(ROOT/'rigor/new'))
sys.path.insert(0,str(ROOT.parent/'B'))
from merge import Combined,Exact,quick,setup
from workload import contrast,tri,np,K,W,save,TAU
def prepare(v,edges=False):
    z=np.asarray(v,dtype=np.float64)
    if z.ndim!=2 or len(z)!=(6 if edges else 4) or not np.isfinite(z).all():
        raise ValueError('Expected finite input with shape (channels,samples)')
    if not edges:
        with np.errstate(over='raise',invalid='raise'):z=contrast(z)
    return np.ascontiguousarray(z)
def suspect(z):
    # A heuristic for optional acceleration only. It has no role in the default proof.
    p=np.abs(z).max()
    if p>1e90 or p<1e-8:return True
    blocks=z[:,:200*(z.shape[1]//200)].reshape(len(z),-1,200)
    spans=np.ptp(blocks,axis=-1)
    return bool(np.any(spans<np.maximum(1e-6,np.ptp(z,axis=-1)[:,None]*1e-5)))
def join(sources,queries,*,edges=False,mode='strict',diagnostics=None):
    """Mappings id -> 4 x N arrays. edges=True for 6 differences in 01,23,02,03,12,13 order."""
    if mode not in ['strict','guarded','residual']:raise ValueError('strict, residual or guarded')
    xs={k:prepare(v,edges) for k,v in sources.items() if np.shape(v)[-1]>=K+W-1}
    ys={k:prepare(v,edges) for k,v in queries.items() if np.shape(v)[-1]>=K+W-1}
    if not xs or not ys:
        if diagnostics is not None:diagnostics.update(engine='empty')
        return []
    output=[];names=list(xs);xx=list(xs.values())
    strict=mode!='guarded' or any(suspect(a) for a in xx+list(ys.values()))
    if strict:
        solver=quick
        if mode=='residual':
            from residual import solve
            solver=solve
        obj=Combined(xx)
        for name,y in ys.items():
            pairs,_=obj.get(y,'closed')
            results,_,_=solver([Exact(z) for z in xx],Exact(y),pairs)
            for f,lag,h,lo,hi,num,den in results:
                output.append(dict(query=name,source=names[f],lag=lag,triangle=h,start=lo,end=hi,weakest=math.sqrt(num/den),num=str(num),den=str(den)))
    else:
        from chain import normalize,Chain,collect
        xx=[normalize(z) for z in xx];obj=Chain(xx,TAU,K,g=80)
        for name,y in ys.items():
            y=normalize(y);pairs,_=obj.get(y)
            for f,lag,h,lo,hi,w in collect(xx,y,pairs,TAU,K)[0]:
                output.append(dict(query=name,source=names[f],lag=lag,triangle=h,start=lo,end=hi,weakest=w,num='',den=''))
    if diagnostics is not None:diagnostics.update(engine='residual' if mode=='residual' else 'strict' if strict else 'approximate',index_bytes=obj.bytes)
    return output
if __name__=='__main__':
    x=np.random.default_rng(813).normal(size=(4,4400))
    y=x[:,721:3421].copy()
    y[2]+=np.random.default_rng(2).normal(size=len(y[0]))*3.
    z=join({'example':x},{'crop':y})
    assert [(a['lag'],a['triangle'],a['start'],a['end']) for a in z]==[(721,1,0,2700)]
    zz=join({'example':x},{'crop':y},mode='residual')
    assert [(a['lag'],a['triangle'],a['start'],a['end'],a['weakest']) for a in zz]==[(721,1,0,2700,1.)]
    assert not join({'short':x[:,:2000]},{'other':x})
    print('Smoke passed',z[0]['lag'],z[0]['end'],z[0]['weakest'])
