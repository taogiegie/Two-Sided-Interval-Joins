import mmap,numpy as np,time
def shared(shape,dt):
    n=int(np.prod(shape))*np.dtype(dt).itemsize
    return np.ndarray(shape,dtype=dt,buffer=mmap.mmap(-1,n))
def layout(records,q):
    count=sum(int(r['packets']) for r in records)
    res={'meta':shared((count,3),'i4')}
    with np.load(records[0]['idx']) as z:
        for name in z.files:
            a=z[name];res[name]=shared((count,*a.shape[1:]),a.dtype)
    spans=[];p=0
    for i,r in enumerate(records):
        v=p+int(r['packets']);spans.append((p,v,int(r['length'])-399));p=v
    res['spans']=spans
    return res
def populate(i):
    which,block,j,r=tasks[i]
    dst=groups[block];a,b,n=dst['spans'][j]
    dst['meta'][a:b]=np.column_stack([np.full(b-a,j),np.arange(b-a)*(80 if which else 160),np.full(b-a,n)])
    with np.load(r['idx']) as z:
        for name in z.files:dst[name][a:b]=z[name]
    return b-a
