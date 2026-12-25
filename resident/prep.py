from merge import *
import multiprocessing as mp,hashlib,json,csv,sys
from workload import rows,save
from pathlib import Path
def raw(r):
    if r['path'].startswith('virtual:'):
        from extend import get_extra
        _,key,g=r['path'].split(':')
        a=get_extra(key,int(g))
        assert hashlib.sha256(a).hexdigest()==r['blob_sha256']
        return a
    a=np.memmap(r['path'],dtype='<f8',mode='r',offset=int(r['pos']),shape=(6,int(r['length'])))
    return a
def base():
    res=[]
    for i,(name,file) in enumerate([('sources','src'),('queries','qry')]):
        for r in rows(name+'.csv'):
            r.update(side=i,path='data/'+file)
            res.append(r)
    return res
def process(r,v=None):
    if v is None:v=raw(r)
    n=v.shape[1]-W+1;q=int(r['side'])
    assert hashlib.sha256(v).hexdigest()==r['blob_sha256'] and n>=K
    pack={}
    for e in [0,1]:
        w,c,b,s,l=proxy(v[e],n,G if q else A,0,q==1)
        a,bad=bound(c,b,not q)
        a=np.pad(a,((0,0),(0,6))).astype(np.int16)
        assert np.max(a)<=2048
        m=str(e)
        pack['c'+m]=a
        pack['w'+m]=np.ascontiguousarray(np.pad(w,((0,0),(0,1))) if q else w[:,:400])
        pack['s'+m]=np.ascontiguousarray(s if q else s[:,0])
        if q:
            l=np.ceil(l/(M*M)).astype('i4');l[bad]=0;pack['l'+m]=l
    np.savez(r['idx'],**pack)
    return len(a)
def warm():
    process0=np.random.default_rng(3818).normal(size=3200)
    for q in (0,1):
        _,c,b,_,_=proxy(process0,2401,80 if q else 160,0,q==1)
        bound(c,b,not q)
def prepare(tag,rs,workers=20):
    warm();folder=Path('data')/tag;folder.mkdir(exist_ok=True)
    for i,r in enumerate(rs):r['idx']=str(folder/('%07d.npz'%i))
    with mp.get_context('fork').Pool(workers) as pool:
        t=clock()
        for i,v in enumerate(pool.imap(process,rs,chunksize=4)):
            rs[i]['packets']=v
            if i%200==0:print(tag,i,len(rs),round(clock()-t,2),flush=True)
        elapsed=clock()-t
    save('output/'+tag+'.csv',rs)
    print('build',elapsed,flush=True)
    Path('output/'+tag+'_prep.json').write_text(json.dumps(dict(seconds=elapsed,workers=workers,rows=len(rs),packets=sum(r['packets'] for r in rs))))
