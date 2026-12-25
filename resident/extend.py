"""Expand using all SHA verified EEGMMIDB files. Extra groups are disjoint sets of four electrodes."""
from prep import *
from workload import sg,contrast

extra=Path('data/extra')
hashes={Path(p).stem:h for h,p in (r.split() for r in Path('motor.sha').read_text().splitlines() if r.strip()) if p.endswith('.edf')}
old={r['id'][2:] for r in rows('sources.csv') if r['id'].startswith('M_')}
def load_edf(key):
    arr=(Path('data/edf')/(key+'.edf')).read_bytes()
    assert hashlib.sha256(arr).hexdigest()==hashes[key]
    n=int(arr[252:256]);rec=int(arr[244:252]);h=arr[256:256+256*n]
    names=[h[i*16:i*16+16].decode().strip().rstrip('.').upper() for i in range(n)]
    def fld(b):return np.array([float(h[b*n+8*i:b*n+8*i+8]) for i in range(n)])
    nums=fld(216).astype(int)
    dt=np.frombuffer(arr,dtype='<i2',offset=(1+n)*256).reshape(-1,nums.sum())
    fs=nums[0]//rec
    first=[names.index(z) for z in ['T7','F8','CZ','P4']]
    picks=np.array(first+[i for i in range(64) if i not in first])
    assert np.all(nums[picks]==nums[0]) and fs in (128,160)
    off=np.r_[0,np.cumsum(nums)]
    a=np.stack([dt[:,off[i]:off[i+1]].ravel() for i in picks])
    z=(a-fld(120)[picks,None])*((fld(112)-fld(104))/(fld(128)-fld(120)))[picks,None]+fld(104)[picks,None]
    return [names[i] for i in picks],fs,z
def filt(z,fs):
    z=sg.resample_poly(z,200,int(fs),axis=-1)
    return sg.sosfiltfilt(sg.butter(3,[3,32],btype='bandpass',fs=200,output='sos'),z)
def get_extra(key,group):
    _,fs,z=load_edf(key)
    return contrast(filt(z[group*4:group*4+4],fs))
def build_one(item):
    key,groups=item;file=extra/(key+'_'+str(groups)+'.json')
    if file.exists():return json.loads(file.read_text())
    names,fs,z=load_edf(key)
    subset=range(1,groups) if groups>1 else (0,)
    recs=[];rng=np.random.default_rng(49100+100*int(key[1:4])+int(key[5:7]))
    for g in subset:
        v=filt(z[g*4:g*4+4],fs);a=contrast(v)
        rid='M_'+key+('g%02d'%g if g else '')
        def store(b,side):
            b=np.ascontiguousarray(b,'<f8')
            name=rid+'_'+str(side)
            path=str(extra/(name+'.bin'))
            row=dict(id=rid,pos=0,length=b.shape[1],bytes=b.nbytes,input_sha256=hashes[key],blob_sha256=hashlib.sha256(b).hexdigest(),side=side,path=path,idx=str(extra/(name+'.npz')))
            if not g:b.tofile(path)
            row['packets']=process(row,b if g else None)
            if g:
                row['path']='virtual:'+key+':'+str(g)
            recs.append(row)
        store(a,0)
        if g==0:
            L=min(12000,v.shape[1]-1200)
            assert L>=2400
            t=int(rng.integers(100,min(v.shape[1]-L-100,max(101,v.shape[1]-13000))))
            u=v[:,t:t+L].copy();u-=u.mean(0)
            bad=int(rng.integers(0,4))
            noise=sg.sosfiltfilt(sg.butter(3,[3,32],fs=200,btype='bandpass',output='sos'),rng.normal(size=L))
            u[bad]+=noise*np.median(u.std(1))/noise.std()
            store(contrast(u),1)
            (extra/(key+'.truth')).write_text(json.dumps(dict(query=rid,start=t,bad=bad)))
    file.write_text(json.dumps(recs))
    return recs
def batch(tag,howmany,groups):
    extra.mkdir(exist_ok=False)
    warm()
    keys=sorted(p.stem for p in Path('data/edf').glob('*.edf') if p.stem not in old)
    if howmany:assert len(keys)>=howmany,(len(keys),howmany)
    keys=keys[:howmany or len(keys)]
    items=[(k,1) for k in keys]
    if groups>1:items.extend((k,groups) for k in sorted(old|set(keys)))
    res=rows('output/base.csv')
    t=clock()
    with mp.get_context('fork').Pool(20) as p:
        for i,d in enumerate(p.imap(build_one,items,chunksize=2)):
            res.extend(d)
            if i%100==0:print(i,len(items),clock()-t,flush=True)
    truth=rows('motor_truth.csv')+[json.loads((extra/(k+'.truth')).read_text()) for k in keys]
    save('output/'+tag+'.csv',res);save('output/'+tag+'_truth.csv',truth)
    names,_,_=load_edf(keys[0])
    out=dict(records=len(res),groups=groups,names=names,extra=len(keys),seconds=clock()-t)
    Path('output/'+tag+'_prep.json').write_text(json.dumps(out))
    print(out,flush=True)
