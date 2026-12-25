"""Read local PhysioNet releases. Run from a disposable copy of this directory."""
import argparse,sys,hashlib
from pathlib import Path
from workload import np,sg,rows,contrast
def digest(x):return hashlib.sha256(x).hexdigest()
def auditory(root,key,track):
    p=root/'WFDB_Files'/(track+'_Data')/(key+'.dat')
    if p.is_file():return p.read_bytes()
    if key!='s01_ex01_s01':raise FileNotFoundError(p)
    src=root/(track+'_Data')/(key+('.txt' if track=='Raw' else '.csv'))
    v=np.loadtxt(src,skiprows=1,usecols=(1,2,3,4),delimiter=',')
    assert np.all(np.isfinite(v))
    return v.astype('<i4').tobytes()

def pair(a,b):
    assert a['id']==b['id']
    key=a['id'][2:]
    if a['id'].startswith('A_'):
        v=[]
        for r,track in [(a,'Raw'),(b,'Filtered')]:
            buf=auditory(pair.root,key,track)
            assert digest(buf)==r['input_sha256'],(key,track)
            v.append(np.frombuffer(buf,'<i4').reshape(-1,4).T.astype('d'))
        bp=sg.butter(1,[1,40],fs=200,btype='bandpass',output='sos')
        notch=sg.tf2sos(*sg.iirnotch(50,30,fs=200))
        return contrast(sg.sosfiltfilt(notch,sg.sosfiltfilt(bp,v[0]))),contrast(v[1][::-1])
    from extend import load_edf,filt
    _,fs,z=load_edf(key)
    v=filt(z[:4],fs)
    rng=np.random.default_rng(49100+100*int(key[1:4])+int(key[5:7]))
    t=int(rng.integers(1000,v.shape[1]-13000))
    u=v[:,t:t+12000].copy();u-=u.mean(0)
    bad=int(rng.integers(0,4))
    noise=sg.sosfiltfilt(sg.butter(3,[3,32],fs=200,btype='bandpass',output='sos'),rng.normal(size=u.shape[-1]))
    u[bad]+=noise*np.median(u.std(1))/noise.std()
    return contrast(v),contrast(u)

def check_pair(a,b):
    signals=pair(a,b)
    for r,arr in zip([a,b],signals):
        assert np.isfinite(arr).all() and arr.shape==(6,int(r['length']))
        assert digest(np.ascontiguousarray(arr,'<f8'))==r['blob_sha256'],('Preprocessed bytes differ',r['id'])
    return signals

def base(auditory_root,motor_root):
    pair.root=auditory_root
    from extend import hashes
    assert len(hashes)==1526
    folder=Path('data/edf');folder.mkdir(parents=True,exist_ok=False)
    for k,h in hashes.items():
        source=motor_root/k[:4]/(k+'.edf')
        if not source.exists():source=motor_root/(k+'.edf')
        blob=source.read_bytes()
        assert digest(blob)==h,k
        (folder/source.name).write_bytes(blob)
    sources=rows('sources.csv')
    queries={r['id']:r for r in rows('queries.csv')}
    assert len(sources)==len(queries)==511
    with Path('data/src').open('xb') as x,Path('data/qry').open('xb') as y:
        for a in sources:
            b=queries[a['id']]
            for f,r,v in zip([x,y],[a,b],check_pair(a,b)):
                assert f.tell()==int(r['pos'])
                f.write(np.ascontiguousarray(v,'<f8'))
    print('Verified 511 base pairs and 1,526 EDF checksums.')

def expand():
    if not sys.platform.startswith('linux'):raise RuntimeError('Expansion uses Linux fork')
    import prep,extend,ultra
    assert Path('data/src').is_file() and Path('data/qry').is_file()
    for p in ('data/base','data/extra','data/ultra','output'):
        if Path(p).exists():raise FileExistsError(p)
    Path('output').mkdir()
    prep.prepare('base',prep.base())
    extend.batch('wide',1255,16)
    ultra.build()
    for name,expected in [('wide','8c4efcc3476b7034ddeac770793f62ff3e5f84d40ac30dc3428eae7c585fbd3d'),
                          ('ultra','9938d709c1928e3355b89d6c5977110902addbcc7e00c33a33e8315884cda90a')]:
        h=hashlib.sha256()
        for r in rows('output/'+name+'.csv'):
            h.update(('|'.join(r[k] for k in ('id','side','length','blob_sha256','packets'))+'\n').encode())
        assert h.hexdigest()==expected,('Expanded manifest differs from archived inputs',name,h.hexdigest())
    Path('output/ready').write_text('verified')

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest='step',required=True)
    parser=sub.add_parser('base')
    parser.add_argument('auditory',type=Path);parser.add_argument('motor',type=Path)
    sub.add_parser('expand')
    args=p.parse_args()
    if args.step=='base':base(args.auditory,args.motor)
    else:expand()

