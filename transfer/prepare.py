"""Stage validated input jobs for the transfer runners. Run from transfer/."""
from pathlib import Path
import hashlib, json, sys, subprocess
from urllib.request import urlopen
import numpy as np

ROOT=Path(__file__).resolve().parent
if Path.cwd()!=ROOT or not __debug__:
    raise RuntimeError("Run from transfer/, with Python assertions enabled")
pins=json.loads(Path('input.json').read_text())
def call(*args):
    subprocess.run([sys.executable,'-B',*args],check=True)
def validate(name):
    p=Path(name+'.npz')
    if not p.exists():
        src=next((d/p for d in (Path('fresh'),Path('hold9'),Path('data9'),Path('../engine/inputs')) if (d/p).is_file()),None)
        if src is None: raise FileNotFoundError(p)
    else: src=p
    with np.load(src,allow_pickle=False) as z:
        x,y=z['X'],z['Y']
        assert all(v.dtype==np.float64 and v.flags.c_contiguous and v.shape[1]==6 and np.isfinite(v).all() for v in (x,y))
        sig=[len(x),len(y),x.shape[-1],y.shape[-1],*(hashlib.sha256(v).hexdigest() for v in (x,y))]
        assert sig==pins[name], (name, sig)
    if src!=p: p.symlink_to(src)
    print('verified',name,sig[:4],flush=True)
def sensor():
    specs=[
    ('319/mhealth+dataset',12634294,'3fb7a5e4bf2ec80c6f06f92472825753ebb5427bf030bc33b9a4811f78c9e17c'),
    ('322/gas+sensor+array+under+dynamic+gas+mixtures',12744868,'e06494d8008f453ba060b601a67fcb77b47d4453a2338879f2f346467788ea67'),
    ('321/electricityloaddiagrams20112014',14919547,'25409f41d93deea98c3ce62a023be746c7ed335414ad7b40eb1e6b0b11aea13b'),
    ('231/pamap2+physical+activity+monitoring',12765348,'dbd4d294f2b059aedc8968ebadb825885b1c907441e84c990bfa0899705b1e17')]
    for i,(suffix,n,digest) in enumerate(specs):
        p=Path(f'u{i}.zip')
        if p.is_file():
            with p.open('rb') as f: b=f.read(n)
        else:
            with urlopen('https://archive.ics.uci.edu/static/public/'+suffix+'.zip',timeout=180) as f: b=f.read(n)
        assert hashlib.sha256(b).hexdigest()==digest, (p, 'unexpected source prefix')
        if not p.exists(): p.write_bytes(b)
    call('make.py')
    call('more.py')
    call('smoothsensor.py')
    return [k for k in pins if k.startswith(('motion','gas','power','pam')) or k in ['smoothmove','mixed','many']]
def portfolios():
    for name,pin in [('old.zip','18c29af8ef5b7eb41a8d8e6c7653ac9319c9d3e7c27d88c252432fd1e08e2342'),
                     ('french.zip','40f34cf571d1f6ae4aed9474ef4445adfdd06a34f6bd826b5830853d50d68353')]:
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==pin,name
    from make import get,write
    X,Y=get()
    write('finance',X,Y,np.arange(len(Y)),np.full(len(Y),233))
    call('real8.py')
    return ['finance','vintage']
if __name__=='__main__':
    for arg in sys.argv[1:] or ['help']:
        if arg=='sweep':
            call('data9/build9.py')
            call('hold9/buildhold9.py')
            jobs='marketpair holdpair ettcrop bjpair marketviews holdviews'.split()
        elif arg=='q4':
            call('fresh/build10.py')
            call('fresh/check10.py')
            jobs=['autumn']
        elif arg=='sensors': jobs=sensor()
        elif arg=='portfolios': jobs=portfolios()
        elif arg in pins: jobs=[arg]
        else: raise SystemExit('Usage: python prepare.py sweep|q4|sensors|portfolios|DATASET ...')
        for name in jobs: validate(name)

