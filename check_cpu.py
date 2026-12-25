"""Exercise CPU paths in isolation and validate a fresh oracle round trip."""
from pathlib import Path
import subprocess,sys,json
from tempfile import TemporaryDirectory
base=Path(__file__).resolve().parent
def run(where,script,*args):
    print('[check]',where,script,flush=True)
    subprocess.run([sys.executable,'-B',script,*args],cwd=base/where,check=True)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable Python assertions')
    for folder in ('resident','transfer','engine'):
        run(folder,'smoke.py')
    with TemporaryDirectory() as tmp:
        root=Path(tmp)/'demo'
        run('engine','example.py',root)
        run('engine','reference.py',root/'demo.npz',root/'check.hits')
        assert json.loads((root/'stream_demo.hits').read_bytes())==json.loads((root/'check.hits').read_bytes())
    print('All CPU checks passed.')

