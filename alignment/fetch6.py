from pathlib import Path
import os,csv,subprocess,time,hashlib,sys,re,xml.etree.ElementTree as E,json
from concurrent.futures import ThreadPoolExecutor
R=Path(__file__).resolve().parent
os.chdir(R)
if not __debug__: raise RuntimeError('Keep assertions enabled')
D=R/'data'

BASE='https://s3.amazonaws.com/openneuro.org/'
def write(name,rows):
    rows=list(rows)
    with open(name,'w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,rows[0].keys());w.writeheader();w.writerows(rows)
def read(name):
    with open(name,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(b):return hashlib.sha256(b).hexdigest()
db=json.loads((R/'sources.json').read_text())
def fetch(name):
    from urllib.request import urlopen
    D.mkdir(exist_ok=True)
    dst=D/(name+'.set')
    meta=db[name]
    if dst.is_file():
        b=dst.read_bytes()
    else:
        with urlopen(meta['url'],timeout=240) as stream: b=stream.read(meta['size']+1)
    if len(b)!=meta['size'] or sha(b)!=meta['sha256']:
        raise ValueError('Wrong source version: '+name)
    if not dst.is_file(): dst.write_bytes(b)
    print(name,'verified',flush=True)
if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool: list(pool.map(fetch,sorted(db)))
