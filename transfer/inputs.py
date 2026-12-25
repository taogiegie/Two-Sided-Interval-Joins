from pathlib import Path
import os,sys,csv,hashlib,zipfile,json
for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from hashlib import sha256
def save(name,rows):
    with open(name,'w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
def load(path):
    with zipfile.ZipFile(path) as z:
        fn,=z.namelist()
        lines=z.read(fn).decode('latin1').splitlines()
    def extract(key):
        k,=[i for i,r in enumerate(lines) if r.strip()==key+' -- Daily']
        keys=[s.strip() for s in lines[k+1].split(',')[1:]]
        assert len(keys)==len(set(keys))==49
        data=[]
        for line in lines[k+2:]:
            if not line.strip():break
            if not line[0].isdigit():break
            data.append(line.split(','))
        dates=np.array([int(r[0]) for r in data])
        vals=np.array([r[1:] for r in data],dtype='d')
        assert np.all(np.diff(dates)>0) and vals.shape==(len(data),49)
        return keys,dates,vals
    return [lines[0],sha256(Path(path).read_bytes()).hexdigest(),*[extract('Average '+m+' Weighted Returns') for m in ['Value','Equal']]]
def get(write=False):
    a,b=[load(f) for f in ['old.zip','french.zip']]
    acts=[];xs=[];ys=[];meta={'old':a[:2],'new':b[:2]}
    for i,m in enumerate(['V','E'],2):
        h1,d1,v1=a[i];h2,d2,v2=b[i];assert set(h1)==set(h2)
        d,one,two=np.intersect1d(d1,d2,return_indices=True)
        meta[m]=[len(d1),len(d2),len(d),int(d.min()),int(d.max())]
        assert len(d)>=24000
        d=d[-24000:];one=one[-24000:];two=two[-24000:]
        meta[m].extend([int(np.sum(np.diff(one)!=1)),int(np.sum(np.diff(two)!=1))])
        v1=v1[one];v2=v2[two][:,[h2.index(x) for x in h1]]
        for k in range(6):
            t=4000*k
            for j in range(0,48,4):
                x=v1[t:t+4000,j:j+4].T.copy();y=v2[t:t+4000,j:j+4].T.copy()
                missing=int(np.isin([x,y],[-99.99,-999]).sum())
                row=dict(key=m+str(k)+'_'+str(j),names=' '.join(h1[j:j+4]),source_left=d[t],source_right=d[t+3999],query_left=d[t+233],query_right=d[t+3850],missing=missing,changed=int(np.sum(x[:,233:3851]!=y[:,233:3851])))
                if missing:row.update(id=-1,source_sha='',query_sha='')
                else:
                    def diff(v):return np.array([v[h]-v[l] for h,l in [(0,1),(2,3),(0,2),(0,3),(1,2),(1,3)]])
                    src=diff(x);qry=diff(y[:,233:3851])
                    row.update(id=len(xs),source_sha=sha256(src).hexdigest(),query_sha=sha256(qry).hexdigest())
                    xs.append(src);ys.append(qry)
                acts.append(row)
    if write:
        save('input.csv',acts);Path('version.json').write_text(json.dumps(meta,indent=2))
        print(meta, len(xs))
    return xs,ys
if __name__=='__main__':get(True)
