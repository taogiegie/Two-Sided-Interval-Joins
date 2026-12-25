"""Make an input-only .npz from local PhysioNet EEGMMIDB R04/R08 originals."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
from inputs import N,PAD

records={}
def digest(buf):return hashlib.sha256(buf).hexdigest()

def edf(p):
    # EEGMMIDB R04/R08 64 integer channels, one EDF+ annotation slot.
    a=p.read_bytes()
    nr=int(a[236:244]);ns=int(a[252:256]);head=int(a[184:192]);dt=float(a[244:252])
    assert ns==65 and head==16896 and dt==1
    col=[];k=256
    for w in [16,80,8,8,8,8,8,80,8,32]:
        block=a[k:k+w*ns];k+=w*ns
        col.append([block[i:i+w].decode('ascii').strip() for i in range(0,len(block),w)])
    assert len(set(col[0][:64]))==64 and all(v=='uV' for v in col[2][:64])
    assert col[3][:64]==col[5][:64] and col[4][:64]==col[6][:64]
    assert [int(z) for z in col[8]]==[160]*64+[80]
    b=np.frombuffer(a[head:],dtype='<i2').reshape(nr,10320)[:,:10240].reshape(nr,64,160).transpose(1,0,2).reshape(64,-1)
    records[p.name]={'sha256':digest(a),'bytes':len(a),'channels':col[0][:64],'rate_hz':160}
    return b

def main():
    p=argparse.ArgumentParser()
    p.add_argument('edf_dir',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--subjects',type=int,default=4,choices=range(4,9))
    args=p.parse_args()
    pieces=[]
    for run in (4,8):
      for a in range(args.subjects):
        path=args.edf_dir/f'S{a+1:03d}R{run:02d}.edf'
        b=edf(path)
        start=1600+400*a-PAD
        pieces.append(b[:,start:start+N+2*PAD])
        records[path.name]['start_sample']=start
        records[path.name]['samples_per_channel']=N+2*PAD
    data=np.stack(pieces).astype('<i2').reshape(2,args.subjects,64,-1)
    assert data.shape==(2,args.subjects,64,N+2*PAD)
    assert all(v['channels']==next(iter(records.values()))['channels'] for v in records.values())
    np.savez_compressed(args.dest,data=data,records=json.dumps(records,sort_keys=True))
    print('N=',N,'data=',data.shape,'sha256=',digest(data.tobytes()),'input bytes=',args.dest.stat().st_size)

if __name__=='__main__':main()
