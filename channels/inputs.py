"""Deterministic long-record views. All channels retain original EDF order."""
import numpy as np
N=8591
W=400
K=2001
PAD=32
SIZES=(4,8,16,32,64)

def cases(archive):
    data,repeat=archive
    for a in range(len(data)):
        delta=(-1 if a%2 else 1)*(a+3)
        X=data[a,:,PAD:PAD+N].astype(np.int64)
        Y=data[(a+1)%len(data),:,PAD:PAD+N].astype(np.int64)
        other=data[a,:,PAD+delta:PAD+delta+N].astype(np.int64)
        yield 'paired',a,None,X,repeat[a,:,PAD:PAD+N].astype(np.int64)
        yield 'unpaired',a,None,X,Y
        pair=Y.copy()
        pair[:2]=other[:2]
        yield 'one_edge',a,delta,X,pair
        mixed=Y.copy()
        noise=np.random.default_rng(1703+a).integers(-1,2,size=(3,N),dtype=np.int64)
        mixed[:3]=other[:3]+noise
        mixed[0,max(0,-delta)]+=3000
        mixed[1,N-max(0,delta)-1]-=3000
        mixed[2,N//2]+=3000  # One interior gap, up to two qualifying intervals.
        yield 'three_channels',a,delta,X,mixed
        yield 'all_channels',a,delta,X,other
