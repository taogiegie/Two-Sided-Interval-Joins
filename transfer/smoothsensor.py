import sys
sys.path.insert(0,'.')
from make import ingest,diff,write,np
for i,name in enumerate(['smoothmove']):
 import os
 here=os.getcwd()
 os.chdir(".");v=ingest(i);os.chdir(here)
 xx=[];yy=[];lag=[]
 for t in range(0,len(v)-24000+1,24000):
  for j in range(0,v.shape[1]-3,4):
   a=v[t:t+24000,j:j+4].T
   if not np.isfinite(a).all() or a.std(1).min()<=1e-9:continue
   u,w=(300,0) if len(xx)%2 else (0,300)
   xx.append(diff(a[:,u:u+23700]));yy.append(diff(a[:,w:w+23700]));lag.append(w-u)
 write(name,xx,yy,np.arange(len(yy)),lag)
