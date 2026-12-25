from inputs import load,save
from make import diff,write,np
import itertools
x0,x1=map(load,['old.zip','french.zip'])
groups=[tuple(sorted((np.array(h)+j)%49)) for h in [(0,1,4,10),(0,2,9,21)] for j in range(49)]
assert max(len(set(a)&set(b)) for a,b in itertools.combinations(groups,2))<=2
X=[];Y=[];ids=[];lag=[];track=[]
for i,wt in enumerate(['V','E'],2):
 h1,d1,a=x0[i];h2,d2,b=x1[i]
 dates,s,t=np.intersect1d(d1,d2,return_indices=True)
 assert np.all(np.diff(s[-24000:])==1) and np.all(np.diff(t[-24000:])==1)
 a=a[s[-24000:]];b=b[t[-24000:]][:,[h2.index(x) for x in h1]]
 for block in range(6):
  for j,g in enumerate(groups):
   start=block*4000
   u,v=(300,0) if j%2 else (0,300)
   x=a[start+u:start+u+3700,g].T;y=b[start+v:start+v+3700,g].T
   if np.isin([x,y],[-99.99,-999]).any():continue
   D=v-u;L=max(0,-D);R=min(3700,3700-D)
   change=np.count_nonzero(x[:,L+D:R+D]!=y[:,L:R])
   track.append(dict(q=len(Y),weight=wt,block=block,group=j,columns=' '.join(h1[k] for k in g),lag=D,changed=change))
   ids.append(len(X));lag.append(D);X.append(diff(x));Y.append(diff(y))
write('vintage',X,Y,ids,lag);save('vintage.csv',track)
