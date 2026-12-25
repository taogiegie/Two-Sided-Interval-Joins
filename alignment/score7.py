from score6 import *
from vote import replay
from raw import arrays
if __name__=='__main__':
    for m in map(int,sys.argv[1:]):
        z=Path('wave'+str(m))
        score(z);replay(z);arrays(z)
        print('audited',m,flush=True)
