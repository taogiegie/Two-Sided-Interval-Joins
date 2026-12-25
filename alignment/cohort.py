from fetch6 import *
old='086 032 056 074 003 030 066 070 025 035'.split()
order=sorted((f'{i:03}' for i in range(2,89) if f'{i:03}' not in old),key=lambda k:sha(('AHEPA7-'+k).encode()))
def group(m):return order[8*(m-1):8*m]
