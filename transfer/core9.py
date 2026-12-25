import sys,os,time,json,hashlib,multiprocessing as mp,gc,math
from pathlib import Path
import numpy as np
from fractions import Fraction
from time import perf_counter as clock
sys.path.insert(0,'G')
import paired as p
os.chdir('..')
from residual import Exact,solve
from numba import njit,prange
