"""Single-phase services on four-conductor radial circuits. Units kW, kvar, ohm, pu."""
from pathlib import Path
from functools import lru_cache
import json,hashlib
import numpy as np
import pandas as pd
from numba import njit

HOME=Path(__file__).resolve().parent
BASE=400/np.sqrt(3)
UNIT=np.exp(-2j*np.pi*np.arange(3)/3)
codes={'UG1':(.162,.747,.673,.651,.673,430),'UG3':(.822,.797,.719,.697,.719,180),
       'OH1':(.491,.777,.505,.462,.436,248.5),'OH2':(1.320,.812,.505,.462,.436,125),
       'OH3':(2.016,.825,.505,.462,.436,96)}
def sections(net):
    if net=='R':
        return [(j-1,j,35,'UG1') for j in range(2,11)]+[(i,j,m,'UG3') for i,j,m in
           [(3,11,30),(4,12,35),(12,13,35),(13,14,35),(14,15,30),(6,16,30),(9,17,30),(10,18,30)]]
    assert net=='C'
    return [(j-1,j,30,'OH1') for j in range(2,10)]+[(i,j,30,'OH'+str(k)) for i,j,k in
        [(3,10,2),(10,11,2),(11,12,3),(11,13,3),(10,14,3),(5,15,2),(15,16,2),(15,17,3),(16,18,3),(8,19,3),(9,20,3)]]

def grid(net):
    out=[]
    for i,j,m,c in sections(net):
        r,*x,rating=codes[c]
        z=.049+r*np.eye(4)+1j*np.array(x)[np.abs(np.subtract.outer(np.arange(4),np.arange(4)))]
        out.append((i,j,z*m/1000))
    return out

def design(net,k):
    rng=np.random.default_rng([20261218, int(net=='C'), k])
    sites=np.repeat([11,15,16,17,18],[1,4,5,3,4]) if net=='R' else np.repeat([12,13,14,17,18,19,20],[3,3,3,4,1,2,1])
    return rng.permutation(sites),rng.permutation(np.repeat(np.arange(3),[5,6,6]))

D=np.column_stack((np.eye(3),-np.ones(3)))
