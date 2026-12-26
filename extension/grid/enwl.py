"""Read the 16 frozen ENWL/CSIRO OpenDSS cases with explicit ABCN.
See GRID.md. No use of three-wire equivalents or Kron reduction.
"""
from pathlib import Path
import re
from collections import defaultdict
import numpy as np

ROOT=Path(__file__).resolve().parent
CASES={"10_4":"network_10/Feeder_4","17_2":"network_17/Feeder_2","14_2":"Network_14/Feeder_2",
       "1_2":"network_1/Feeder_2","4_6":"network_4/Feeder_6"}
ADDED=('5_4','22_4','11_3','2_5','18_7','3_5','15_5','7_7','21_5','20_2','25_2')
CASES.update({key:"network_"+key.replace("_","/Feeder_") for key in ADDED})

def case(key="10_4", compact=True):
    """Returns model fields indexed by bus, including root at 0.
    service maps each LOAD number (in order) to one bus index.
    Z is in ohms; S in complex kVA; phase is 0=A,1=B,2=C,-1=no load.
    """
    base=ROOT/"raw"/CASES[key]
    def read(name):
        return (base/name).read_text(encoding="utf8")
    master=read("Master.dss")
    assert "BasekV=0.416 pu=1.00 ISC3=100000 ISC1=100000" in master
    assert "bus1=sourcebus.4 bus2=sourcebus.0 R=0.0 X=1E-10" in master
    assert "DefaultBaseFreq=50" in master
    zkm={}
    for x in read("LineCode.txt").split("New LineCode.")[1:]:
        assert "nphases=4 Units=km" in x
        r,xm,c=(np.array([[float(v) for v in row.split()] for row in m.split("|")])
                for m in re.findall(r"[RXC]matrix=\(([^)]+)\)",x))
        z=r+1j*xm
        assert z.shape==(4,4) and np.allclose(z,z.T) and (c==0).all()
        assert np.linalg.eigvalsh(r).min()>0
        zkm[x.split()[0]]=z
    parent_raw={"sourcebus":None}
    lengths={}
    codes={}
    names={}
    for row in read("Lines.txt").splitlines():
        if not row.startswith("New "): continue
        label,u,v,code,ds=re.fullmatch(r"New Line\.(\w+) Bus1=(\w+)\.1\.2\.3\.4 Bus2=(\w+)\.1\.2\.3\.4 phases=4 Linecode=(\w+) Length=(\S+) Units=m",row).groups()
        assert v not in parent_raw and u in parent_raw and float(ds)>0
        parent_raw[v]=u
        lengths[v]=float(ds)
        codes[v]=code
        names[v]=label
    loads={}
    for row in read("Loads.txt").splitlines():
        if not row.startswith("New "): continue
        lid,node,phase,kw=re.fullmatch(r"New Load\.(LOAD\d+) Phases=1 Bus1=(\w+)\.([123])\.4 kV=0.23 kW=(\S+)\s+PF=0.95",row).groups()
        assert lid=="LOAD"+str(len(loads)+1) and node not in loads and node in parent_raw
        loads[node]=(lid,int(phase)-1,float(kw))
    if compact:
        # Every retained non-root bus has downstream injection(s).
        live=set()
        for v in loads:
            while v and v not in live:
                live.add(v)
                v=parent_raw[v]
        children=defaultdict(list)
        for v in live:
            children[parent_raw[v]].append(v)
        # A constant-type unbranched run has exactly the same current in every
        # section. Keep the boundaries, all interfaces and every injection.
        buses=[v for v in parent_raw if v in live and
               (v=="sourcebus" or v in loads or len(children[v])!=1 or
                codes[v]!=codes[children[v][0]])]
    else:
        buses=list(parent_raw)
    idx={v:i for i,v in enumerate(buses)}
    n=len(buses)
    parent=np.full(n,-1,int)
    length_m=np.zeros(n)
    Z=np.zeros((n,4,4),complex)
    code=["source"]+[codes[v] for v in buses[1:]]
    original_lines=[[] for _ in buses]
    for j,v in enumerate(buses[1:],1):
        while True:
            assert code[j]==codes[v]
            length_m[j]+=lengths[v]
            original_lines[j].append(names[v])
            v=parent_raw[v]
            if v in idx: break
        original_lines[j].reverse()
        parent[j]=idx[v]
        Z[j]=length_m[j]*zkm[code[j]]/1000
    assert np.all(parent < np.arange(n))
    service=np.array([idx[v] for v in loads])
    phase=np.full(n,-1,int)
    phase[service]=[x[1] for x in loads.values()]
    S=np.zeros(n,complex)
    S[service]=np.array([x[2] for x in loads.values()])*(1+1j*np.tan(np.arccos(.95)))
    ground=np.full(n,np.inf,dtype=complex)
    ground[0]=1e-10j
    return dict(buses=buses,parent=parent,Z=Z,S=S,ztr=0j,kva=None,
                code=code,length_m=length_m,ground=ground,pf=.95,Vll=416.,
                hz=50.,Isc3_A=100000.,Isc1_A=100000.,service=service,phase=phase,
                IDs=[x[0] for x in loads.values()],original_lines=original_lines,
                zkm=zkm,raw_nodes=len(parent_raw))

if __name__=="__main__":
    for k in CASES:
        d=case(k)
        print(k,len(d["buses"]),d["buses"],d["service"],d["phase"][d["service"]],d["length_m"].sum())
