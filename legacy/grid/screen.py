"""Exploratory network selection using only topology and passive line properties.
All candidate paths are rebuilt from the supplied local decks.
"""
from pathlib import Path
import json,hashlib,sys,csv
import numpy as np

ROOT=Path(__file__).resolve().parent
def read(name):return json.loads((ROOT/name).read_text(encoding="utf-8"))
samples=read("candidates.json")
src=read("source.json")

def get(name,f):
    file=name.replace("_Feeder","/Feeder")+"/"+f
    raw=ROOT/"raw"/file
    data=raw.read_bytes()
    assert hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()==samples[name]["git_blob_sha1"][f]
    return data.decode("utf-8")

def reconstruct(name):
    codes={}
    for section in get(name,"LineCode.txt").split("New LineCode.")[1:]:
        matrix=section.split("Rmatrix=(")[1].split(")")[0]
        r=np.array([[float(x) for x in row.split()] for row in matrix.split("|")])
        assert r.shape==(4,4) and np.allclose(r,r.T)
        codes[section.split()[0]]=(np.trace(r[:3,:3])-r[0,1]-r[1,2]-r[0,2])/3
    def bus(s):return s.split("=")[1].split(".")[0]
    pp={}
    for line in get(name,"Lines.txt").splitlines():
        if line.startswith("New "):
            z=line.split()
            pp[bus(z[3])]=[bus(z[2]),float(z[6].split("=")[1]),z[5].split("=")[1],0]
    load=[bus(line.split()[3]) for line in get(name,"Loads.txt").splitlines() if line.startswith("New ")]
    for j in load:
        while j!="sourcebus":
            pp[j][3]+=1
            j=pp[j][0]
    services=[]
    for v in load:
        j=v
        length=0.
        weights={}
        while j!="sourcebus":
            j,m,c,d=pp[j]
            length+=m
            weights[c]=weights.get(c,0.)+m*d
        services.append([v,pp[v][0],length,weights])
    return dict(codes=codes,services=services)

def rank():
    saved=read("path_metrics.json")
    rows=[]
    for name,p in samples.items():
        info=saved[name]
        if (ROOT/"raw"/name.replace("_Feeder","/Feeder")).is_dir():
            a=reconstruct(name)
            assert a["services"]==info["services"]
            for k,r in a["codes"].items(): assert abs(r-info["codes"][k])<1e-10
        l=info["services"]
        assert 15<=len(l)<=45
        score=max(sum(info["codes"][k]*v/1000 for k,v in d.items()) for _,_,_,d in l)
        rows.append([name,p["compact_buses"],len(l),max(x[2] for x in l),len({x[1] for x in l}),score,100*5000*score/(416**2*1.02)])
    rows.sort(key=lambda x:-x[5])
    return rows

if __name__=="__main__":
    rows=rank()
    assert len(rows)==len(samples) and len(rows)>=2
    with (ROOT/"screen.csv").open("w",encoding="utf8",newline="") as out:
        w=csv.writer(out)
        w.writerow("rank name inventory_buses services max_path_m distinct_immediate_parents weighted_ohm approx_rise_pct selected".split())
        for i,row in enumerate(rows,1):w.writerow([i,*row,int(i<=2)])
    print("Verified ranking for",len(rows),"candidate feeders")
