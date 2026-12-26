"""Topology-only stratification on all 16 ENWL feeders. Run offline."""
import csv
import numpy as np
try:
    from .enwl import case, ROOT, CASES, ADDED
except ImportError:
    from enwl import case, ROOT, CASES, ADDED

def attributes(key,compact=True):
    d=case(key,compact)
    m=len(d["buses"])
    b=d["service"]
    st=np.zeros((len(b),m),dtype=float)
    for k,j in enumerate(b):
        while j!=0:
            st[k,j]=1
            j=d["parent"][j]
    length=st@d["length_m"]
    z_series=np.einsum("ij,jkl->ikl",st,d["Z"])
    D=np.c_[np.eye(3),-np.ones(3)]
    loop=np.diagonal(D@z_series@D.T,axis1=1,axis2=2)
    Zabc=d["Z"][:,:3,:3]
    z1=(3*np.trace(Zabc,axis1=1,axis2=2)-Zabc.sum((1,2)))/6.
    wt=st@(z1.real*st.sum(0))
    ph=np.bincount(d["phase"][b],minlength=3)
    cohort="additional" if key in ADDED else ("stress" if key in ("1_2","4_6") else "initial")
    return dict(net=key,cohort=cohort,added_feeder=int(key in ADDED),raw_nodes=d["raw_nodes"],
            compact_nodes=m,services=len(b),A=ph[0],B=ph[1],C=ph[2],
            active_length_m=d["length_m"][st.any(0)].sum(),max_path_m=length.max(),
            median_path_m=np.median(length),max_loop_ohm=np.abs(loop).max(),
            max_z1_ohm=np.abs(st@z1).max(),weighted_ohm=wt.max())
def store_table(name,rows):
    with (ROOT/name).open("w",encoding="utf8",newline="") as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
def generate():
    rows=[]
    with (ROOT/"screen.csv").open(encoding="utf8") as fh:
        scores={i["name"].replace("network_","").replace("_Feeder",""):float(i["weighted_ohm"]) for i in csv.DictReader(fh)}
    for key in CASES:
        row=attributes(key)
        full=attributes(key,False)
        for name in ("max_path_m","max_loop_ohm","max_z1_ohm","weighted_ohm","active_length_m"):
            assert abs(row[name]-full[name])<1e-8,(key,name)
        if key in scores:assert abs(scores[key]-row["weighted_ohm"])<1.e-10
        rows.append(row)
    summary=[]
    for field,label in (("max_path_m","path_length"),("max_loop_ohm","impedance"),("services","service_count"),("weighted_ohm","weighted")):
        x=np.array([r[field] for r in rows])
        lo,hi=np.quantile(x,[1/3,2/3],method="linear")
        group=np.where(x<=lo,"low",np.where(x<=hi,"middle","high"))
        for r,g in zip(rows,group):r[label+"_stratum"]=g
        summary.append(dict(field=field,stratum=label+"_stratum",minimum=x.min(),low_inclusive_max=lo,
                            middle_inclusive_max=hi,maximum=x.max(),low=(group=="low").sum(),
                            middle=(group=="middle").sum(),high=(group=="high").sum()))
    assert len(rows)==16 and len(set(x["net"].split("_")[0] for x in rows))==16
    assert sum(row["added_feeder"] for row in rows)==11
    store_table("strata.csv",rows)
    store_table("strata_cutpoints.csv",summary)
    print("Verified path lengths, loop and positive-sequence impedances and screening scores on all 16 feeders")
    return rows
if __name__=="__main__":generate()
