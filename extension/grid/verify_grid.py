"""Offline verification and engineering export of the ENWL inputs.
Use restore_inputs.py first. No source file is downloaded.
"""
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np
from enwl import case,ROOT,CASES

def verify_inputs():
    src=json.loads((ROOT/"source.json").read_text(encoding="utf-8"))
    report=[]
    for name,blob in src["files"].items():
        url="https://raw.githubusercontent.com/{repository}/{commit}/{source}/".format(**src)+name
        local=ROOT/"raw"/name
        data=local.read_bytes()
        h=hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
        if blob!=h:
            raise ValueError("Mismatch for "+name)
        report.append((name,len(data),hashlib.sha256(data).hexdigest(),h,url))
    return report

def sweep(d, mode="base"):
    # Transfer check only: retain the deck's no-load magnitude as stiff
    # sending voltage. No source impedance, transformer or voltage controls.
    u0=np.r_[d['Vll']/np.sqrt(3)*np.exp(-2j*np.pi*np.arange(3)/3),0j]
    n=len(d['buses'])
    v=np.tile(u0,(n,1))
    load=d['service']
    phase=d['phase'][load].copy()
    s=1000*d['S'][load]
    if mode=="reverse":
        phase=(phase+1)%3
        s=s-2700
    p=d['parent']
    for iteration in range(100):
        i=np.zeros_like(v)
        i[load,phase]=np.conj(s/(v[load,phase]-v[load,3]))
        i[load,3]=-i[load,phase]
        for j in range(n-1,0,-1):
            i[p[j]]+=i[j]
        dv=np.einsum("nij,nj->ni",d["Z"],i)
        w=v.copy()
        for j in range(1,n):
            w[j]=w[p[j]]-dv[j]
        residual=np.max(np.abs(w-v))
        v=w
        if residual < 1.e-10: break
    assert residual<1.e-10
    assert np.max(np.abs(i.sum(axis=1))) < 1.e-9
    loss=np.sum(dv*np.conj(i))
    power_residual=np.abs(np.vdot(i[0],u0)-s.sum()-loss)
    assert power_residual<1.e-6
    return v,i,loss,power_residual

def write_csv(name,head,rows):
    with (ROOT/name).open('w',newline='',encoding='utf8') as out:
        c=csv.writer(out)
        c.writerow(head.split())
        c.writerows(rows)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.parse_args()
    files=verify_inputs()
    # Keep the distributed input manifest intact on all platforms.
    service=[];lines=[];checks=[]
    for key in CASES:
        a=case(key,False)
        b=case(key)
        for lid,j in zip(b["IDs"],b["service"]):
            service.append((key,lid,b["buses"][j],"ABC"[b["phase"][j]],b["S"][j].real,b["S"][j].imag))
        for j in range(1,len(b["buses"])):
            lines.append((key,b["buses"][b["parent"][j]],b["buses"][j],b["code"][j],b["length_m"][j]," ".join(b["original_lines"][j])))
        common=[a["buses"].index(x) for x in b["buses"]]
        for mode in ("base","reverse"):
            v0,i0,loss0,err0=sweep(a,mode)
            v1,i1,loss1,err1=sweep(b,mode)
            verr=np.max(np.abs(v0[common]-v1))
            ierr=np.max(np.abs(i0[common]-i1))
            lerr=abs(loss0-loss1)
            assert verr<1e-8 and ierr<1e-8 and lerr<1e-7
            checks.append((key,mode,len(v0),len(v1),len(b["service"]),verr,ierr,lerr,max(err0,err1),loss0.real))
    write_csv("services.csv","feeder original_id original_bus phase snapshot_kW snapshot_kvar",service)
    write_csv("branches.csv","feeder from_bus to_bus linecode length_m original_sections",lines)
    write_csv("verification.csv","feeder test full_nodes compact_nodes services max_err_V max_err_A loss_err_VA max_power_residual_VA real_loss_W",checks)
    print("Verified",len(files),"source files and",len(checks),"network comparisons.")
