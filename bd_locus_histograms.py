#!/usr/bin/env python3
"""Read-only histogram diagnostics for the frozen monotonic F444W locus."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess
import traceback
import zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MU, FLOOR, A = 0.16607161045074453, 0.00693577857417356, 0.0010111293155836579
EXPECTED = {"controls_primary.csv":"bba0072b013c01b8d1fed6ad124b911f6708a2529de40d9d75c77ad9fa5cdc78",
"candidates_primary_479_NO_CUT.csv":"1c69986689c9386a849600f756304ff2218211a08f12a4e554b4a8921e163eb5",
"monotonic_locus.csv":"1fe9fd5846e9276ddd3e28a405a0a4e6c97ffc121098ec5377015030ed58f8fd",
"summary.json":"82e565c3c9d9e5473bf95379aa567c01bafd2863d52f6135c04383f58059f699"}
LABEL_HASH = "baf15c77ad19464b0f224889d9e638a2e9c930cedf90d37b99b50eb13a1fa309"
CLASSES = {"point_like":310,"uncertain":153,"extended":16}
COLORS = {"point_like":"#287bb5","uncertain":"#e49b36","extended":"#c94c55"}

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def sigma(m):
    return np.hypot(FLOOR,A*10**(.4*(np.asarray(m)-25)))

def boundary(m):
    return MU+3*sigma(m)

def flags(s):
    v=s.astype(str).str.strip().str.lower().map({"true":True,"false":False,"1":True,"0":False,"1.0":True,"0.0":False})
    if v.isna().any(): raise ValueError("Unrecognized boolean flag")
    return v.to_numpy(dtype=bool)

def measures(d, grid, support):
    m=pd.to_numeric(d.mag_auto,errors="coerce").to_numpy(float)
    y=pd.to_numeric(d.fwhm_arcsec,errors="coerce").to_numpy(float)
    valid=np.isfinite(m)&np.isfinite(y)&(y>0)
    supported=valid&(np.interp(m,grid,support.astype(int),left=0,right=0)>=1-1e-12)
    return m,y,valid,supported

def labels(d, key, col):
    ids=d[key].astype("string").str.strip()
    v=d[col].astype("string").str.strip().str.lower().str.replace(r"[- ]+","_",regex=True)
    if len(d)!=479 or ids.isna().any() or not ids.str.fullmatch(r"[0-9]+").fillna(False).all() or ids.nunique()!=479 or v.value_counts().to_dict()!=CLASSES:
        raise ValueError("Unexpected protected candidate IDs or label counts")
    return dict(zip(ids,v))

def fingerprint(mapping):
    return hashlib.sha256("".join(i+"\t"+v+"\n" for i,v in sorted(mapping.items())).encode()).hexdigest()

def hist(ax, values, edges, label=None, color="#287bb5", density=False):
    # Explicit overflow counts: visual zoom never changes statistics.
    v=np.asarray(values); inside=v[(v>=edges[0])&(v<=edges[-1])]
    lo=int((v<edges[0]).sum()); hi=int((v>edges[-1]).sum())
    counts,_=np.histogram(v,bins=edges)
    h=counts/(len(v)*np.diff(edges)) if density and len(v) else counts
    ax.stairs(h,edges,color=color,linewidth=1.6,label=label)
    return {"n":len(v),"below_display":lo,"above_display":hi}

def stats(v):
    v=np.asarray(v)
    return {"n":len(v),"median":float(np.median(v)) if len(v) else None,
            "min":float(v.min()) if len(v) else None,"max":float(v.max()) if len(v) else None}

def main(a):
    out=a.out;out.mkdir(parents=True,exist_ok=False)
    report={"status":"failed","gate":"HOLD","refitting_performed":False,"warnings":[]}
    try:
        paths=[a.source/"controls_primary.csv",a.source/"candidates_primary_479_NO_CUT.csv",a.locus_run/"monotonic_locus.csv",a.locus_run/"summary.json"]
        report["sha256"]={p.name:sha(p) for p in paths}
        if report["sha256"]!=EXPECTED: raise ValueError("Frozen input hash mismatch; inspect before plotting")
        s=json.loads(paths[3].read_text())
        if (s["median"],s["sigma_floor"],s["noise_at_mag25"])!=(MU,FLOOR,A): raise ValueError("Frozen coefficients differ")
        t=pd.read_csv(paths[2]).sort_values("mag_auto"); grid=t.mag_auto.to_numpy(float); support=flags(t.supported)
        if not np.all(np.diff(grid)>0) or not np.allclose(t.upper_arcsec,boundary(grid),rtol=0,atol=1e-12): raise ValueError("Grid disagrees with frozen boundary")
        c=pd.read_csv(paths[0]); d=pd.read_csv(paths[1],dtype={"v13_id":str}); master=pd.read_csv(a.master,dtype={"ID":str})
        report["sha256"]["master"]=sha(a.master)
        label=labels(master,"ID","visual_label")
        if fingerprint(label)!=LABEL_HASH: raise ValueError("Master labels do not match archived ID/label fingerprint")
        if labels(d,"v13_id","comparison_visual_label")!=label: raise ValueError("Morphology labels disagree with master")
        primary=flags(c.fit_primary)
        m,y,valid,use=measures(c,grid,support)
        if int(primary.sum())!=658 or int((primary&valid).sum())!=656: raise ValueError("Primary reference count differs from frozen report")
        r=primary&use
        dm,dy,dvalid,duse=measures(d,grid,support); classes=d.v13_id.map(label).to_numpy()
        if int(dvalid.sum())!=409: report["warnings"].append("Live finite candidate count differs from 409 in frozen server summary")
        z=(y[r]-MU)/sigma(m[r]); delta=dy[duse]-boundary(dm[duse])
        report.update(reference_primary=int(primary.sum()),reference_valid=int((primary&valid).sum()),reference_supported=int(r.sum()),candidate_valid=int(dvalid.sum()),candidate_supported=int(duse.sum()),reference_z=stats(z),reference_pass=int((z<=3).sum()),label_fingerprint_verified=True)
        report["reference_pass_fraction"]=float(np.mean(z<=3)) if len(z) else None
        report["reference_scope"]="In-sample primary proxy stars; not out-of-fold completeness"
        fig=plt.figure(figsize=(13,11),layout="constrained")
        gs=fig.add_gridspec(3,3)
        bins=[(19,23),(23,25),(25,27)]
        edges=np.linspace(.10,.32,45); report["magnitude_bins"]=[]
        for j,(lo,hi) in enumerate(bins):
            ax=fig.add_subplot(gs[0,j]); k=r&(m>=lo)&(m<hi)
            h=hist(ax,y[k],edges); h.update(mag_min=lo,mag_max=hi);report["magnitude_bins"].append(h)
            ax.axvline(MU,color="#087a50",ls=":",label="Locus median")
            if k.any():
                limits=boundary(m[k]);ax.axvspan(limits.min(),limits.max(),color="#087a50",alpha=.20,label="Boundary range");ax.axvline(np.median(limits),color="#087a50",label="Median boundary")
            ax.set(xlabel="FWHM (arcsec)",ylabel="Number of proxy stars",title=f"({chr(97+j)}) {lo} <= MAG_AUTO < {hi}",xlim=(edges[0],edges[-1]))
            ax.text(.98,.96,f"N={h['n']}; outside display={h['below_display']+h['above_display']}",transform=ax.transAxes,ha="right",va="top",fontsize=8)
            if j==0: ax.legend(fontsize=8,loc="upper left",bbox_to_anchor=(0,.83))
        ax=fig.add_subplot(gs[1,:]); ze=np.linspace(-6,12,73)
        h=hist(ax,z,ze,label="Primary proxy stars (in-sample)",density=True);report["z_display"]=h
        x=np.linspace(-6,12,500);ax.plot(x,np.exp(-x*x/2)/np.sqrt(2*np.pi),color="0.35",ls="--",label="Standard Gaussian reference")
        ax.axvline(3,color="#087a50",label="Frozen upper cut (+3 robust scales)")
        ax.set(xlabel="(FWHM - locus median) / robust scale",ylabel="Probability density",title="(d) Standardized residuals (supported primary reference stars)",xlim=(-6,12))
        ax.legend();ax.text(.99,.96,f"N={len(z)}; outside display={h['below_display']+h['above_display']}",transform=ax.transAxes,ha="right",va="top",fontsize=9)
        ax=fig.add_subplot(gs[2,:]);de=np.linspace(-.15,.30,91);report["candidate_classes"]={}
        for group in CLASSES:
            k=duse&(classes==group); v=dy[k]-boundary(dm[k]);h=hist(ax,v,de,label=f"{group.replace('_',' ')} (N={len(v)})",color=COLORS[group])
            h.update(stats(v));h.update(pass_all_supported=int((v<=0).sum()),pass_mag_lt27=int((k&(dm<27)&(dy<=boundary(dm))).sum()),invalid=int((~dvalid&(classes==group)).sum()),unsupported=int((dvalid&~duse&(classes==group)).sum()))
            report["candidate_classes"][group]=h
        ax.axvline(0,color="#087a50",label="Frozen upper cut");ax.set(xlabel="FWHM - T(MAG_AUTO) (arcsec)",ylabel="Number of candidates",title="(e) Original visual classes relative to the frozen boundary",xlim=(-.15,.30))
        ax.legend();ax.text(.99,.96,"Outside display: "+", ".join(f"{g} {h['below_display']+h['above_display']}" for g,h in report["candidate_classes"].items()),transform=ax.transAxes,ha="right",va="top",fontsize=8)
        fig.savefig(out/"stellar_locus_histograms.png",dpi=300);fig.savefig(out/"stellar_locus_histograms.pdf");plt.close(fig)
        # Full-range tail diagnostic, without removing any valid supported measurement.
        fig,axes=plt.subplots(2,1,figsize=(10,7),layout="constrained")
        for ax,v,cut,name in [(axes[0],z,3,"Standardized residual (reference stars)"),(axes[1],delta,0,"FWHM - T(m) (arcsec; candidates)")]:
            ax.hist(v,bins=80,color="#287bb5");ax.axvline(cut,color="#087a50");ax.set_yscale("log");ax.set(xlabel=name,ylabel="Number of sources")
        fig.savefig(out/"stellar_locus_full_tails.png",dpi=300);plt.close(fig)
        oof=a.locus_run/"stellar_oof.csv"
        report["oof"]={"exists":oof.is_file(),"status":"pending schema verification; no refit or reuse of older residuals"}
        if oof.is_file():
            report["oof"].update(sha256=sha(oof),columns=pd.read_csv(oof,nrows=0).columns.tolist(),rows=len(pd.read_csv(oof)))
        report["archived_cv"]={"supported":s["cv_supported"],"retained":s["cv_retained"]}
        report["status"]="diagnostics_complete"
    except Exception:
        (out/"error.txt").write_text(traceback.format_exc())
    finally:
        try:report["code_commit"]=subprocess.check_output(["git","-C",str(Path(__file__).resolve().parent),"rev-parse","HEAD"],text=True).strip()
        except Exception:report["code_commit"]="unknown"
        (out/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
        with zipfile.ZipFile(out/"review_locus_histograms.zip","w",zipfile.ZIP_DEFLATED) as f:
            for p in sorted(out.iterdir()):
                if p.suffix in (".json",".png",".pdf",".txt"):f.write(p,p.name)
        print(json.dumps(report,indent=2));print(out/"review_locus_histograms.zip")
    return int(report["status"]!="diagnostics_complete")

def self_test():
    assert np.isclose(boundary(25),0.18709787,atol=1e-6)
    m=np.array([19.,20.,21.,22.,23.,24.,np.nan])
    d=pd.DataFrame({"mag_auto":m,"fwhm_arcsec":[.16,.17,.18,.19,.2,.21,.2]})
    _,_,valid,use=measures(d,np.array([20.,21.,22.,23.]),np.array([True,True,False,True]))
    assert valid.sum()==6 and use.tolist()==[False,True,True,False,True,False,False]
    assert flags(pd.Series(["True","0",1])).tolist()==[True,False,True]
    assert np.allclose((boundary(m[:6])-MU)/sigma(m[:6]),3)
    fig,ax=plt.subplots();assert hist(ax,[-2,0,1,3],np.array([0,1,2]))=={"n":4,"below_display":1,"above_display":1};plt.close(fig)
    print("Frozen-locus histogram self-test passed")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path);p.add_argument("--locus-run",type=Path);p.add_argument("--master",type=Path);p.add_argument("--out",type=Path);p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    if a.self_test:self_test()
    elif all((a.source,a.locus_run,a.master,a.out)):raise SystemExit(main(a))
    else:p.error("Provide --source, --locus-run, --master and --out")
