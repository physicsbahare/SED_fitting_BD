#!/usr/bin/env python3
"""SED06f: evolutionary compatibility review for verified absolute-scale fits.
Discrete nearby evolutionary points, not interpolated/posterior estimates.
No atmospheric grid rerun, no classification or photometric approval.
"""
import argparse, json, math, re, subprocess, traceback, zipfile, tempfile
from pathlib import Path
from urllib.parse import quote
import numpy as np
import pandas as pd
import requests
from astropy.constants import G,M_jup,R_jup,M_sun,R_sun,L_sun,sigma_sb
import bd_sed04c_repair_v3 as u
ROOT="https://github.com/suarezgenaro/seda.git"
HASH="bee264e1783c31b1a43c0dba13b99a8b95e59f15293915ed21bf7482a41702cb"
GJ=G.value*M_jup.value/R_jup.value**2
COLS=["mass","age","logL","Teff","logg","radius"]
def say(*x):print(*x,flush=True)
def report(a,info):
    u.dump(a.out/"summary.json",info)
    p=a.out/"review_sed06f_evolution.zip";tmp=p.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
        for f in sorted(a.out.iterdir()):
            if f.is_file() and f.suffix in (".csv",".json",".txt") and f.name!="run.log":z.write(f,f.name)
    tmp.replace(p)
def atmosphere(row):
    name=Path(row.path).name;fam=row.best_family
    if fam in ("Flame_Skimmer","Elf_Owl"):
        m=re.search(r"teff_([0-9.]+)_grav_([0-9.]+)_mh_([+-]?[0-9.]+)_co_([0-9.]+?)(?:_|\.nc)",name,re.I)
        if m is None:raise ValueError("Unrecognized Sonora filename")
        T,g,mh,co=map(float,m.groups())
        if T!=row.teff_K or g<=0:raise ValueError("Invalid atmosphere parameters")
        k=re.search(r"logkzz_([+-]?[0-9.]+)",name)
        chem="deq" if fam=="Elf_Owl" or (k is not None and float(k[1])!=0.) else "eq"
        # Elf Owl has no matched evolutionary grid here; Flame Skimmer is an
        # explicitly separate composition-matched proxy, never self-consistent.
        if mh not in (-1.,-.5,0.,.5,1.,1.5,2.) or co not in (.5,1.,1.5,2.5):
            return g,mh,co,chem,None,"NO_MATCHED_COMPOSITION"
        filename=f"{chem}_mh{mh:+.1f}_co{co:.1f}.txt"
        return g,mh,co,chem,"Sonora_Flame_Skimmer/"+filename,"SAME_GRID" if fam=="Flame_Skimmer" else "FLAME_SKIMMER_PROXY_FOR_ELF_OWL"
    if fam in ("ATMO2020_CEQ","ATMO2020_NEQ_weak","ATMO2020_NEQ_strong"):
        m=re.search(r"spec_t([0-9.]+)_lg([0-9.]+)_",name,re.I)
        if m is None or float(m[1])!=row.teff_K:raise ValueError("Invalid ATMO filename")
        chem=fam.removeprefix("ATMO2020_")
        return 10**float(m[2])/100,0.,np.nan,chem,"ATMO2020/ATMO_"+chem+"_mass.txt","SAME_GRID"
    raise ValueError("Unexpected verified family "+fam)
def rev(a):
    p=a.out/"source_revision.json"
    if p.exists():
        r=u.readj(p)
        if r["repository"]!=ROOT or not re.fullmatch("[0-9a-f]{40}",r["commit"]):raise ValueError("Invalid source revision")
        return r["commit"]
    commit="c1bc1d2dea7a1ce25d8621725ca3f1b909bf82a6"
    u.dump(p,{"repository":ROOT,"commit":commit});return commit
def get(a,commit,key):
    p=a.assets/"sed06f_evolution"/commit/key
    p.parent.mkdir(parents=True,exist_ok=True)
    rec=p.with_suffix(p.suffix+".json")
    url="https://raw.githubusercontent.com/suarezgenaro/seda/"+commit+"/seda/evolution_aux/"+quote(key,safe="/")
    if p.exists() and rec.exists():
        v=u.readj(rec);u.verify(p,v["sha256"])
        if v["url"]!=url:raise ValueError("Cached URL changed")
    elif p.exists() or rec.exists():raise ValueError("Incomplete cached receipt; review manually")
    else:
        tmp=p.with_suffix(p.suffix+".tmp")
        with requests.get(url,stream=True,timeout=(15,60)) as r:
            r.raise_for_status();n=0
            with tmp.open("wb") as f:
                for b in r.iter_content(65536):
                    n+=len(b)
                    if n>20*1024**2:raise ValueError("Table exceeds size limit")
                    f.write(b)
        tmp.replace(p);u.dump(rec,{"url":url,"sha256":u.sha(p),"bytes":p.stat().st_size})
    return p
def table(p,key):
    # Verified actual upstream text headers. ATMO raw tables use solar
    # mass/radius, despite normalized units in SEDA's metadata.
    with p.open() as f:
        h=f.readline().strip();h2=f.readline().strip()
    if key.startswith("Sonora_Flame_Skimmer/"):
        if h.split()!=["Mass/Mjup","Age/Gyr","log(L/Lsun)","Teff","log(g)","Radius/Rjup"]:
            raise ValueError("Unexpected Flame Skimmer header")
        a=np.loadtxt(p,skiprows=1,ndmin=2);t=pd.DataFrame(a,columns=COLS)
    elif key.startswith("ATMO2020/"):
        if not all(s in h2 for s in ["M/Msun","Gyr","R/Rsun","log(g[cm/s^2])"]):raise ValueError("Unexpected ATMO raw units")
        t=pd.DataFrame(np.loadtxt(p,comments="#",ndmin=2),columns=["mass","age","Teff","logL","radius","logg"])
        t["mass"]*=M_sun.value/M_jup.value;t["radius"]*=R_sun.value/R_jup.value
    else:raise ValueError("Unknown evolution model")
    if not len(t) or not np.isfinite(t.to_numpy(float)).all() or (t[["mass","age","Teff","radius"]]<=0).to_numpy().any():raise ValueError("Invalid evolution table")
    t["gravity_check_dex"]=t.logg-np.log10(100*GJ*t.mass/t.radius**2)
    t["luminosity_check_dex"]=t.logL-np.log10(4*np.pi*(t.radius*R_jup.value)**2*sigma_sb.value*t.Teff**4/L_sun.value)
    t["identity_ok"]=t.gravity_check_dex.abs().le(.05)&t.luminosity_check_dex.abs().le(.10)
    if t.identity_ok.mean()<.95:raise ValueError("Evolution table units or physical identity mismatch")
    return t
def run(a):
    p=a.bd/"results/sed06e_scale_v1/absolute_scale_family_pilot.csv";u.verify(p,HASH);q=pd.read_csv(p)
    if len(q)!=78 or q.is_global_best.sum()!=9 or q.candidate_id.nunique()!=6:raise ValueError("Unexpected scale input")
    q=q[q.status.eq("SCALE_VERIFIED")].copy()
    if len(q)!=49:raise ValueError("Missing verified scales")
    rows=[];matches=[];receipts={};cache={}
    for i,r in enumerate(q.itertuples(index=False),1):
        g,mh,co,chem,key,role=atmosphere(r)
        lg=math.log10(g*100)
        rec=dict(candidate_id=r.candidate_id,scenario=r.scenario,family=r.family,subfamily=r.subfamily,
          best_family=r.best_family,grid_row=r.grid_row,is_global_best=r.is_global_best,teff_K=r.teff_K,
          logg_cgs=lg,metallicity=mh,co_relative=co,chemistry=chem,evolution_role=role,table=key,
          delta_chi2_global=r.delta_chi2_global,distance_pc_per_Rjup=r.distance_pc_per_Rjup,
          mass_Mjup_at_1Rjup=g/GJ,vtan_relative_kms_per_Rjup=r.vtan_relative_kms_per_Rjup)
        try:
            if key is None:raise ValueError("No compatible composition grid")
            if key not in cache:
                try:
                    commit=rev(a);p=get(a,commit,key);t=table(p,key)
                    cache[key]=(t,None)
                    receipts[key]={"sha256":u.sha(p),"commit":commit,"rows":len(t),"physical_identity_pass":int(t.identity_ok.sum())}
                except Exception as exc:cache[key]=(None,type(exc).__name__+": "+str(exc))
            t,error=cache[key]
            if error:raise ValueError(error)
            t=t[t.identity_ok & t.age.le(13.8)].copy()
            t["delta_T_K"]=t.Teff-r.teff_K;t["delta_logg"]=t.logg-lg
            # Near-grid samples only: tolerances are declared sensitivity
            # windows, not measurement errors or posterior confidence levels.
            for label,dt,dg in [("narrow",25.,.125),("wide",50.,.25)]:
                h=t[t.delta_T_K.abs().le(dt)&t.delta_logg.abs().le(dg)].copy()
                if not len(h):
                    rows.append(dict(rec,window=label,status="NO_NEARBY_TRACK_SAMPLE",n_matches=0));continue
                h["distance_pc"]=h.radius*r.distance_pc_per_Rjup
                h["vtan_relative_kms"]=h.radius*r.vtan_relative_kms_per_Rjup
                h["candidate_id"]=r.candidate_id;h["scenario"]=r.scenario;h["family"]=r.family;h["subfamily"]=r.subfamily;h["grid_row"]=r.grid_row;h["window"]=label;h["evolution_role"]=role
                matches.append(h)
                out=dict(rec,window=label,status="NEARBY_TRACK_SAMPLES",n_matches=len(h),n_age_ge_1Myr=int(h.age.ge(.001).sum()),n_age_ge_100Myr=int(h.age.ge(.1).sum()))
                for k in ["mass","age","radius","distance_pc","vtan_relative_kms"]:
                    out[k+"_min"]=float(h[k].min());out[k+"_max"]=float(h[k].max())
                rows.append(out)
        except Exception as exc:rows.append(dict(rec,window="not_evaluated",status="TABLE_REVIEW",reason=str(exc),n_matches=0))
        say("EVOLUTION",i,len(q),r.best_family,rows[-1]["status"])
        u.dump(a.out/"progress.json",{"completed":i,"planned":len(q)})
        u.csv(a.out/"evolution_compatibility.csv",pd.DataFrame(rows))
        u.dump(a.out/"table_receipts.json",receipts)
    t=pd.DataFrame(rows);u.csv(a.out/"evolution_global_best.csv",t[t.is_global_best])
    if matches:u.csv(a.out/"evolution_nearby_points.csv",pd.concat(matches,ignore_index=True))
    if not receipts:raise RuntimeError("No evolutionary tables validated; see evolution_compatibility.csv")
    return {"verified_scale_rows":len(q),"tables_loaded":len(receipts),"status_counts":t.status.value_counts().to_dict(),"global_best_rows":int(q.is_global_best.sum()),"note":"Discrete local track windows only; proxy marked; no age prior or final mass/radius; no extrapolation. Original atmospheric fits unchanged."}
def selftest():
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/"test.txt"
        mass=10.;rad=1.;T=500.
        lg=np.log10(100*GJ*mass/rad**2)
        logL=np.log10(4*np.pi*(rad*R_jup.value)**2*sigma_sb.value*T**4/L_sun.value)
        p.write_text("Mass/Mjup Age/Gyr log(L/Lsun) Teff log(g) Radius/Rjup\n"+f"{mass} 1 {logL} {T} {lg} {rad}\n")
        assert bool(table(p,"Sonora_Flame_Skimmer/test.txt").identity_ok.iloc[0])
        with p.open("a") as f:f.write(f"{mass} 2 {logL} {T} {lg} {rad}\n")
        assert len(table(p,"Sonora_Flame_Skimmer/test.txt"))==2
        atmo=Path(d)/"atmo.txt"
        atmo.write_text("# synthetic test\n# M/Msun Gyr Teff logL R/Rsun log(g[cm/s^2])\n"+f"{mass*M_jup.value/M_sun.value} 1 {T} {logL} {rad*R_jup.value/R_sun.value} {lg}\n")
        assert bool(table(atmo,"ATMO2020/test.txt").identity_ok.iloc[0])
    say("PASS evolutionary table physical identities and scalar positivity check")
def main():
    p=argparse.ArgumentParser();p.add_argument("--bd",type=Path);p.add_argument("--assets",type=Path);p.add_argument("--self-test",action="store_true");a=p.parse_args()
    selftest()
    if a.self_test:return
    if not a.bd or not a.assets:p.error("--bd and --assets required")
    a.out=a.bd/"results/sed06f_evolution_v2";a.out.mkdir(parents=True,exist_ok=True)
    info={"stage":"SED06f","status":"RUNNING"};report(a,info)
    try:
        prov={"code_sha":u.sha(Path(__file__)),"scale_sha":HASH,"source":ROOT,"windows_K_dex":[[25,.125],[50,.25]],"age_max_Gyr":13.8}
        pp=a.out/"provenance.json"
        if pp.exists() and u.readj(pp)!=prov:raise ValueError("Provenance changed")
        u.dump(pp,prov)
        info.update(status="COMPLETE_WITH_REVIEW",result=run(a))
    except Exception as e:
        info.update(status="FAILED",error=type(e).__name__+": "+str(e));(a.out/"error.txt").write_text(traceback.format_exc(),encoding="utf-8");traceback.print_exc()
    finally:report(a,info);say(json.dumps(info,indent=2))
    if info["status"]=="FAILED":raise SystemExit(1)
if __name__=="__main__":main()
