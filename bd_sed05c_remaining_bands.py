#!/usr/bin/env python3
"""Extend reviewed model grids only to missing CAL bands and MIRI F770W.
Use original spectra and existing normalization; never replace old band fluxes.
Missing spectral coverage is explicit, never extrapolated or replaced with zero.
"""
import argparse, json, os, traceback, zipfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import bd_sed04c_repair_v3 as u
import bd_sed04b_extra_bands as ext
import bd_sed03a_grid as base
import bd_sed02_assets as assets
import bd_sed05b_multiband_review as audit
from astropy.io.votable import parse

OLD=list(u.OLD)
NEW_NIR={
 "F070W":("216457510/1/1762454197210",.705),
 "F300M":("216457525/1/1762454210508",2.996),
 "F335M":("216457528/1/1762454213710",3.362),
 "F360M":("216457530/1/1762454215820",3.623),
 "F430M":("216457533/1/1762454219039",4.281),
 "F460M":("216457535/1/1762454221175",4.630),
 "F480M":("216457538/1/1762454224496",4.817)}
MIRI_URL="https://svo2.cab.inta-csic.es/theory/fps/fps.php?ID=JWST%2FMIRI.F770W"
MANIFEST_SHA="af980435ffa621c45dc25f6e5be3316877c256fc4c5e89f016b50eddf47b32aa"
N_TOTAL=1311755
def say(*x):print(*x,flush=True)
def report(a,info):
    u.dump(a.out/"summary.json",info)
    z=a.out/"review_sed05c_bands.zip";tmp=z.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as f:
        for p in sorted(a.out.iterdir()):
            if p.is_file() and p.suffix in (".csv",".json",".txt") and p.name!="run.log":f.write(p,p.name)
    tmp.replace(z)

def filters(a):
    # Read the same original filters as the successful earlier integration.
    original=ext.unique_dir(a.results,"sed02*","filters.json",base.FILTER_SHA)
    F=base.load_filters(u.readj(original/"filters.json"))
    ledger=[];meta={}
    for b,(part,pivot) in NEW_NIR.items():
        url="https://jwst-docs.stsci.edu/files/216457506/"+part+"/"+b+"_mean_system_throughput.txt"
        p=assets.get(url,a.assets/"sed05c_nircam_v7"/(b+".txt"),ledger)
        rec=assets.filter_info(p,pivot);w,t=np.loadtxt(p,skiprows=1).T
        F[b]=(w,t,float(base.TRAP(t/w,w)));meta[b]={**rec,"url":url}
    # SVO profile has the same published MIRI pivot as STScI. Require explicit
    # photon-counting detector metadata before adopting the integration convention.
    try:
        p=assets.get(MIRI_URL,a.assets/"sed05c_miri"/"F770W.xml",ledger,limit=10*1024**2)
        v=parse(p,verify="warn")
        tab=v.get_first_table();t0=tab.to_table(use_names_over_ids=True)
        pars={}
        for holder in [v,*v.resources,tab]:
            for par in getattr(holder,"params",[]):pars[str(par.name)]=str(par.value)
        u.dump(a.out/"miri_profile_metadata.json",pars)
        if pars.get("filterID")!="JWST/MIRI.F770W" or pars.get("DetectorType") not in ("1","1.0"):
            raise ValueError("MIRI ID or photon-counting convention not verified")
        from astropy import units as au
        wc=t0["Wavelength"];tc=t0["Transmission"]
        if wc.unit is None:raise ValueError("Missing wavelength unit")
        w=(np.asarray(wc,float)*wc.unit).to_value(au.um);t=np.asarray(tc,float)
        if len(w)<50 or not np.isfinite(w+t).all() or (np.diff(w)<=0).any() or (w<=0).any() or (t<0).any() or t.max()<=0:raise ValueError("Invalid MIRI response")
        den=float(base.TRAP(t/w,w));pivot=float(np.sqrt(base.TRAP(t*w,w)/den))
        if abs(pivot-7.639)>.025:raise ValueError("Unexpected MIRI pivot")
        F["F770W"]=(w,t,den);meta["F770W"]={"path":str(p),"sha256":u.sha(p),"url":MIRI_URL,"pivot_um":pivot,"response":"SVO photon-counting profile"}
    except Exception as e:
        # MIRI availability must not prevent the seven verified NIRCam filters.
        u.dump(a.out/"miri_blocker.json",{"status":"UNAVAILABLE","error":type(e).__name__+": "+str(e)})
        say("MIRI REVIEW",str(e))
    u.dump(a.out/"new_filter_metadata.json",meta)
    return F,meta

def init_worker(F,new):
    ext.NEW=tuple(new);ext.local_init(F)

def local_task(r):
    return ext.local_one(r)

def stored_spectra(t,lib,F,new,igm):
    rows=[]
    for path,g in t.groupby("path",sort=False):
        p=Path(path)
        if lib=="cigale":
            rec=u.readj(p.with_suffix(".json"))
            u.verify(p,rec["sha256"])
            field="fnu_W_Hz"
        else:
            h=g["spectrum_sha"].dropna().unique()
            if len(h)!=1:raise ValueError("Missing or inconsistent Morley spectrum hash")
            u.verify(p,h[0]);field="flux_nu_cgs"
        with np.load(p,allow_pickle=False) as z:
            w=np.asarray(z["wavelength_um"],float);f=np.asarray(z[field],float)
        if not np.isfinite(w+f).all() or np.any(np.diff(w)<=0) or (f<0).any() or f.max()<=0:
            raise ValueError("Invalid saved spectrum "+str(p))
        f=f/f.max()
        for i,r in g.iterrows():
            rr={"grid_row":int(r.grid_row),"status":"OK"}
            try:
                red=float(r.redshift) if lib=="cigale" else 0.
                vals=u.bands(w,f,{b:F[b] for b in OLD+list(new)},red,igm if lib=="cigale" else None)
                if not np.allclose([vals[b] for b in OLD],r[OLD].to_numpy(float),atol=2e-8,rtol=2e-5):raise ValueError("Old color reconstruction mismatch")
                for b in new:
                    rr[b]=vals[b];rr["coverage_"+b]=vals["coverage_"+b]
                if any(not np.isfinite(rr[b]) for b in new):rr["status"]="PARTIAL_BAND_COVERAGE"
            except Exception as exc:
                rr.update(status="ERROR",reason=type(exc).__name__+": "+str(exc)[:250])
            rows.append(rr)
    return pd.DataFrame(rows)

def input_shard(a,r,roots):
    if Path(r.file).name!=r.file:raise ValueError("Unsafe manifest name")
    p=roots[r.library]/r.file
    u.verify(p,r.sha256);t=pd.read_csv(p)
    if len(t)!=r.rows or not t.status.eq("OK").all():raise ValueError("Reviewed input shard mismatch")
    # Preserve row identity even for libraries with no original grid_row field.
    if r.library!="existing":t["grid_row"]=np.arange(len(t),dtype=np.int64)
    if t.grid_row.duplicated().any():raise ValueError("Duplicate row identity")
    return p,t

def run(a):
    F,meta=filters(a);new=list(meta)
    manifest_path=a.results/"sed04d_fit_v1"/"input_grid_manifest.csv"
    u.verify(manifest_path,MANIFEST_SHA);manifest=pd.read_csv(manifest_path)
    if int(manifest.rows.sum())!=N_TOTAL or manifest.duplicated(["library","file"]).any():raise ValueError("Manifest membership mismatch")
    roots={"existing":a.results/"sed04b_pm212_v1"/"parts","cigale":a.results/"sed04c_cigale_v3"/"parts","morley":a.results/"sed04c_morley_v2"}
    prov={"code_sha":u.sha(Path(__file__)),"manifest_sha":MANIFEST_SHA,"integration_helper_sha":u.sha(Path(ext.__file__)),"stored_helper_sha":u.sha(Path(u.__file__)),"old_filters_sha":base.FILTER_SHA,"new_filter_hashes":{b:m["sha256"] for b,m in meta.items()},"bands":new}
    p=a.out/"provenance.json"
    if p.exists() and u.readj(p)!=prov:raise ValueError("Provenance changed; use a new output directory, not an old checkpoint")
    u.dump(p,prov)
    igm,rev=base.prepare_igm(a.assets/"igm_inoue14",[])
    if rev!="5c0792342ed556f0a3a2dcb5b90650261f94d5b3":raise ValueError("IGM revision mismatch")
    ext.NEW=tuple(new)
    part=a.out/"parts";part.mkdir(exist_ok=True)
    counts=[];unresolved=[];out_manifest=[];done=0
    total=int(manifest.rows.sum())
    # Process a shard at a time rather than loading the complete model grid.
    with ProcessPoolExecutor(max_workers=a.jobs,initializer=init_worker,initargs=(F,new)) as pool:
        for r in manifest.itertuples(index=False):
            source,t=input_shard(a,r,roots)
            sig={"input_sha":r.sha256,"input_rows":len(t),"new_filters":prov["new_filter_hashes"],"library":r.library}
            dest=part/(r.library+"__"+r.file.replace(".csv.gz","").replace(".csv","")+".csv.gz")
            def compute():
                if r.library=="existing":
                    if t.redshift.notna().all():
                        parts=[ext.ext_one(h,F,igm) for _,h in t.groupby("path",sort=False)]
                        q=pd.concat(parts,ignore_index=True)
                    elif t.redshift.isna().all():
                        q=pd.DataFrame(list(pool.map(local_task,t.to_dict("records"),chunksize=16)))
                    else:raise ValueError("Unexpected mixed legacy shard")
                else:q=stored_spectra(t,r.library,F,new,igm)
                if len(q)!=len(t) or q.grid_row.duplicated().any() or set(q.grid_row)!=set(t.grid_row):raise ValueError("Extension row identity mismatch")
                # Keep only new photometry and coverage with stable keys.
                q=t[["grid_row","family","source_class"]].merge(q,on="grid_row",validate="one_to_one")
                for b in new:
                    if b not in q:q[b]=np.nan
                    if "coverage_"+b not in q:q["coverage_"+b]=np.nan
                return q
            q=u.checkpoint(dest,sig,compute)
            if len(q)!=len(t) or set(q.grid_row)!=set(t.grid_row):raise ValueError("Checkpoint membership mismatch")
            out_manifest.append({"library":r.library,"input_file":r.file,"input_sha":r.sha256,"extension_file":dest.name,"sha256":u.sha(dest),"rows":len(q)})
            for (family,cl),h in q.groupby(["family","source_class"]):
                for b in new:
                    x=pd.to_numeric(h[b],errors="coerce")
                    counts.append(dict(library=r.library,family=family,source_class=cl,band=b,n_rows=len(h),valid=int((np.isfinite(x)&(x>=0)).sum()),missing=int((~np.isfinite(x)).sum()),error_rows=int(h.status.eq("ERROR").sum())))
            if r.library=="existing":
                for h in t[t.family.str.startswith("ATMO2020pp")].itertuples():
                    if audit.axes_for(h.family,Path(h.path).name)[1] is None:
                        unresolved.append({"family":h.family,"path":h.path,"grid_row":int(h.grid_row),"teff_K":h.teff_K})
            done+=len(q)
            u.dump(a.out/"progress.json",{"processed_grid_rows":done,"planned_grid_rows":total,"last_shard":r.file})
            say("EXTEND",done,total,r.library,r.file)
            if len(out_manifest)%25==0:report(a,{"stage":"SED05c","status":"RUNNING","processed_grid_rows":done,"planned_grid_rows":total})
    c=pd.DataFrame(counts).groupby(["library","family","source_class","band"],as_index=False)[["n_rows","valid","missing","error_rows"]].sum()
    u.csv(a.out/"extension_coverage.csv",c)
    u.csv(a.out/"extension_manifest.csv",pd.DataFrame(out_manifest))
    u.csv(a.out/"unresolved_atmo_files.csv",pd.DataFrame(unresolved,columns=["family","path","grid_row","teff_K"]))
    b=c.groupby("band")[["n_rows","valid","missing","error_rows"]].sum().reset_index()
    u.csv(a.out/"band_coverage.csv",b)
    if done!=total or not (b.n_rows==total).all():raise ValueError("Incomplete row accounting")
    return {"processed_rows":done,"bands":b.to_dict("records"),"miri_available":"F770W" in new,"unresolved_atmo_files":len(unresolved),"note":"Missing spectral coverage remains explicit. No model class removed and no new flux approved for fitting."}

def main():
    p=argparse.ArgumentParser();p.add_argument("--bd",type=Path,required=True);p.add_argument("--assets",type=Path,required=True);p.add_argument("--jobs",type=int,default=2);a=p.parse_args()
    if not 1<=a.jobs<=4:p.error("--jobs must be 1-4")
    a.results=a.bd/"results";a.out=a.results/"sed05c_bands_v1";a.out.mkdir(parents=True,exist_ok=True)
    info={"stage":"SED05c","status":"RUNNING"};report(a,info)
    try:
        result=run(a);info.update(status="COMPLETE_WITH_REVIEW",result=result)
    except Exception as e:
        info.update(status="FAILED",error=type(e).__name__+": "+str(e));(a.out/"error.txt").write_text(traceback.format_exc(),encoding="utf-8");traceback.print_exc()
    finally:report(a,info);say(json.dumps(info,indent=2))
    if info["status"]=="FAILED":raise SystemExit(1)
if __name__=="__main__":main()
