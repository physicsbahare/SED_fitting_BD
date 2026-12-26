#!/usr/bin/env python3
"""SED05f: optical/NIR catalog sensitivity and full-system MIRI if available.
Keep all candidates and all model rows. Existing JWST grids are read-only.
Older-epoch photometry is REVIEW only; no claim of stationary sources.
"""
import argparse, json, os, traceback, zipfile, importlib.metadata
from pathlib import Path
from urllib.parse import quote
import numpy as np
import pandas as pd
from astropy.io.votable import parse
from astropy import units as au
import bd_sed04c_repair_v3 as u
import bd_sed02_assets as assets
import bd_sed03a_grid as base
import bd_sed03b_repair_screen as screen
import bd_sed04b_extra_bands as ext
import bd_sed05c_remaining_bands as extend
import bd_sed05d_full_jwst_review as last
import bd_sed05e_search_calibration as stat
import bd_sed04a_multiband_predictive as prev

OLD=list(last.OLD)
LEGACY={"HST-F814W":("HST/ACS_WFC.F814W",.804553),
        "UVISTA-Y":("Paranal/VISTA.Y",1.021071),
        "UVISTA-J":("Paranal/VISTA.J",1.252525),
        "UVISTA-H":("Paranal/VISTA.H",1.643275),
        "UVISTA-KS":("Paranal/VISTA.Ks",2.152167)}
CLASSES=set(last.CLASSES)
VARIANT="dust_sensitivity"
BASELINE="nircam_crosscal_supported"
OPTIMISM_SHA="7e3e7c460a32f4e37ba141cf118445c7376ea026b84bfc11af021c1935121d2f"
def say(*x):print(*x,flush=True)
def report(a,info):
    u.dump(a.out/"summary.json",info)
    p=a.out/"review_sed05f_legacy.zip";tmp=p.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
        for f in sorted(a.out.iterdir()):
            if f.is_file() and f.suffix in (".csv",".json",".txt") and f.name!="run.log":z.write(f,f.name)
    tmp.replace(p)
def response(w,t,pivot):
    w=np.asarray(w,float);t=np.asarray(t,float)
    if w.ndim!=1 or w.shape!=t.shape or len(w)<10 or not np.isfinite(w+t).all() or (w<=0).any() or (np.diff(w)<=0).any() or (t<0).any() or t.max()<=0:raise ValueError("Invalid filter response")
    den=float(base.TRAP(t/w,w));pv=float(np.sqrt(base.TRAP(t*w,w)/den))
    if abs(pv/pivot-1)>.025:raise ValueError("Unexpected pivot "+str(pv))
    return (w,t,den),pv
def filters(a):
    original=ext.unique_dir(a.results,"sed02*","filters.json",base.FILTER_SHA)
    F=base.load_filters(u.readj(original/"filters.json"))
    ledger=[];meta={}
    for band,(fid,pivot) in LEGACY.items():
        url="https://svo2.cab.inta-csic.es/theory/fps/fps.php?ID="+quote(fid,safe="")
        p=assets.get(url,a.assets/"sed05f_filters"/(band+".xml"),ledger,limit=10*1024**2)
        v=parse(p,verify="warn");tab=v.get_first_table();t0=tab.to_table(use_names_over_ids=True)
        pars={}
        for holder in [v,*v.resources,tab]:
            for par in getattr(holder,"params",[]):pars[str(par.name)]=str(par.value)
        if pars.get("filterID")!=fid or pars.get("DetectorType") not in ("1","1.0"):raise ValueError("Unverified profile "+fid)
        wc=t0["Wavelength"]
        if wc.unit is None:raise ValueError("Missing wavelength unit "+fid)
        F[band],pv=response((np.asarray(wc,float)*wc.unit).to_value(au.um),np.asarray(t0["Transmission"],float),pivot)
        meta[band]={"filter_id":fid,"path":str(p),"url":url,"sha256":u.sha(p),"pivot_um":pv,"response":"SVO photon counting, full VISTA profile where applicable","metadata":pars}
        say("FILTER",band,pv)
    # Official Pandeia total throughput includes the OTE. Use only existing
    # installed reference data; no automatic package change or large download.
    try:
        ref=os.environ.get("pandeia_refdata")
        if not ref or not Path(ref).is_dir():raise ValueError("pandeia_refdata not configured")
        from pandeia.engine.instrument_factory import InstrumentFactory
        conf={"detector":{"nexp":1,"ngroup":10,"nint":1,"readout_pattern":"fastr1","subarray":"full"},
              "instrument":{"aperture":"imager","filter":"f770w","instrument":"miri","mode":"imaging"}}
        w=np.linspace(4.5,28.8,24301)
        t=np.asarray(InstrumentFactory(config=conf).get_total_eff(w),float)
        if t.shape!=w.shape or not np.isfinite(t).all() or (t<0).any():raise ValueError("Invalid Pandeia response")
        good=np.flatnonzero(t>0)
        if len(good)<10:raise ValueError("Empty Pandeia response")
        # Keep one zero sample on either side; require negligible outer response.
        if good[0]==0 or good[-1]==len(w)-1:raise ValueError("Full throughput support not established")
        w=w[good[0]-1:good[-1]+2];t=t[good[0]-1:good[-1]+2]
        F["F770W"],pv=response(w,t,7.639)
        p=a.assets/"sed05f_filters"/"F770W_full_system.txt";p.parent.mkdir(parents=True,exist_ok=True)
        tmp=p.with_suffix(".tmp");np.savetxt(tmp,np.column_stack([w,t]),header="wavelength_um total_photon_efficiency")
        if p.exists():
            if u.sha(p)!=u.sha(tmp):tmp.unlink();raise ValueError("Existing full system response differs; review separately")
            tmp.unlink()
        else:tmp.replace(p)
        version=importlib.metadata.version("pandeia.engine")
        meta["F770W"]={"path":str(p),"sha256":u.sha(p),"pivot_um":pv,"response":"Pandeia get_total_eff: includes OTE","refdata_path":ref,"pandeia_version":version,"configuration":conf,
                       "source":"https://jwst-docs.stsci.edu/jwst-exposure-time-calculator-overview/jwst-etc-pandeia-engine-tutorial/jwst-etc-instrument-throughputs"}
        say("FILTER F770W full system",pv)
    except Exception as e:
        F.pop("F770W",None);meta.pop("F770W",None)
        u.dump(a.out/"miri_blocker.json",{"error":type(e).__name__+": "+str(e),"note":"No instrument-only fallback. Existing SED05d MIRI sensitivity retained."})
        say("MIRI REMAINS SEPARATE",str(e))
    u.dump(a.out/"new_filter_metadata.json",meta)
    return F,meta
def photometry(a):
    r=a.results
    p=r/"sed05e_search_v1/class_search_optimism.csv";u.verify(p,OPTIMISM_SHA)
    b=pd.read_csv(p)
    if len(b)!=1250 or b.duplicated(["candidate_id","scenario","source_class"]).any():raise ValueError("SED05e context mismatch")
    # Preserve the already computed calibration as a separate NIRCam diagnostic.
    rich=b.sort_values("n_bands",kind="stable").drop_duplicates(["candidate_id","source_class"],keep="last")
    if len(rich)!=212*5:raise ValueError("Missing SED05e hypotheses")
    u.csv(a.out/"nircam_bootstrap_baseline.csv",rich)
    s=ext.unique_dir(r,"sed01_pm212_*","photometry_long_212.csv",screen.PHOT_SHA)
    p=s/"photometry_long_212.csv";u.verify(p,screen.PHOT_SHA);phot=pd.read_csv(p)
    ids=np.sort(phot.candidate_id.unique())
    if len(ids)!=212 or len(phot)!=848 or phot.duplicated(["candidate_id","band"]).any() or set(ids)!=set(u.selected(a).candidate_id):raise ValueError("Frozen sample mismatch")
    p=r/"sed05d_full_jwst_v1/best_by_class_212_all_scenarios.csv";u.verify(p,stat.INPUT_HASH)
    prior=pd.read_csv(p)
    prior=prior[(prior.scenario==BASELINE)&(prior.variant==VARIANT)].copy()
    if len(prior)!=212*5 or prior.duplicated(["candidate_id","source_class"]).any():raise ValueError("Missing baseline fits")
    p=r/"sed05d_full_jwst_v1/review_photometry_185.csv";u.verify(p,stat.PHOT_HASH)
    jw=pd.read_csv(p);jw=jw[jw.crosscal_supported.eq(True)].copy()
    if len(jw)!=151 or (jw.source.eq("CAL").sum()!=99):raise ValueError("JWST review membership mismatch")
    cat=last.read(r/"sed04a_pm212_v1/additional_photometry_review.csv")
    cross=last.read(r/"sed04b_pm212_v1/crosscal_by_source_method.csv")
    good=set(cross.loc[cross.method.eq("SE++_model")&cross.catalog.eq("COSMOS2025")&cross.crosscal_status.eq("CONSISTENT_REVIEW"),"candidate_id"])
    if len(good)!=155:raise ValueError("COSMOS2025 review membership mismatch")
    c=cat[cat.catalog.eq("COSMOS2025")&cat.status.eq("MEASURED_REVIEW")&cat.band.isin(LEGACY)&cat.method.eq("SE++_model")].copy()
    if len(c)!=860 or c.duplicated(["candidate_id","band"]).any():raise ValueError("Legacy photometry inventory mismatch")
    alt=cat[cat.catalog.eq("COSMOS2025")&cat.status.eq("MEASURED_REVIEW")&cat.band.eq("HST-F814W")&cat.method.eq("PSF_corrected_auto")]
    d=c[c.band.eq("HST-F814W")][["candidate_id","flux_njy","error_njy"]].merge(alt[["candidate_id","flux_njy","error_njy"]],on="candidate_id",suffixes=("_model","_auto"),validate="one_to_one")
    if len(d)!=172:raise ValueError("HST method membership mismatch")
    d["method_pull"]=(d.flux_njy_model-d.flux_njy_auto)/np.hypot(d.error_njy_model,d.error_njy_auto)
    c=c.merge(d[["candidate_id","method_pull"]],on="candidate_id",how="left",validate="many_to_one")
    c["common_band_consistent"]=c.candidate_id.isin(good)
    c["method_consistent"]=~c.band.eq("HST-F814W")|c.method_pull.abs().le(3)
    if len(c[c.common_band_consistent&c.method_consistent])!=773:raise ValueError("Legacy crosscal membership mismatch")
    # Earlier HST/VISTA epochs cannot be treated as stationary photometry for
    # movers. The 10/20 mas and previous significance columns are conservative
    # flags, NOT a new motion classification or a veto on the source.
    pmfile=r/"pm212_joint_all_v1/PM212_joint_all.csv";pm=pd.read_csv(pmfile)
    if len(pm)!=212 or set(pm.candidate_id)!=set(ids):raise ValueError("Proper motion membership mismatch")
    zcols=[x for x in ("z","z10","z20") if x in pm]
    if "z20" not in zcols or not set(zcols)&{"z","z10"}:raise ValueError("Missing known PM significance columns")
    mx=pm[zcols].apply(pd.to_numeric,errors="coerce").max(axis=1)
    pm["legacy_epoch_status"]=np.where(mx.ge(3),"MOTION_REVIEW",np.where(mx.notna(),"NO_SIGNIFICANT_MEASURED_MOTION","MOTION_UNCONSTRAINED"))
    c=c.merge(pm[["candidate_id","legacy_epoch_status"]],on="candidate_id",validate="many_to_one")
    c["use_in_legacy_sensitivity"]=c.common_band_consistent&c.method_consistent&c.legacy_epoch_status.ne("MOTION_REVIEW")
    c["catalog_error_njy"]=c.error_njy
    c["error_njy"]=np.hypot(c.error_njy,.05*abs(c.flux_njy))
    c["source"]="COSMOS2025_LEGACY";c["approved_for_fit"]=False
    last.check_flux(c);last.check_flux(jw)
    u.csv(a.out/"legacy_photometry_review.csv",c);u.csv(a.out/"hst_method_comparison.csv",d)
    cov=c.groupby(["band","legacy_epoch_status","use_in_legacy_sensitivity"]).candidate_id.nunique().rename("n_candidates").reset_index()
    u.csv(a.out/"legacy_review_coverage.csv",cov)
    return phot,ids,prior,jw,c,pmfile
def join_grid(a,usable):
    g=last.load_grid(a)
    if not usable:return g
    p=a.out/"extension_manifest.csv";m=pd.read_csv(p)
    old=last.read(a.results/"sed04d_fit_v1/input_grid_manifest.csv")
    j=m.merge(old,left_on=["library","input_file"],right_on=["library","file"],validate="one_to_one",suffixes=("","_old"))
    if len(j)!=len(old) or len(j)!=len(m) or not j.input_sha.eq(j.sha256_old).all() or not j.rows.eq(j.rows_old).all():raise ValueError("Extension/old grid manifest mismatch")
    keys=g.groupby(["library","input_file"],sort=False).indices
    for b in usable:g[b]=np.nan  # replaces only the in-memory F770W, if verified.
    for i,r in enumerate(j.itertuples(index=False),1):
        p=a.out/"parts"/r.extension_file
        if Path(r.extension_file).name!=r.extension_file:raise ValueError("Unsafe shard path")
        u.verify(p,r.sha256)
        x=pd.read_csv(p,usecols=["grid_row"]+usable).set_index("grid_row",verify_integrity=True)
        ix=keys[(r.library,r.input_file)];rows=g.loc[ix,"grid_row"].to_numpy()
        if len(x)!=len(ix) or set(x.index)!=set(rows):raise ValueError("Shard row identity mismatch")
        g.loc[ix,usable]=x.loc[rows,usable].to_numpy(float)
        if i%100==0:say("JOIN",i,len(j))
    if not np.isfinite(g[usable].to_numpy(float)).all() or (g[usable].to_numpy(float)<0).any():raise ValueError("Incomplete accepted bands")
    return g
def fit(a,g,phot,ids,prior,jw,c,usable):
    y=phot.pivot(index="candidate_id",columns="band",values="flux_njy").loc[ids,OLD]
    e=phot.pivot(index="candidate_id",columns="band",values="corrected_error_catalog").loc[ids,OLD]
    b0=jw[jw.source.eq("CAL")]
    lc=c[c.use_in_legacy_sensitivity&c.band.isin(usable)]
    mi=jw[jw.source.eq("COSMOS2025_SE++_MIRI")&jw.band.isin(usable)]
    sets={"nircam_review":b0,"nircam_legacy_review":pd.concat([b0,lc],ignore_index=True)}
    if "F770W" in usable:sets["nircam_legacy_miri_review"]=pd.concat([b0,lc,mi],ignore_index=True)
    order=OLD+[x for x in last.BANDS if x not in OLD and x!="F770W"]+[x for x in LEGACY if x in usable]+(["F770W"] if "F770W" in usable else [])
    # All models remain in the comparison: if a new band is not supported by
    # every model row it is excluded globally, not selectively for a class.
    matrices=[(key,h.index.to_numpy(),h[order].to_numpy(float)) for key,h in g.groupby(["source_class","family","subfamily"],sort=True)]
    look=stat.nominal_lookup(a)
    mapping={};tasks={}
    for scen,q in sets.items():
        last.check_flux(q)
        lookup={int(cid):h.set_index("band") for cid,h in q.groupby("candidate_id")}
        for cid0 in ids:
            cid=int(cid0);h=lookup.get(cid)
            add=tuple(b for b in order[len(OLD):] if h is not None and b in h.index)
            mapping[(scen,cid)]=add
            if scen=="nircam_review" or not any(b in usable for b in add):continue
            if (cid,add) in tasks:continue
            yy=y.loc[cid].to_numpy(float);ss=np.hypot(e.loc[cid].to_numpy(float),.05*abs(yy))
            tasks[(cid,add)]=(np.r_[yy,h.loc[list(add),"flux_njy"].to_numpy(float)],np.r_[ss,h.loc[list(add),"error_njy"].to_numpy(float)])
    grouped={}
    for (cid,add),val in tasks.items():grouped.setdefault(add,[]).append((cid,val))
    part=a.out/"fit_parts";part.mkdir(exist_ok=True);out=[];done=0
    for add,tt in sorted(grouped.items()):
        bands=OLD+list(add);ind=np.array([order.index(b) for b in bands]);ii=np.array([cid for cid,_ in tt],int)
        yy=np.stack([v[0] for _,v in tt]);ss=np.stack([v[1] for _,v in tt])
        if not np.isfinite(yy+ss).all() or (ss<=0).any():raise ValueError("Invalid fit flux")
        sig={"bands":bands,"ids":ii.tolist(),"y":yy.tolist(),"s":ss.tolist(),"usable":usable}
        def compute():
            rows=[]
            for key,ix,m in matrices:
                j,amp,chi=prev.select_predictions(m[:,ind],yy,ss,np.arange(len(ind)))
                h=g.loc[ix[j]].copy().reset_index(drop=True)
                h["candidate_id"]=ii;h["bands"]=";".join(bands);h["n_bands"]=len(bands)
                h["chi2"]=chi;h["conditional_AIC"]=chi+2;h["amplitude_njy"]=amp;h["approved_for_fit"]=False
                n=pd.DataFrame([stat.nominal(key,look,len(bands),float(v)) for v in chi])
                rows.append(pd.concat([h,n],axis=1))
            return pd.concat(rows,ignore_index=True)
        t=u.checkpoint(part/("mask_"+"_".join(add)+".csv"),sig,compute)
        if set(t.candidate_id)!=set(ii) or set(t.source_class)!=CLASSES or t.duplicated(["candidate_id","family","subfamily","source_class"]).any():raise ValueError("Fit checkpoint mismatch")
        out.append(t);done+=len(tt);say("FIT",done,len(tasks),"bands",len(bands))
        u.dump(a.out/"progress.json",{"phase":"fit","completed":done,"planned":len(tasks)})
    if out:
        f=pd.concat(out,ignore_index=True);u.csv(a.out/"new_best_by_family.csv",f)
        best=f.sort_values("chi2",kind="stable").drop_duplicates(["candidate_id","bands","source_class"])
        if len(best)!=len(tasks)*5:raise ValueError("Incomplete class fits")
    else:best=pd.DataFrame(columns=["candidate_id","bands","source_class"])
    allout=[]
    for scen in sets:
        rec=[]
        for cid0 in ids:
            cid=int(cid0);add=mapping[(scen,cid)]
            if scen=="nircam_review" or (cid,add) not in tasks:h=prior[prior.candidate_id.eq(cid)].copy()
            else:h=best[best.candidate_id.eq(cid)&best.bands.eq(";".join(OLD+list(add)))].copy()
            if len(h)!=5 or set(h.source_class)!=CLASSES:raise ValueError("Missing competing class")
            h["scenario"]=scen;rec.append(h)
        allout.append(pd.concat(rec,ignore_index=True))
    t=pd.concat(allout,ignore_index=True);u.csv(a.out/"best_by_class_212.csv",t)
    k=["scenario","candidate_id"];w=t.sort_values("chi2",kind="stable").drop_duplicates(k).copy()
    bd=t[t.source_class.eq("BD_atmosphere")].set_index(k).chi2
    co=t[~t.source_class.eq("BD_atmosphere")].groupby(k).chi2.min()
    w=w.merge((co-bd).rename("delta_conditional_AIC_BD").reset_index(),on=k,validate="one_to_one")
    u.csv(a.out/"winners_212.csv",w)
    cnt=w.groupby(["scenario","source_class"]).size().rename("n").reset_index()
    u.csv(a.out/"class_counts.csv",cnt)
    return {"candidates":212,"new_candidate_masks":len(tasks),"legacy_review_sources":int(lc.candidate_id.nunique()),"legacy_review_rows":len(lc),"miri_review_sources":int(mi.candidate_id.nunique()),"class_counts":cnt.to_dict("records")}
def selftest():
    x=np.linspace(.7,1.,100);f,p=response(x,np.ones_like(x),.84)
    assert .7<p<1 and f[2]>0
    say("PASS filter integration validation")
def main():
    p=argparse.ArgumentParser();p.add_argument("--bd",type=Path);p.add_argument("--assets",type=Path);p.add_argument("--jobs",type=int,default=2);p.add_argument("--self-test",action="store_true");a=p.parse_args()
    selftest()
    if a.self_test:return
    if not a.bd or not a.assets or not 1<=a.jobs<=4:p.error("--bd --assets and 1-4 jobs required")
    a.results=a.bd/"results";a.out=a.results/"sed05f_legacy_v1";a.out.mkdir(parents=True,exist_ok=True)
    info={"stage":"SED05f","status":"RUNNING"};report(a,info)
    try:
        phot,ids,prior,jw,c,pmfile=photometry(a)
        # Reuse the exact reviewed SED05c integration engine and checkpoint format.
        extend.filters=filters;extend.report=lambda a,i:report(a,{**i,"stage":"SED05f","phase":"extend"})
        res=extend.run(a)
        cov=pd.read_csv(a.out/"band_coverage.csv")
        usable=cov.loc[(cov.valid.eq(cov.n_rows))&(cov.error_rows.eq(0)),"band"].tolist()
        if not set(usable).issubset(set(LEGACY)|{"F770W"}):raise ValueError("Unexpected new band")
        prov={"code_sha":u.sha(Path(__file__)),"extension_helper_sha":u.sha(Path(extend.__file__)),"extension_manifest_sha":u.sha(a.out/"extension_manifest.csv"),"pm_sha":u.sha(pmfile),"legacy_photometry_sha":u.sha(a.out/"legacy_photometry_review.csv"),"input_hashes":last.HASH,"prior_optimism_sha":OPTIMISM_SHA,"usable_full_grid_bands":usable,"policy":"review only, older-epoch PM significance screen, diagonal fixed errors"}
        pp=a.out/"fit_provenance.json"
        if pp.exists() and u.readj(pp)!=prov:raise ValueError("Fit provenance changed")
        u.dump(pp,prov)
        g=join_grid(a,usable)
        result=fit(a,g,phot,ids,prior,jw,c,usable)
        info.update(status="COMPLETE_WITH_REVIEW",result={**result,"extension":res,"usable_full_grid_bands":usable,"note":"Legacy and full-system MIRI sensitivity only; no photometric approval or final AIC. No old synthetic values changed. Bootstrap baseline is NIRCam only."})
    except Exception as e:
        info.update(status="FAILED",error=type(e).__name__+": "+str(e));(a.out/"error.txt").write_text(traceback.format_exc(),encoding="utf-8");traceback.print_exc()
    finally:report(a,info);say(json.dumps(info,indent=2))
    if info["status"]=="FAILED":raise SystemExit(1)
if __name__=="__main__":main()
