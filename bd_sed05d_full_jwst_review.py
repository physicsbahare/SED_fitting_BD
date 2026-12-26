#!/usr/bin/env python3
"""Compare every hypothesis on all available reviewed NIRCam bands, and
separately test the instrument-only F770W response. No approved extra fluxes,
final AIC, or alteration of earlier results. All observations stay local.
"""
import argparse, json, traceback, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import bd_sed04c_repair_v3 as u
import bd_sed04a_multiband_predictive as prev
import bd_sed03b_repair_screen as screen
from bd_sed04b_extra_bands import unique_dir
OLD=list(u.OLD)
NIR=["F090W","F200W","F356W","F410M","F070W","F300M","F335M","F360M","F430M","F460M","F480M"]
NEW=NIR[4:]+["F770W"]
BANDS=OLD+NIR+["F770W"]
CLASSES={"BD_atmosphere","Galaxy","Star","QSO_AGN","Galaxy_or_AGN"}
VARIANTS=["base","dust_sensitivity"]
SCENARIOS=["original_four","nircam_all_review","nircam_crosscal_supported","nircam_miri_all_review","nircam_miri_crosscal_supported"]
HASH={
 "extension_manifest.csv":"cb12271926effb50f2f79c03c4dca39bdf43362350cf52bf95e962f27aa7d3b3",
 "input_grid_manifest.csv":"af980435ffa621c45dc25f6e5be3316877c256fc4c5e89f016b50eddf47b32aa",
 "best_by_class_212.csv":"648c9f1f94cf010bc4f06247c5429a7d84507e78ee35ead0efe8e2f77c3eec4c",
 "combined_photometry_review.csv":"6c637849dd8eaded55cdd31aa305e6522823a6622303f30bc0e35946d7b9c38c",
 "original_band_crosscal.csv":"a31335167419d04c7b979cd64d1b86815d1f75cd0b1f7891c64ef1dc21fca77e",
 "additional_photometry_review.csv":"c3847f02ffbca072e227aa3823078aca691dc47afce230efc947c750792f97f1",
 "crosscal_by_source_method.csv":"c3b6c7e66cec15ffc0cb557f077522607cbe2be33c7598d8a0dc5045795f2879",
 "nominal_parameter_counts.csv":"3f8e2519c5f0b9561879c2cb22aed8db27d0efe1af351760e8d00a82e13fa46c",
 "unresolved_atmo_files.csv":"0245fb8d9d11242ce7764384a7299ff0c9dbf6c0588a179c2c2d7b20525072d3"}
META=["family","source_class","path","column","teff_K","redshift","extra_av","dust_slope","population","model_id","age","tau","burst","metallicity","logU","EBV","alpha","teff","logg","fsed","meta","grid_row"]
def say(*x):print(*x,flush=True)
def read(p):
    u.verify(p,HASH[p.name]);return pd.read_csv(p)
def report(a,info):
    u.dump(a.out/"summary.json",info)
    p=a.out/"review_sed05d_full_jwst.zip";tmp=p.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
        for f in sorted(a.out.iterdir()):
            if f.is_file() and f.suffix in (".csv",".json",".txt") and f.name!="run.log":z.write(f,f.name)
    tmp.replace(p)
def check_flux(q):
    if q.duplicated(["candidate_id","band"]).any() or not np.isfinite(q[["flux_njy","error_njy"]].to_numpy(float)).all() or (q.error_njy<=0).any():raise ValueError("Invalid review photometry")
def inputs(a):
    r=a.results
    s=unique_dir(r,"sed01_pm212_*","photometry_long_212.csv",screen.PHOT_SHA)
    photpath=s/"photometry_long_212.csv";u.verify(photpath,screen.PHOT_SHA);phot=pd.read_csv(photpath)
    ids=np.sort(phot.candidate_id.unique())
    if len(phot)!=848 or len(ids)!=212 or phot.duplicated(["candidate_id","band"]).any() or set(ids)!=set(u.selected(a).candidate_id):raise ValueError("Frozen sample mismatch")
    prior=read(r/"sed04d_fit_v1/best_by_class_212.csv")
    if len(prior)!=212*2*5 or prior.duplicated(["candidate_id","variant","source_class"]).any() or set(prior.candidate_id)!=set(ids):raise ValueError("Prior fits mismatch")
    cal=read(r/"sed05a_cal_v1/combined_photometry_review.csv")
    cross=read(r/"sed05a_cal_v1/original_band_crosscal.csv")
    cal=cal[~cal.band.isin(OLD)].copy();check_flux(cal)
    if len(cal)!=120 or cal.candidate_id.nunique()!=49 or not set(cal.band).issubset(NIR):raise ValueError("CAL inventory mismatch")
    if cal.approved_for_fit.astype(str).str.lower().ne("false").any():raise ValueError("Unexpected approved CAL input")
    bad=set(cross.loc[cross.comparison_pull.abs()>3,"candidate_id"])
    good=set(cross.candidate_id)-bad
    cal["source"]="CAL";cal["crosscal_supported"]=cal.candidate_id.isin(good)
    cal["review_status"]=np.where(cal.candidate_id.isin(bad),"DISCREPANT_COMMON_BAND",np.where(cal.crosscal_supported,"COMMON_BANDS_NO_GT3","NO_COMMON_BAND"))
    cat=read(r/"sed04a_pm212_v1/additional_photometry_review.csv")
    q=cat[cat.catalog.eq("COSMOS2025")&cat.band.eq("F770W")&cat.status.eq("MEASURED_REVIEW")].copy()
    m=q[q.method.eq("SE++_model")].copy();alt=q[q.method.eq("PSF_corrected_auto")].copy()
    check_flux(m);check_flux(alt)
    if len(m)!=65 or len(alt)!=63:raise ValueError("MIRI inventory mismatch")
    if m.approved_for_fit.astype(str).str.lower().ne("false").any():raise ValueError("Unexpected approved MIRI input")
    d=m[["candidate_id","flux_njy","error_njy"]].merge(alt[["candidate_id","flux_njy","error_njy"]],on="candidate_id",suffixes=("_model","_auto"),validate="one_to_one")
    d["method_pull"]=(d.flux_njy_model-d.flux_njy_auto)/np.hypot(d.error_njy_model,d.error_njy_auto)
    x=read(r/"sed04b_pm212_v1/crosscal_by_source_method.csv")
    x=x[x.catalog.eq("COSMOS2025")&x.method.eq("SE++_model")]
    if x.candidate_id.duplicated().any():raise ValueError("Ambiguous catalog crosscal")
    m=m.merge(d[["candidate_id","method_pull"]],on="candidate_id",how="left",validate="one_to_one").merge(x[["candidate_id","crosscal_status"]],on="candidate_id",how="left",validate="one_to_one")
    m["crosscal_supported"]=m.method_pull.abs().le(3)&m.crosscal_status.eq("CONSISTENT_REVIEW")
    m["review_status"]=np.where(m.crosscal_supported,"METHOD_AND_COMMON_BAND_CONSISTENT","METHOD_OR_COMMON_BAND_REVIEW")
    m["source"]="COSMOS2025_SE++_MIRI"
    m["catalog_error_njy"]=m.error_njy
    m["error_njy"]=np.hypot(m.error_njy,.05*abs(m.flux_njy))
    if int(cal.crosscal_supported.sum())!=99 or int(m.crosscal_supported.sum())!=52:raise ValueError("Crosscal membership mismatch")
    u.csv(a.out/"miri_method_comparison.csv",d)
    extra=pd.concat([cal,m],ignore_index=True);check_flux(extra)
    if not set(extra.candidate_id).issubset(ids):raise ValueError("Extra candidate mismatch")
    u.csv(a.out/"review_photometry_185.csv",extra)
    selected={
     "original_four":extra.iloc[:0],
     "nircam_all_review":cal,
     "nircam_crosscal_supported":cal[cal.crosscal_supported],
     "nircam_miri_all_review":extra,
     "nircam_miri_crosscal_supported":extra[extra.crosscal_supported]}
    cov=[]
    for name,t in selected.items():
        cov.append(dict(scenario=name,n_candidates_with_extra=t.candidate_id.nunique(),n_extra_rows=len(t),max_bands=4+int(t.groupby("candidate_id").size().max()) if len(t) else 4))
    u.csv(a.out/"scenario_coverage.csv",pd.DataFrame(cov))
    say("OBSERVATIONS",cov)
    return phot,prior,ids,extra,selected,cov
def load_grid(a):
    root=a.results/"sed05c_bands_v1"
    manifest=read(root/"extension_manifest.csv")
    old=read(a.results/"sed04d_fit_v1/input_grid_manifest.csv")
    if manifest.duplicated(["library","input_file"]).any() or len(manifest)!=1580 or int(manifest.rows.sum())!=1311755:raise ValueError("Extension manifest membership")
    j=manifest.merge(old,left_on=["library","input_file"],right_on=["library","file"],validate="one_to_one",suffixes=("","_old"))
    if len(j)!=len(old) or not j.input_sha.eq(j.sha256_old).all() or not j.rows.eq(j.rows_old).all():raise ValueError("Old and new manifests disagree")
    roots={"existing":a.results/"sed04b_pm212_v1/parts","cigale":a.results/"sed04c_cigale_v3/parts","morley":a.results/"sed04c_morley_v2"}
    chunks=[]
    for i,r in enumerate(j.itertuples(index=False),1):
        if Path(r.input_file).name!=r.input_file or Path(r.extension_file).name!=r.extension_file:raise ValueError("Unsafe manifest path")
        p=roots[r.library]/r.input_file;q=root/"parts"/r.extension_file
        u.verify(p,r.input_sha);u.verify(q,r.sha256)
        t=pd.read_csv(p,usecols=lambda k:k in META+OLD+NIR[:4]+["status"])
        v=pd.read_csv(q,usecols=["grid_row","status"]+NEW)
        if r.library!="existing":t["grid_row"]=np.arange(len(t),dtype=np.int64)
        if len(t)!=r.rows or len(v)!=r.rows or t.grid_row.duplicated().any() or v.grid_row.duplicated().any() or not t.status.eq("OK").all() or not v.status.eq("OK").all():raise ValueError("Grid shard failure "+r.input_file)
        if set(t.grid_row)!=set(v.grid_row):raise ValueError("Extension row identity mismatch")
        t=t.drop(columns="status").merge(v.drop(columns="status"),on="grid_row",validate="one_to_one",sort=False)
        if r.library=="morley":t["teff_K"]=t.teff
        t=t.reindex(columns=META+BANDS);t["library"]=r.library;t["input_file"]=r.input_file
        chunks.append(t)
        if i%50==0 or i==len(j):
            say("LOAD",i,len(j));u.dump(a.out/"progress.json",{"phase":"load","shards":i,"total":len(j)})
    g=pd.concat(chunks,ignore_index=True);del chunks
    if len(g)!=1311755 or set(g.source_class)!=CLASSES:raise ValueError("Combined grid mismatch")
    m=g[BANDS].to_numpy(float)
    if not np.isfinite(m).all() or (m<0).any() or not np.allclose(m[:,:4].max(axis=1),1,atol=1e-8,rtol=1e-6):raise ValueError("Invalid combined synthetic flux")
    g["subfamily"]=g.family.astype(str)
    f=g.family.eq("Flame_Skimmer");k=pd.to_numeric(g.loc[f,"path"].str.extract(r"logkzz_([+-]?\d+(?:\.\d+)?)",expand=False),errors="coerce").fillna(0.)
    g.loc[f,"subfamily"]=np.where(k.ne(0.),"Flame_Skimmer_DEQ","Flame_Skimmer_EQ")
    c=g.family.eq("CIGALE_BC03");g.loc[c,"subfamily"]=g.loc[c,"population"]
    # Preserve custom ATMO spectra as a separate variant for metadata review.
    # Do not assume the additional mixing value is tied to gravity.
    custom=read(root/"unresolved_atmo_files.csv")
    match=g.path.isin(custom.path)
    if int(match.sum())!=2:raise ValueError("Custom ATMO membership mismatch")
    g.loc[match,"subfamily"]=g.loc[match,"family"]+"_custom"
    u.csv(a.out/"atmo_custom_review.csv",custom.assign(expected_standard_logkzz=6,filename_logkzz_label=8,parameter_policy="custom mixing label; separate review; do not adopt final k"))
    nominal=read(a.results/"sed05b_multiband_v1/nominal_parameter_counts.csv")
    u.csv(a.out/"previous_nominal_parameter_counts.csv",nominal)
    return g
def setup_tasks(phot,ids,extra,selected):
    y=phot.pivot(index="candidate_id",columns="band",values="flux_njy").loc[ids,OLD]
    e=phot.pivot(index="candidate_id",columns="band",values="corrected_error_catalog").loc[ids,OLD]
    tasks={};mappings={}
    for scen,q in selected.items():
        lookup={int(cid):h.set_index("band") for cid,h in q.groupby("candidate_id")}
        for cid0 in ids:
            cid=int(cid0);h=lookup.get(cid)
            add=tuple(b for b in BANDS[4:] if h is not None and b in h.index)
            mappings[(scen,cid)]=add
            if not add or (cid,add) in tasks:continue
            f0=y.loc[cid].to_numpy(float);e0=np.hypot(e.loc[cid].to_numpy(float),.05*abs(f0))
            f=np.r_[f0,h.loc[list(add),"flux_njy"].to_numpy(float)]
            s=np.r_[e0,h.loc[list(add),"error_njy"].to_numpy(float)]
            if not np.isfinite(f+s).all() or (s<=0).any():raise ValueError("Invalid observed flux")
            tasks[(cid,add)]=(f,s)
    return tasks,mappings
def fit(a,g,phot,prior,ids,extra,selected):
    tasks,mapping=setup_tasks(phot,ids,extra,selected)
    masks={}
    for (cid,b),v in tasks.items():masks.setdefault(b,[]).append((cid,v))
    groups={}
    for variant in VARIANTS:
        q=g if variant=="dust_sensitivity" else g[g.extra_av.fillna(0).eq(0)]
        groups[variant]=[(key,h.index.to_numpy(),h[BANDS].to_numpy(float)) for key,h in q.groupby(["source_class","family","subfamily"],sort=True)]
    parts=a.out/"parts";parts.mkdir(exist_ok=True);out=[];n=0
    for add,tt in sorted(masks.items()):
        bands=OLD+list(add);ind=np.array([BANDS.index(b) for b in bands])
        taskids=np.array([cid for cid,_ in tt],dtype=int)
        yy=np.stack([v[0] for _,v in tt]);ss=np.stack([v[1] for _,v in tt])
        sig={"bands":bands,"ids":taskids.tolist(),"flux":yy.tolist(),"errors":ss.tolist()}
        def run():
            rr=[]
            for variant,gg in groups.items():
                for (cl,fam,sub),ix,m in gg:
                    j,amp,chi=prev.select_predictions(m[:,ind],yy,ss,np.arange(len(ind)))
                    t=g.loc[ix[j]].copy().reset_index(drop=True)
                    t["candidate_id"]=taskids;t["variant"]=variant;t["bands"]=";".join(bands);t["n_bands"]=len(bands)
                    t["chi2"]=chi;t["conditional_AIC"]=chi+2.;t["amplitude_njy"]=amp;t["n_grid_rows"]=len(ix);t["approved_for_fit"]=False
                    for k,b in enumerate(bands):
                        t["obs_"+b]=yy[:,k];t["err_"+b]=ss[:,k];t["pred_"+b]=m[j,ind[k]]*amp
                    rr.append(t)
            return pd.concat(rr,ignore_index=True)
        t=u.checkpoint(parts/("mask_"+"_".join(add)+".csv"),sig,run)
        if set(t.candidate_id)!=set(taskids) or set(t.source_class)!=CLASSES or t.duplicated(["candidate_id","variant","source_class","family","subfamily"]).any():raise ValueError("Incomplete fit checkpoint")
        out.append(t);n+=len(tt)
        say("FIT",n,len(tasks),"BANDS",";".join(bands));u.dump(a.out/"progress.json",{"phase":"fit","completed_unique_candidate_masks":n,"planned":len(tasks),"last_bands":bands})
    f=pd.concat(out,ignore_index=True)
    u.csv(a.out/"extra_best_by_family.csv",f)
    b=f.sort_values(["chi2","family","subfamily"],kind="stable").drop_duplicates(["candidate_id","variant","bands","source_class"])
    if len(b)!=len(tasks)*2*5:raise ValueError("Incomplete class fit")
    u.csv(a.out/"extra_best_by_class.csv",b)
    prior=prior.copy();prior["n_bands"]=4;prior["bands"]=";".join(OLD);prior["approved_for_fit"]=False
    allout=[]
    for scen in SCENARIOS:
        keys=pd.DataFrame([{"candidate_id":int(cid),"bands":";".join(OLD+list(mapping[(scen,int(cid))]))} for cid in ids])
        baseids=keys.loc[keys.bands.eq(";".join(OLD)),"candidate_id"]
        t=pd.concat([prior[prior.candidate_id.isin(baseids)],b.merge(keys,on=["candidate_id","bands"],validate="many_to_one")],ignore_index=True)
        if len(t)!=212*2*5 or t.duplicated(["candidate_id","variant","source_class"]).any():raise ValueError("Scenario membership mismatch "+scen)
        t["scenario"]=scen;allout.append(t)
    t=pd.concat(allout,ignore_index=True);u.csv(a.out/"best_by_class_212_all_scenarios.csv",t)
    key=["scenario","variant","candidate_id"]
    w=t.sort_values(["chi2","source_class"],kind="stable").drop_duplicates(key)
    bd=t[t.source_class.eq("BD_atmosphere")].set_index(key).chi2
    comp=t[~t.source_class.eq("BD_atmosphere")].groupby(key).chi2.min()
    w=w.merge((comp-bd).rename("delta_conditional_AIC_BD").reset_index(),on=key,validate="one_to_one")
    u.csv(a.out/"winners_212_all_scenarios.csv",w)
    counts=w.groupby(["scenario","variant","source_class"]).size().rename("n").reset_index()
    u.csv(a.out/"class_counts.csv",counts)
    return counts.to_dict("records"),len(tasks)
def selftest():
    m=np.array([[1.,.1,1.],[.1,1.,.1]])
    y=np.array([[2.,-.1,2.],[.1,3.,.1]])
    j,amp,chi=prev.select_predictions(m,y,np.ones_like(y),np.arange(3))
    assert list(j)==[0,1] and np.allclose(chi,np.sum((m[j]*amp[:,None]-y)**2,axis=1))
    assert len(BANDS)==len(set(BANDS))==16
    say("PASS signed-flux fitting self-test")
def main():
    p=argparse.ArgumentParser();p.add_argument("--bd",type=Path);p.add_argument("--self-test",action="store_true");a=p.parse_args()
    selftest()
    if a.self_test:return
    if not a.bd:p.error("--bd required")
    a.results=a.bd/"results";a.out=a.results/"sed05d_full_jwst_v1";a.out.mkdir(parents=True,exist_ok=True)
    info={"stage":"SED05d","status":"RUNNING"};report(a,info)
    try:
        prov={"code_sha":u.sha(Path(__file__)),"fit_helper_sha":u.sha(Path(prev.__file__)),"utility_sha":u.sha(Path(u.__file__)),"hashes":HASH,"phot_sha":screen.PHOT_SHA,"scenarios":SCENARIOS,"miri_response":"instrument-only; sensitivity test, not final","error_floor":.05}
        pp=a.out/"provenance.json"
        if pp.exists() and u.readj(pp)!=prov:raise ValueError("Provenance changed")
        u.dump(pp,prov)
        phot,prior,ids,extra,selected,cov=inputs(a)
        g=load_grid(a)
        cnt,n=fit(a,g,phot,prior,ids,extra,selected)
        info.update(status="COMPLETE_WITH_REVIEW",result={"n_candidates":212,"grid_rows":len(g),"unique_candidate_masks":n,"coverage":cov,"counts":cnt,"note":"Review photometry; F770W lacks OTE; conditional AIC only. No final approval or classification."})
    except Exception as e:
        info.update(status="FAILED",error=type(e).__name__+": "+str(e));(a.out/"error.txt").write_text(traceback.format_exc(),encoding="utf-8");traceback.print_exc()
    finally:report(a,info);say(json.dumps(info,indent=2))
    if info["status"]=="FAILED":raise SystemExit(1)
if __name__=="__main__":main()
