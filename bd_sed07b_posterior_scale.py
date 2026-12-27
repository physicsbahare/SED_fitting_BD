#!/usr/bin/env python3
"""SED07b: propagate absolute surface-flux scale to SED07a draws.
All 212 retained. Radius is a reference, not a physical prior or an estimate.
Missing scale support is explicit and never silently renormalized away.
"""
import argparse,json,traceback,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from astropy.constants import c,pc,R_jup,sigma_sb
import bd_sed04c_repair_v3 as u
import bd_sed04b_extra_bands as ext
import bd_sed03a_grid as base
import bd_sed06e_images_scale as scale
import bd_sed05d_full_jwst_review as jw
DRAW_SHA="a974baf5cd623b03628009d98711b171de4329bf8dcd3b6c6dc647568949a7a1"
ALIAS_SHA="7824ccfea3c92193a2b3568138da82bcf9d90d09ef1e92ead0a0f141dceb1555"
PROV_SHA="5ebe92d673278d2aff30dc45185114501cd7c726c2be2de630cc0f5265d6fa16"
OLD=list(jw.OLD)
KEY=["library","input_file","grid_row"]
PILOT={"Flame_Skimmer","Elf_Owl","ATMO2020_CEQ","ATMO2020_NEQ_weak","ATMO2020_NEQ_strong"}
# References for additional surface-flux conventions. LOWZ and Morley
# still carry review-only normalization pending direct source confirmation.
DOCS={
"Bobcat":"https://zenodo.org/records/5063476",
"SAND":"https://doi.org/10.3847/2515-5172/ad4bd7",
"ATMO2020pp_Leggett":"https://doi.org/10.3847/2515-5172/ad1b61",
"ATMO2020pp_Meisner":"https://doi.org/10.3847/2515-5172/ad1b61",
"LOWZ":"https://doi.org/10.3847/1538-4365/ae112e",
"Morley2012":"https://svo2.cab.inta-csic.es/theory/newov2/index.php"}
ADOPTED=PILOT|{"Bobcat","SAND","ATMO2020pp_Leggett","ATMO2020pp_Meisner"}
def say(*x):print(*x,flush=True)
def report(a,info):
    u.dump(a.out/"summary.json",info)
    dest=a.out/"review_sed07b_scale.zip";tmp=dest.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
        for p in sorted(a.out.iterdir()):
            if p.is_file() and p.suffix in (".csv",".json",".gz",".txt") and p.name!="run.log":z.write(p,p.name)
    tmp.replace(dest)
def convert(w,f,kind,unit):
    # wavelengths in micron, lambda flux in W/m2/micron; nu flux in nJy.
    if kind=="nu" and unit=="erg/cm2/s/Hz":
        return f*1e3*c.value/w**2,f*1e32
    factors={"erg/cm2/s/cm":1e-7,"erg/s/cm2/AA":10.,"FLAM":10.,
             "W/m2/m":1e-6,"W/m2/um":1.}
    if kind!="lambda" or unit not in factors:raise ValueError("Unsupported physical unit "+str(unit))
    fl=f*factors[unit]
    return fl,scale.surface_njy(w,fl)
def selftest():
    w=np.array([1.,2.,4.]);f=np.array([1.,2.,3.])
    for kind,unit,fac in [("lambda","erg/cm2/s/cm",1e-7),("lambda","erg/s/cm2/AA",10.),
                           ("lambda","W/m2/m",1e-6),("lambda","W/m2/um",1.)]:
        fl,fn=convert(w,f,kind,unit)
        assert np.allclose(fl,f*fac,rtol=1e-13,atol=0)
        assert np.allclose(fn,fl*w*w*1e29/c.value,rtol=1e-13,atol=0)
    fl,fn=convert(w,f,"nu","erg/cm2/s/Hz")
    assert np.allclose(fn,scale.surface_njy(w,fl),rtol=1e-13,atol=0)
    assert np.allclose(fn,f*1e32)
    assert np.isclose(R_jup.value/pc.value/np.sqrt((R_jup.value/pc.value/10)**2),10.)
    say("PASS physical unit conversions and distance identity")
def one(row,grid,F):
    fam=row.family;p=Path(row.path)
    rec={k:getattr(row,k) for k in KEY}
    rec.update(family=fam,path=str(p),teff_K=float(row.teff_K),status="ERROR_REVIEW")
    try:
        if str(grid.path)!=str(p) or str(grid.family)!=fam:raise ValueError("Grid model identity mismatch")
        if row.library=="morley":
            u.verify(p,str(grid.spectrum_sha))
            with np.load(p,allow_pickle=False) as z:
                w=z["wavelength_um"];f=z["flux_nu_cgs"]
            kind="nu";unit="erg/cm2/s/Hz";T=float(grid.teff)
        else:
            st=p.stat()
            if int(grid["bytes"])!=st.st_size or int(grid["mtime_ns"])!=st.st_mtime_ns:raise ValueError("Original spectrum identity changed")
            w,f,kind,T,unit,meta=base.spec(fam,p)
        w=np.asarray(w,float);f=np.asarray(f,float)
        if not np.isclose(T,row.teff_K,rtol=0,atol=1e-6):raise ValueError("Teff mismatch")
        ix=np.argsort(w);w=w[ix];f=f[ix]
        if len(w)<2 or not np.isfinite(w+f).all() or (w<=0).any() or (np.diff(w)<=0).any() or f.max()<=0 or f.min() < -1e-8*f.max():raise ValueError("Invalid physical spectrum")
        fl,fn=convert(w,np.maximum(f,0),kind,unit)
        if not np.isfinite(fl+fn).all():raise ValueError("Nonfinite physical flux")
        frac=float(base.TRAP(fl,w)/(sigma_sb.value*T**4))
        rec.update(native_unit=unit,bolometric_fraction=frac,wave_min_um=float(w[0]),wave_max_um=float(w[-1]),source_reference=DOCS.get(fam,"SED06e validated convention"))
        v=scale.means(w,fn,F,OLD);norm=float(v.max())
        if not np.isfinite(norm) or norm<=0 or not np.allclose(v/norm,grid[OLD].to_numpy(float),rtol=3e-5,atol=1e-9):raise ValueError("Saved synthetic color reconstruction mismatch")
        rec["surface_norm_njy_candidate"]=norm
        if not 0<frac<=1.2:raise ValueError("Integrated flux inconsistent with sigma Teff^4")
        if fam not in ADOPTED:
            rec.update(status="CONVENTION_REVIEW",reason="Surface normalization not independently established for exact local release")
        elif fam not in PILOT and frac<.8:
            rec.update(status="COVERAGE_REVIEW",reason="New family convention requires 0.8 <= integrated flux / sigma Teff^4 <= 1.2")
        else:
            rec.update(status="SCALE_VERIFIED",surface_norm_njy=norm)
    except Exception as e:
        rec["reason"]=type(e).__name__+": "+str(e)[:400]
    return rec
def run(a):
    r=a.bd/"results";root=r/"sed07a_posterior_v1"
    for n,h in [("posterior_draws.csv.gz",DRAW_SHA),("scenario_aliases.csv",ALIAS_SHA),("bayesian_provenance.json",PROV_SHA)]:u.verify(root/n,h)
    d=pd.read_csv(root/"posterior_draws.csv.gz")
    alias=pd.read_csv(root/"scenario_aliases.csv")
    if len(d)!=104960 or d.candidate_id.nunique()!=212 or d.duplicated(["candidate_id","scenario","draw"]).any() or not d.groupby(["candidate_id","scenario"]).size().eq(256).all():raise ValueError("Posterior draw membership mismatch")
    if not np.isfinite(d.amplitude_njy).all() or (d.amplitude_njy<=0).any():raise ValueError("Invalid posterior amplitude")
    if len(alias)!=636 or alias.duplicated(["candidate_id","scenario"]).any():raise ValueError("Scenario alias identity")
    d["grid_row"]=d.grid_row.astype("int64")
    models=d[KEY+["path","family","teff_K"]].drop_duplicates()
    if len(models)!=18011 or models.duplicated(KEY).any():raise ValueError("Unique model identity mismatch")
    manifest=jw.read(r/"sed04d_fit_v1/input_grid_manifest.csv")
    lookup=manifest.set_index(["library","file"],verify_integrity=True)
    fpath=ext.unique_dir(r,"sed02*","filters.json",base.FILTER_SHA)/"filters.json"
    F=base.load_filters(u.readj(fpath))
    if set(F)!=set(OLD):raise ValueError("Original filter membership")
    # Verify the source filter files themselves as in the previous plot audit.
    for b,v in u.readj(fpath).items():
        if b in OLD:u.verify(Path(v["path"]),v["sha256"])
    prov={"code_sha":u.sha(Path(__file__)),"posterior_sha":DRAW_SHA,"alias_sha":ALIAS_SHA,"posterior_provenance_sha":PROV_SHA,
          "manifest_sha":jw.HASH["input_grid_manifest.csv"],"filters_sha":base.FILTER_SHA,"helpers":{Path(m.__file__).name:u.sha(Path(m.__file__)) for m in [u,ext,base,scale,jw]},"reference_radius_Rjup":1,"surface_policy":"prior pilot conventions; Bobcat, SAND, ATMO++ with energy check; other families diagnostic only"}
    pp=a.out/"provenance.json"
    if pp.exists() and u.readj(pp)!=prov:raise ValueError("Provenance changed")
    u.dump(pp,prov);u.dump(a.out/"surface_convention_references.json",DOCS)
    roots={"existing":r/"sed04b_pm212_v1/parts","morley":r/"sed04c_morley_v2"}
    parts=a.out/"parts";parts.mkdir(exist_ok=True)
    results=[];done=0
    # One checkpoint per original grid shard. Each spectrum is read once.
    for (lib,file),h in models.groupby(["library","input_file"],sort=True):
        if lib not in roots or Path(file).name!=file:raise ValueError("Unexpected model source")
        mr=lookup.loc[(lib,file)];p=roots[lib]/file;u.verify(p,mr.sha256)
        g=pd.read_csv(p)
        if len(g)!=int(mr.rows) or not g.status.eq("OK").all():raise ValueError("Grid shard invalid")
        if lib=="morley":g["grid_row"]=np.arange(len(g),dtype=np.int64)
        g=g.set_index("grid_row",verify_integrity=True)
        if not set(h.grid_row).issubset(g.index):raise ValueError("Model not in grid shard")
        sig={"input_sha":str(mr.sha256),"posterior_sha":DRAW_SHA,"grid_rows":h.grid_row.tolist(),"code_sha":prov["code_sha"]}
        def compute():
            return pd.DataFrame([one(row,g.loc[row.grid_row],F) for row in h.itertuples(index=False)])
        q=u.checkpoint(parts/(lib+"__"+file.removesuffix(".gz").removesuffix(".csv")+".csv"),sig,compute)
        if len(q)!=len(h) or q.duplicated(KEY).any():raise ValueError("Incomplete scale checkpoint")
        results.append(q);done+=len(q)
        say("SCALE",done,len(models),"verified in shard",int(q.status.eq("SCALE_VERIFIED").sum()))
        u.dump(a.out/"progress.json",{"completed_unique_spectra":done,"planned":len(models)})
    s=pd.concat(results,ignore_index=True)
    for col in ["surface_norm_njy","bolometric_fraction"]:
        if col not in s:s[col]=np.nan
    if len(s)!=len(models) or s.duplicated(KEY).any():raise ValueError("Scale model membership")
    u.csv(a.out/"model_scale_audit.csv.gz",s)
    d=d.merge(s[KEY+["status","surface_norm_njy","bolometric_fraction"]],on=KEY,validate="many_to_one",how="left")
    if d.status.isna().any():raise ValueError("Missing draw status")
    ok=d.status.eq("SCALE_VERIFIED");d["R_over_d_squared"]=np.nan;d.loc[ok,"R_over_d_squared"]=d.loc[ok,"amplitude_njy"]/d.loc[ok,"surface_norm_njy"]
    d["distance_pc_per_Rjup"]=R_jup.value/pc.value/np.sqrt(d.R_over_d_squared)
    if not np.isfinite(d.loc[ok,"distance_pc_per_Rjup"]).all():raise ValueError("Invalid distance")
    u.csv(a.out/"posterior_scale_draws.csv.gz",d)
    rows=[]
    for (cid,sc),h in d.groupby(["candidate_id","scenario"]):
        x=h.loc[h.status.eq("SCALE_VERIFIED"),"distance_pc_per_Rjup"]
        rec={"candidate_id":int(cid),"computed_scenario":sc,"n_bands":int(h.n_bands.iloc[0]),"n_draws":len(h),"n_verified_draws":len(x),"verified_draw_fraction":len(x)/len(h),
             "status":"SCALE_SUBSET_ONLY" if 0<len(x)<len(h) else "ALL_SAMPLED_SCALES_VERIFIED" if len(x)==len(h) else "NO_VERIFIED_SCALE"}
        # Quantiles of subset only; not a full marginal when support is missing.
        for tag,v in zip(["q025","q16","q50","q84","q975"],np.quantile(x,[.025,.16,.5,.84,.975]) if len(x) else [np.nan]*5):rec["distance_pc_per_Rjup_subset_"+tag]=float(v)
        rows.append(rec)
    q=pd.DataFrame(rows);u.csv(a.out/"distance_scale_unique_contexts.csv",q)
    full=alias.merge(q,on=["candidate_id","computed_scenario"],validate="many_to_one",how="left")
    if len(full)!=636 or full.n_draws.isna().any():raise ValueError("Alias membership")
    masked=q[q.computed_scenario.eq("legacy_flag_sensitivity")].copy()
    masked["scenario"]="legacy_flag_sensitivity"
    full=pd.concat([full,masked],ignore_index=True)
    u.csv(a.out/"distance_scale_all_scenarios.csv",full)
    # Keep all 212 candidates and use the flagged mask only as a named
    # sensitivity view. All other contexts remain available.
    primary=full[full.scenario.eq("nircam_legacy_review")].copy()
    primary["context_policy"]="richest_review_unmasked"
    sens=pd.concat([primary[~primary.candidate_id.isin(masked.candidate_id)],masked.assign(context_policy="flag_mask_sensitivity")],ignore_index=True)
    if primary.candidate_id.nunique()!=212 or sens.candidate_id.nunique()!=212:raise ValueError("Duplicated candidate in output")
    if len(primary)!=212 or len(sens)!=212:raise ValueError("Frozen candidate sample changed")
    u.csv(a.out/"distance_scale_212_review.csv",primary)
    u.csv(a.out/"distance_scale_212_flag_sensitivity.csv",sens)
    by=s.groupby(["family","status"]).size().rename("unique_models").reset_index()
    draws=d.groupby(["family","status"]).size().rename("posterior_draws").reset_index()
    u.csv(a.out/"family_scale_coverage.csv",by.merge(draws,on=["family","status"],validate="one_to_one"))
    if not ok.any():raise ValueError("No verified absolute scales")
    return {"candidates":212,"unique_models":len(s),"draws":len(d),"verified_models":int(s.status.eq("SCALE_VERIFIED").sum()),"verified_draws":int(ok.sum()),
            "contexts":len(q),"sources_with_any_verified_scale_in_richest_review":int(primary.n_verified_draws.gt(0).sum()),
            "sources_with_all_sampled_scales_verified_in_richest_review":int(primary.n_verified_draws.eq(256).sum()),
            "note":"Only 256 draws per context for equal-family prior; subset quantiles are conditional on verified sampled models. No physical radius prior, full distance posterior, mass/age inference or candidate approval."}
def main():
    p=argparse.ArgumentParser();p.add_argument("--bd",type=Path);p.add_argument("--self-test",action="store_true");a=p.parse_args()
    selftest()
    if a.self_test:return
    if not a.bd:p.error("--bd required")
    a.out=a.bd/"results/sed07b_scale_v1";a.out.mkdir(parents=True,exist_ok=True)
    info={"stage":"SED07b","status":"RUNNING"};report(a,info)
    try:info.update(status="COMPLETE_WITH_REVIEW",result=run(a))
    except Exception as e:
        info.update(status="FAILED",error=type(e).__name__+": "+str(e));(a.out/"error.txt").write_text(traceback.format_exc(),encoding="utf-8");traceback.print_exc()
    finally:report(a,info);say(json.dumps(info,indent=2))
    if info["status"]=="FAILED":raise SystemExit(1)
if __name__=="__main__":main()
