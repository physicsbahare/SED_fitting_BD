#!/usr/bin/env python3
"""SED07c: cached scale correction and evolutionary support for all 212.
No spectral re-integration, refit, or modification of earlier results.
Leggett scaling is a sensitivity scenario, not a release-specific confirmation.
Evolutionary windows are compatibility diagnostics, not an age/mass posterior.
"""
import argparse,hashlib,json,traceback,zipfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
PC=3.085677581491367e16
RSUN=6.957e8
RJUP=7.1492e7
FACTOR=(10*PC/(.1*RSUN))**2
KEY=["library","input_file","grid_row"]
HASH={"model_scale_audit.csv.gz":"f3d33e2a6f676c66211c0c6955828242147f5a2f8738aaf29164302afeecd6d6",
"posterior_scale_draws.csv.gz":"6cca09a8741220e195400ca6b7c59461e5ef328cc4f0b233f3c4646ba0da0023",
"distance_scale_all_scenarios.csv":"2090e3304a890d8efac30e1a4079270d586dbcfd4ab2c37c17a72373efac677b"}
REFS={"ATMO2020pp_Meisner":"https://github.com/kevinhainline/NIFTY/blob/main/src/nifty/build_model.py (reviewed Git blob e4c67857141474a28cab3f43e31ce806db8ed01b; build_atmo2020: R=0.1 Rsun, d=10 pc)",
"LOWZ":"https://github.com/kevinhainline/NIFTY/blob/main/src/nifty/build_model.py (same blob; build_lowz reads surface flux W/m2/m without geometric dilution)",
"Morley2012":"https://svo2.cab.inta-csic.es/svo/theory/newov2/index.php (Morley 2012 in stellar surface-flux models)",
"ATMO2020_original":"https://www.stsci.edu/hst/instrumentation/reference-data-for-calibration-and-tools/astronomical-catalogs/atmo-2020-atmosphere-models",
"ATMO2020pp_Leggett":"Numerically consistent with Meisner reference geometry; exact release-specific convention pending; sensitivity only."}
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def dump(p,x):
    p=Path(p);t=p.with_name(p.name+".tmp");t.write_text(json.dumps(x,indent=2,default=str)+"\n");t.replace(p)
def csv(p,x):
    p=Path(p);t=p.with_name(p.name+".tmp");x.to_csv(t,index=False,compression="gzip" if p.suffix==".gz" else None);t.replace(p)
def say(*x):print(*x,flush=True)
def report(a,info):
    dump(a.out/"summary.json",info)
    p=a.out/f"review_sed07c_{a.mode}.zip";tmp=p.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
        for q in sorted(a.out.iterdir()):
            if q.is_file() and q.suffix in (".csv",".gz",".json",".txt") and q.name not in ("run.log","exit_code.txt"):z.write(q,q.name)
    tmp.replace(p)
def inputs(a):
    root=a.bd/"results/sed07b_scale_v1"
    for k,h in HASH.items():
        if sha(root/k)!=h:raise ValueError("Input hash changed: "+k)
    m=pd.read_csv(root/"model_scale_audit.csv.gz")
    d=pd.read_csv(root/"posterior_scale_draws.csv.gz")
    aliases=pd.read_csv(root/"distance_scale_all_scenarios.csv")[["candidate_id","scenario","computed_scenario"]]
    if len(m)!=18011 or m.duplicated(KEY).any() or len(d)!=104960 or d.duplicated(["candidate_id","scenario","draw"]).any() or d.candidate_id.nunique()!=212:raise ValueError("Frozen membership mismatch")
    if len(aliases)!=651 or aliases.duplicated(["candidate_id","scenario"]).any():raise ValueError("Alias membership mismatch")
    if not d.groupby(["candidate_id","scenario"]).size().eq(256).all():raise ValueError("Unexpected draw counts")
    if not np.isfinite(d.amplitude_njy).all() or (d.amplitude_njy<=0).any():raise ValueError("Invalid amplitude")
    return m,d,aliases
def classify(m):
    m=m.copy()
    atmo=m.family.isin(["ATMO2020pp_Meisner","ATMO2020pp_Leggett"])
    m["geometry_factor"]=np.where(atmo,FACTOR,1.)
    m["corrected_bolometric_fraction"]=m.bolometric_fraction*m.geometry_factor
    m["candidate_surface_norm_njy"]=m.surface_norm_njy_candidate*m.geometry_factor
    old=m.status.eq("SCALE_VERIFIED")
    # Preserve prior verified scales, including finite wavelength coverage.
    if not np.allclose(m.loc[old,"surface_norm_njy"],m.loc[old,"candidate_surface_norm_njy"],rtol=1e-12,atol=0):raise ValueError("Old verified norm mismatch")
    ready=m.status.isin(["COVERAGE_REVIEW","CONVENTION_REVIEW"]) & m.corrected_bolometric_fraction.between(.8,1.2) & np.isfinite(m.candidate_surface_norm_njy) & m.candidate_surface_norm_njy.gt(0)
    direct=ready&m.family.isin(["ATMO2020pp_Meisner","LOWZ","Morley2012","ATMO2020_original"])
    leg=ready&m.family.eq("ATMO2020pp_Leggett")
    m["scale_role"]=np.select([old,direct,leg],["PRIOR_VERIFIED","DOCUMENTED_CONVENTION","LEGGETT_GEOMETRY_SENSITIVITY"],default="UNRESOLVED")
    m["direct_norm_njy"]=m.candidate_surface_norm_njy.where(old|direct)
    m["extended_norm_njy"]=m.candidate_surface_norm_njy.where(old|direct|leg)
    m["partial_energy_coverage_review"]=old&m.bolometric_fraction.lt(.8)
    return m
def distances(m,d):
    x=d.drop(columns=["surface_norm_njy","bolometric_fraction","R_over_d_squared","distance_pc_per_Rjup"],errors="ignore").merge(
      m[KEY+["family","path","teff_K","scale_role","direct_norm_njy","extended_norm_njy","partial_energy_coverage_review"]],on=KEY,suffixes=("","_model"),validate="many_to_one",how="left")
    if len(x)!=len(d) or x.scale_role.isna().any() or not x.family.eq(x.family_model).all() or not x.path.eq(x.path_model).all() or not np.allclose(x.teff_K,x.teff_K_model):raise ValueError("Model draw identity mismatch")
    x=x.drop(columns=["family_model","path_model","teff_K_model"])
    for mode in ("direct","extended"):
        x[mode+"_distance_pc_per_Rjup"]=RJUP/PC*np.sqrt(x[mode+"_norm_njy"]/x.amplitude_njy)
    return x
def summarize(x,aliases):
    rows=[]
    for (cid,sc),g in x.groupby(["candidate_id","scenario"]):
        for policy in ("direct","extended"):
            v=g[policy+"_distance_pc_per_Rjup"].dropna().to_numpy()
            rec=dict(candidate_id=int(cid),computed_scenario=sc,scale_policy=policy,n_bands=int(g.n_bands.iloc[0]),n_draws=len(g),n_valid=len(v),valid_fraction=len(v)/len(g))
            for k,q in zip(["q025","q16","q50","q84","q975"],np.quantile(v,[.025,.16,.5,.84,.975]) if len(v) else [np.nan]*5):rec["distance_pc_per_Rjup_subset_"+k]=float(q)
            rows.append(rec)
    s=pd.DataFrame(rows)
    full=aliases.merge(s,on=["candidate_id","computed_scenario"],validate="many_to_many")
    if len(full)!=1302 or full.duplicated(["candidate_id","scenario","scale_policy"]).any():raise ValueError("Summary membership mismatch")
    return full
def scale(a):
    m,d,aliases=inputs(a);m=classify(m);x=distances(m,d);full=summarize(x,aliases)
    csv(a.out/"corrected_model_scale_audit.csv.gz",m)
    csv(a.out/"corrected_scale_draws.csv.gz",x)
    csv(a.out/"distance_scale_all_scenarios.csv",full)
    rich=full[full.scenario.eq("nircam_legacy_review")].copy()
    if len(rich)!=424:raise ValueError("Missing review contexts")
    csv(a.out/"distance_scale_212_review.csv",rich)
    f=x.groupby(["family","scale_role"]).size().rename("posterior_draws").reset_index()
    csv(a.out/"scale_coverage_by_family.csv",f)
    dump(a.out/"convention_references.json",REFS)
    counts={}
    for p in ("direct","extended"):
        z=rich[rich.scale_policy.eq(p)]
        counts[p]=dict(valid_models=int(m[p+"_norm_njy"].notna().sum()),valid_draws=int(x[p+"_distance_pc_per_Rjup"].notna().sum()),sources_any=int(z.n_valid.gt(0).sum()),sources_all=int(z.n_valid.eq(256).sum()),sources_at_least_90pct=int(z.valid_fraction.ge(.9).sum()))
    say("SCALE COUNTS",counts)
    dump(a.out/"progress.json",{"phase":"scale","done":len(m),"total":len(m)})
    return dict(candidates=212,unique_models=len(m),draws=len(x),counts=counts,old_verified_low_energy_models=int(m.partial_energy_coverage_review.sum()),note="Fixed reference radius; sampled supported subsets only. Extended adds unconfirmed Leggett geometry. Old verified finite coverage retained and separately flagged.")
def tracks(a):
    # Import only in the evolution worker: scale mode needs numpy/pandas only.
    import bd_sed06f_evolution_review_v2 as ev
    root=a.bd/"results/sed07c_scale_v1"
    info=json.loads((root/"summary.json").read_text())
    if info.get("status")!="COMPLETE_WITH_REVIEW":raise ValueError("Run scale first")
    m=pd.read_csv(root/"corrected_model_scale_audit.csv.gz")
    x=pd.read_csv(root/"corrected_scale_draws.csv.gz")
    _,_,aliases=inputs(a)
    if len(m)!=18011 or m.duplicated(KEY).any() or len(x)!=104960:raise ValueError("Corrected scale membership")
    commit=ev.rev(a);tables={};receipts={};cache={};rows=[]
    supported={"Flame_Skimmer","Elf_Owl","ATMO2020_CEQ","ATMO2020_NEQ_weak","ATMO2020_NEQ_strong"}
    for i,r in enumerate(m.itertuples(index=False),1):
        rec={k:getattr(r,k) for k in KEY}
        rec.update(family=r.family,teff_K=r.teff_K,track_status="NO_MATCHED_TRACK_IMPLEMENTED",track_role="",table="")
        if r.family in supported:
            try:
                grav,mh,co,chem,key,role=ev.atmosphere(SimpleNamespace(best_family=r.family,path=r.path,teff_K=r.teff_K))
                lg=float(np.log10(grav*100))
                rec.update(logg_cgs=lg,metallicity=mh,co_relative=co,track_role=role,table=key)
                if key is None:
                    rec["track_status"]="NO_MATCHED_COMPOSITION"
                else:
                    if key not in tables:
                        try:
                            p=ev.get(a,commit,key);t=ev.table(p,key)
                            t=t[t.identity_ok&t.age.le(13.8)].copy()
                            if t.empty:raise ValueError("No validated ages within universe age")
                            tables[key]=(t,None)
                            receipts[key]={"sha256":sha(p),"validated_rows":len(t)}
                        except Exception as ex:tables[key]=(None,type(ex).__name__+": "+str(ex))
                        say("TRACK TABLE",key,"OK" if tables[key][1] is None else tables[key][1])
                    t,err=tables[key]
                    if err:rec.update(track_status="TABLE_REVIEW",reason=err)
                    else:
                        ck=(key,float(r.teff_K),lg)
                        if ck not in cache:
                            z={}
                            for label,dt,dg in [("narrow",25.,.125),("wide",50.,.25)]:
                                h=t[(t.Teff-r.teff_K).abs().le(dt)&(t.logg-lg).abs().le(dg)]
                                for suffix,v in [("",h),("_age_ge_0p1Gyr",h[h.age.ge(.1)])]:
                                    prefix=label+suffix
                                    z[prefix+"_n"]=len(v)
                                    for k in ("mass","age","radius"):
                                        z[prefix+"_"+k+"_min"]=float(v[k].min()) if len(v) else np.nan
                                        z[prefix+"_"+k+"_max"]=float(v[k].max()) if len(v) else np.nan
                            cache[ck]=z
                        rec.update(cache[ck])
                        rec["track_status"]="NEARBY_TRACK_SAMPLES" if rec["wide_n"]>0 else "NO_NEARBY_TRACK_SAMPLE"
            except Exception as ex:rec.update(track_status="METADATA_REVIEW",reason=type(ex).__name__+": "+str(ex))
        rows.append(rec)
        if i%250==0 or i==len(m):
            say("TRACK SUPPORT",i,len(m));dump(a.out/"progress.json",{"phase":"tracks","done":i,"total":len(m)})
    t=pd.DataFrame(rows)
    if not receipts:raise RuntimeError("No evolutionary tables validated")
    if len(t)!=len(m) or t.duplicated(KEY).any():raise ValueError("Track model membership")
    csv(a.out/"evolution_model_support.csv.gz",t)
    dump(a.out/"table_receipts.json",receipts)
    y=x.merge(t.drop(columns=["family","teff_K"]),on=KEY,validate="many_to_one")
    for p in ("direct","extended"):
        for k in ("narrow","wide","wide_age_ge_0p1Gyr"):
            for b in ("min","max"):
                y[f"{p}_{k}_distance_pc_{b}"]=y[p+"_distance_pc_per_Rjup"]*y[k+"_radius_"+b]
    csv(a.out/"posterior_draw_track_support.csv.gz",y)
    result=[]
    for (cid,sc),h in y.groupby(["candidate_id","scenario"]):
        row=dict(candidate_id=int(cid),computed_scenario=sc,n_draws=len(h),
                 n_same_grid_wide=int((h.track_role.eq("SAME_GRID")&h.wide_n.gt(0)).sum()),
                 n_proxy_wide=int((h.track_role.eq("FLAME_SKIMMER_PROXY_FOR_ELF_OWL")&h.wide_n.gt(0)).sum()),
                 n_narrow=int(h.narrow_n.gt(0).sum()),n_wide=int(h.wide_n.gt(0).sum()),n_wide_age_ge_0p1Gyr=int(h.wide_age_ge_0p1Gyr_n.gt(0).sum()))
        for p in ("direct","extended"):
            row["n_"+p+"_wide_distance_envelope"]=int(h[p+"_wide_distance_pc_min"].notna().sum())
        result.append(row)
    s=aliases.merge(pd.DataFrame(result),on=["candidate_id","computed_scenario"],validate="many_to_one")
    if len(s)!=651:raise ValueError("Track summary membership")
    csv(a.out/"evolution_support_all_scenarios.csv",s)
    rich=s[s.scenario.eq("nircam_legacy_review")]
    if len(rich)!=212:raise ValueError("Missing candidates")
    csv(a.out/"evolution_support_212_review.csv",rich)
    return dict(candidates=212,unique_models=len(t),tables_validated=len(receipts),model_status_counts=t.track_status.value_counts().to_dict(),sources_with_any_wide_track_support=int(rich.n_wide.gt(0).sum()),sources_with_any_direct_distance_envelope=int(rich.n_direct_wide_distance_envelope.gt(0).sum()),note="Discrete nearby samples only; all models retained. Elf Owl proxy separate. 100 Myr sensitivity not a population prior. Other families not mapped in this stage. No mass-age posterior, no extrapolation.")
def selftest():
    assert np.isclose(FACTOR,1.96724e19,rtol=1e-5)
    z=pd.DataFrame({"family":["ATMO2020pp_Meisner","ATMO2020pp_Leggett","LOWZ","LOWZ"],"status":["COVERAGE_REVIEW","COVERAGE_REVIEW","CONVENTION_REVIEW","ERROR_REVIEW"],"bolometric_fraction":[1/FACTOR,1/FACTOR,1.,1.3],"surface_norm_njy_candidate":[1.,1.,10.,10.],"surface_norm_njy":[np.nan]*4})
    q=classify(z)
    assert q.direct_norm_njy.notna().tolist()==[True,False,True,False]
    assert q.extended_norm_njy.notna().tolist()==[True,True,True,False]
    assert np.isclose(RJUP/PC*np.sqrt(1./(RJUP/PC/10)**2),10.)
    say("PASS documented geometry, scale policy, distance identity")
def main():
    p=argparse.ArgumentParser();p.add_argument("--bd",type=Path);p.add_argument("--assets",type=Path);p.add_argument("--mode",choices=["scale","tracks"]);p.add_argument("--self-test",action="store_true");a=p.parse_args()
    selftest()
    if a.self_test:return
    if not a.bd or not a.assets or not a.mode:p.error("--bd --assets --mode required")
    a.out=a.bd/"results"/f"sed07c_{a.mode}_v1";a.out.mkdir(parents=True,exist_ok=True)
    info={"stage":"SED07c","mode":a.mode,"status":"RUNNING"};report(a,info)
    try:
        prov={"code_sha":sha(Path(__file__)),"input_hashes":HASH,"geometry_factor":FACTOR,"new_energy_check":[.8,1.2],"references":REFS}
        if a.mode=="tracks":
            prov["scale_hashes"]={k:sha(a.bd/"results/sed07c_scale_v1"/k) for k in ["corrected_model_scale_audit.csv.gz","corrected_scale_draws.csv.gz"]}
        dump(a.out/"provenance.json",prov)
        info.update(status="COMPLETE_WITH_REVIEW",result=scale(a) if a.mode=="scale" else tracks(a))
    except Exception as exc:
        info.update(status="FAILED",error=type(exc).__name__+": "+str(exc));(a.out/"error.txt").write_text(traceback.format_exc());traceback.print_exc()
    finally:report(a,info);say(json.dumps(info,indent=2))
    if info["status"]=="FAILED":raise SystemExit(1)
if __name__=="__main__":main()
