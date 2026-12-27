#!/usr/bin/env python3
"""SED06a: reuse the NIRCam bootstrap; calibrate only the 145 new legacy
contexts and build a 212-source evidence table. No new photometric approval.
Nominal AIC, conditional AIC and plug-in prediction risk are distinct.
"""
import argparse, json, traceback, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import bd_sed04c_repair_v3 as u
import bd_sed04b_extra_bands as ext
import bd_sed03b_repair_screen as screen
import bd_sed05d_full_jwst_review as jwst
import bd_sed05e_search_calibration as stat

OLD=list(jwst.OLD)
LEGACY=["HST-F814W","UVISTA-Y","UVISTA-J","UVISTA-H","UVISTA-KS"]
BANDS=[b for b in jwst.BANDS if b!="F770W"]+LEGACY
CLASSES=sorted(jwst.CLASSES)
BD="BD_atmosphere"
BASE="nircam_review"
NEW="nircam_legacy_review"
SEED=604171
HASH={
 "best_by_class_212.csv":"6c8ff98c7f586617640b7fcca1e852daa7b6a0901668ffd674ea370be9ab98d5",
 "new_best_by_family.csv":"c7b564260f8ed100943a2beea9f7a5dbb5e054c01787268a2b108c25b934b13b",
 "legacy_photometry_review.csv":"6aced912ed0b72060ede8e341aacbc19108494f4284d99d1789f7fc879589ea3",
 "extension_manifest.csv":"d1a0d341c3cc22992109bff23556f6eb15f933bbcb6a32932d6f61a0fd02dfe1",
 "nircam_bootstrap_baseline.csv":"381dc0778ea3b269e3c4d908ac19b014a673c55688a7d1689a5eaad1bac45109",
 "family_nominal_aic_sensitivity.csv":"f8e32156f62d65747018e511e644b0f2d5e7de9aab2db5478e1b8a6f100b2a84",
 "review_photometry_185.csv":"e17054bd78d7ab80c4509a320ac01f8e1f233fe4e7366d19bbbd170165e1098d",
 "PM212_joint_all.csv":"ad267285ae7f49a9f0aed05d17a8cd170ce6acb3971c947acf87b43d04f63c63"}
def say(*x):print(*x,flush=True)
def read(p):
    u.verify(p,HASH[p.name]);return pd.read_csv(p)
def report(a,info):
    u.dump(a.out/"summary.json",info)
    dest=a.out/"review_sed06a_evidence.zip";tmp=dest.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
        for p in sorted(a.out.iterdir()):
            if p.is_file() and p.suffix in (".csv",".json",".txt") and p.name!="run.log":z.write(p,p.name)
    tmp.replace(dest)
def inputs(a):
    r=a.results;root=r/"sed05f_legacy_v1"
    best=read(root/"best_by_class_212.csv")
    family=read(root/"new_best_by_family.csv")
    oldboot=read(root/"nircam_bootstrap_baseline.csv")
    oldfam=read(r/"sed05e_search_v1/family_nominal_aic_sensitivity.csv")
    leg=read(root/"legacy_photometry_review.csv")
    jw=read(r/"sed05d_full_jwst_v1/review_photometry_185.csv")
    pm=read(r/"pm212_joint_all_v1/PM212_joint_all.csv")
    s=ext.unique_dir(r,"sed01_pm212_*","photometry_long_212.csv",screen.PHOT_SHA)
    p=s/"photometry_long_212.csv";u.verify(p,screen.PHOT_SHA);phot=pd.read_csv(p)
    ids=set(u.selected(a).candidate_id)
    if len(ids)!=212 or len(phot)!=848 or set(phot.candidate_id)!=ids or phot.duplicated(["candidate_id","band"]).any():raise ValueError("Frozen photometry mismatch")
    if len(best)!=2120 or best.duplicated(["scenario","candidate_id","source_class"]).any() or set(best.scenario)!={BASE,NEW} or set(best.source_class)!=set(CLASSES):raise ValueError("Unexpected class score table")
    if len(pm)!=212 or set(pm.candidate_id)!=ids or pm.candidate_id.duplicated().any():raise ValueError("PM membership mismatch")
    if len(oldboot)!=1060 or oldboot.duplicated(["candidate_id","source_class"]).any():raise ValueError("Baseline bootstrap membership")
    check=best[best.scenario.eq(BASE)].merge(oldboot,on=["candidate_id","source_class"],validate="one_to_one")
    if len(check)!=1060 or not np.allclose(check.chi2_x,check.chi2_y,atol=1e-8,rtol=1e-10) or not check.n_bands_x.eq(check.n_bands_y).all():raise ValueError("Baseline score mismatch")
    cal=jw[jw.source.eq("CAL")&jw.crosscal_supported.eq(True)].copy()
    l=leg[leg.use_in_legacy_sensitivity.eq(True)].copy()
    if len(cal)!=99 or cal.candidate_id.nunique()!=38 or len(l)!=723 or l.candidate_id.nunique()!=145:raise ValueError("Review membership changed")
    if l.legacy_epoch_status.eq("MOTION_REVIEW").any():raise ValueError("Moving source received legacy data")
    if l.approved_for_fit.astype(str).str.lower().ne("false").any() or cal.approved_for_fit.astype(str).str.lower().ne("false").any():raise ValueError("Review status changed")
    if len(family)!=4060 or set(family.candidate_id)!=set(l.candidate_id):raise ValueError("Legacy family fits incomplete")
    extra=pd.concat([cal,l],ignore_index=True)
    jwst.check_flux(extra)
    phot=phot[["candidate_id","band","flux_njy","corrected_error_catalog"]].copy()
    phot["error_njy"]=np.hypot(phot.corrected_error_catalog,.05*abs(phot.flux_njy))
    obs=pd.concat([phot[["candidate_id","band","flux_njy","error_njy"]],extra[["candidate_id","band","flux_njy","error_njy"]]],ignore_index=True)
    jwst.check_flux(obs)
    tasks=[]
    for cid,h in l.groupby("candidate_id",sort=True):
        q=best[(best.scenario==NEW)&(best.candidate_id==cid)]
        if len(q)!=5 or q.bands.nunique()!=1:raise ValueError("Inconsistent class band masks")
        bands=q.bands.iloc[0].split(";")
        o=obs[obs.candidate_id.eq(cid)].set_index("band")
        if set(bands)!=set(o.index) or len(bands)!=len(set(bands)) or not set(bands).issubset(BANDS):raise ValueError("Observed band membership mismatch")
        o=o.loc[bands]
        tasks.append((int(cid),bands,o.flux_njy.to_numpy(float),o.error_njy.to_numpy(float)))
    if len(tasks)!=145:raise ValueError("Incorrect number of new contexts")
    # Match the richest baseline context used by SED05f; all 28 families
    # (including unresolved custom spectra) remain in the nominal audit.
    fk=["candidate_id","source_class","family","subfamily"]
    oldfam=oldfam.sort_values("n_bands",kind="stable").drop_duplicates(fk,keep="last")
    if len(oldfam)!=212*28:raise ValueError("Missing nominal baseline families")
    v=oldfam.groupby(["candidate_id","source_class"],as_index=False).chi2.min().merge(check[["candidate_id","source_class","chi2_x"]],on=["candidate_id","source_class"],validate="one_to_one")
    if len(v)!=1060 or not np.allclose(v.chi2,v.chi2_x,atol=5e-6,rtol=1e-7):raise ValueError("Nominal baseline mismatch")
    oldfam["context"]=BASE;family["context"]=NEW
    u.csv(a.out/"input_legacy_contexts.csv",pd.DataFrame([{"candidate_id":cid,"bands":";".join(b),"n_bands":len(b)} for cid,b,_,_ in tasks]))
    return best,oldboot,pd.concat([oldfam,family],ignore_index=True),l,pm,tasks,sorted(ids)
def grid(a):
    # The prior loader writes diagnostics only in the new result directory.
    g=jwst.load_grid(a)
    root=a.results/"sed05f_legacy_v1"
    m=read(root/"extension_manifest.csv")
    old=jwst.read(a.results/"sed04d_fit_v1/input_grid_manifest.csv")
    j=m.merge(old,left_on=["library","input_file"],right_on=["library","file"],validate="one_to_one",suffixes=("","_old"))
    if len(j)!=len(m) or len(j)!=len(old) or not j.input_sha.eq(j.sha256_old).all() or not j.rows.eq(j.rows_old).all():raise ValueError("Legacy manifest mismatch")
    keys=g.groupby(["library","input_file"],sort=False).indices
    for b in LEGACY:g[b]=np.nan
    for i,r in enumerate(j.itertuples(index=False),1):
        if Path(r.extension_file).name!=r.extension_file:raise ValueError("Unsafe shard path")
        p=root/"parts"/r.extension_file;u.verify(p,r.sha256)
        t=pd.read_csv(p,usecols=["grid_row","status"]+LEGACY)
        if not t.status.eq("OK").all():raise ValueError("Incomplete legacy model shard")
        t=t.set_index("grid_row",verify_integrity=True)
        ix=keys[(r.library,r.input_file)]
        row=g.loc[ix,"grid_row"].to_numpy()
        if len(t)!=len(ix) or set(t.index)!=set(row):raise ValueError("Grid row mismatch")
        g.loc[ix,LEGACY]=t.loc[row,LEGACY].to_numpy(float)
        if i%100==0 or i==len(j):
            say("JOIN LEGACY",i,len(j));u.dump(a.out/"progress.json",{"phase":"join","done":i,"total":len(j)})
    if len(g)!=1311755 or not np.isfinite(g[BANDS].to_numpy(float)).all() or (g[BANDS].to_numpy(float)<0).any():raise ValueError("Invalid full grid")
    return {cl:g.loc[g.source_class.eq(cl),BANDS].to_numpy(float) for cl in CLASSES}
def simulate(a,mat,best,tasks):
    prior=best[best.scenario.eq(NEW)].set_index(["candidate_id","source_class"])
    parts=a.out/"parts";parts.mkdir(exist_ok=True);rows=[]
    for i,(cid,bands,y,s) in enumerate(tasks,1):
        ind=[BANDS.index(b) for b in bands];Y=y/s;nb=len(bands)
        sig={"cid":cid,"bands":bands,"y":y.tolist(),"s":s.tolist(),"reps":a.reps}
        def compute():
            rng=np.random.default_rng(np.random.SeedSequence([SEED,cid]))
            eps=rng.normal(size=(a.reps,nb));rec=[];penalties={}
            for cl in CLASSES:
                U,n=stat.prepare(mat[cl][:,ind],s)
                j,p,chi,fit=stat.search(U,Y[None,:])
                ch=float(chi[0]);mu=fit[0]
                if not np.isclose(ch,float(prior.loc[(cid,cl),"chi2"]),atol=5e-6,rtol=1e-7):raise ValueError("Legacy chi2 reconstruction mismatch")
                _,_,c,f=stat.search(U,mu+eps)
                pen=2*np.sum(eps*(f-mu),axis=1);penalties[cl]=pen
                opt=float(pen.mean());risk=nb+np.sum((f-mu)**2,axis=1)
                rec.append(dict(candidate_id=cid,scenario=NEW,source_class=cl,n_bands=nb,chi2=ch,conditional_AIC=ch+2,
                    optimism=opt,optimism_mcse=float(pen.std(ddof=1)/np.sqrt(a.reps)),effective_df_plugin=opt/2,
                    risk_score_plugin=ch+opt,mean_train_chi2=float(c.mean()),mean_test_expected_chi2=float(risk.mean()),
                    alternative_optimism=float((risk-c).mean()),replicates=a.reps,plugin_gof_tail=float((1+np.sum(c>=ch))/(a.reps+1)),
                    generating_amplitude_zero=bool(np.all(mu==0))))
                del U
            for r in rec:
                d=penalties[r["source_class"]]-penalties[BD]
                r["paired_margin_mcse_vs_BD"]=float(d.std(ddof=1)/np.sqrt(a.reps))
            return pd.DataFrame(rec)
        q=u.checkpoint(parts/f"context_{cid}.csv",sig,compute)
        if len(q)!=5 or set(q.source_class)!=set(CLASSES):raise ValueError("Incomplete calibration checkpoint")
        rows.append(q)
        say("CALIBRATE LEGACY",i,len(tasks),"bands",nb)
        u.dump(a.out/"progress.json",{"phase":"bootstrap","completed":i,"planned":len(tasks),"reps":a.reps})
        if i%20==0:report(a,{"stage":"SED06a","status":"RUNNING","completed":i,"planned":len(tasks)})
    t=pd.concat(rows,ignore_index=True)
    if len(t)!=725 or t.duplicated(["candidate_id","source_class"]).any():raise ValueError("Incomplete legacy calibration")
    u.csv(a.out/"legacy_search_optimism.csv",t)
    return t
def summaries(a,old,new,family,l,pm,ids):
    old=old.copy();old["scenario"]=BASE
    boots=pd.concat([old,new],ignore_index=True)
    if not np.isfinite(boots[["risk_score_plugin","optimism","chi2","optimism_mcse"]].to_numpy(float)).all():raise ValueError("Nonfinite bootstrap score")
    # Nominal AIC is explicitly a sensitivity calculation: unresolved custom
    # spectra have no adopted k; discrete template identities are unpenalized.
    u.csv(a.out/"nominal_family_sensitivity.csv",family[["context","candidate_id","source_class","family","subfamily","n_bands","chi2","nominal_k","nominal_role","nominal_AIC_minus_constant","nominal_AICc_formula_only","aicc_defined"]])
    nom=family[family.nominal_AIC_minus_constant.notna()].sort_values(["nominal_AIC_minus_constant","family","subfamily"],kind="stable").drop_duplicates(["context","candidate_id","source_class"])
    lookup={k:g.set_index("source_class") for k,g in nom.groupby(["context","candidate_id"])}
    context=[]
    for (sc,cid),q in boots.groupby(["scenario","candidate_id"],sort=True):
        q=q.set_index("source_class");bd=q.loc[BD];other=q.drop(index=BD)
        x=other.risk_score_plugin.idxmin();ch=other.chi2.idxmin()
        n=lookup[(sc,cid)]
        if set(n.index)!=set(CLASSES) or not n.n_bands.eq(bd.n_bands).all():raise ValueError("Nominal class coverage mismatch")
        # Bound for old contexts; paired Monte Carlo standard error for new.
        mc=float(other.loc[x,"paired_margin_mcse_vs_BD"]) if sc==NEW else float(bd.optimism_mcse+other.loc[x,"optimism_mcse"])
        delta=float(other.loc[x,"risk_score_plugin"]-bd.risk_score_plugin)
        dchi=float(other.loc[ch,"chi2"]-bd.chi2)
        nbd=n.loc[BD];nother=n.drop(index=BD);nx=nother.nominal_AIC_minus_constant.idxmin()
        context.append(dict(scenario=sc,candidate_id=int(cid),n_bands=int(bd.n_bands),
            conditional_winner=BD if dchi>1e-8 else ch if dchi< -1e-8 else "TIE",
            conditional_delta_BD=dchi,BD_chi2=float(bd.chi2),
            nominal_winner=n.nominal_AIC_minus_constant.idxmin(),
            nominal_delta_BD=float(nother.loc[nx,"nominal_AIC_minus_constant"]-nbd.nominal_AIC_minus_constant),
            nominal_BD_family=nbd.family,nominal_BD_subfamily=nbd.subfamily,nominal_BD_k=nbd.nominal_k,
            nominal_best_competitor=nx,nominal_competitor_family=nother.loc[nx,"family"],
            risk_winner=BD if delta>1e-8 else x if delta< -1e-8 else "TIE",
            risk_delta_BD=delta,risk_best_competitor=x,risk_margin_mcse=mc,
            risk_margin_mcse_method="paired" if sc==NEW else "sum_upper_bound",
            risk_margin_exceeds_2MCSE=abs(delta)>2*mc,BD_plugin_gof_tail=float(bd.plugin_gof_tail),
            BD_gof_review=bool(bd.plugin_gof_tail<.05),replicates=int(bd.replicates)))
    ctx=pd.DataFrame(context)
    if len(ctx)!=357:raise ValueError("Missing evidence contexts")
    u.csv(a.out/"context_evidence.csv",ctx)
    # Preserve each scenario on equal sample membership, reusing the baseline
    # only where no additional observations are admitted in that scenario.
    legacy_state=l.groupby("candidate_id").legacy_epoch_status.first()
    if len(legacy_state)!=145:raise ValueError("Legacy source status mismatch")
    baseline=ctx[ctx.scenario.eq(BASE)].set_index("candidate_id",verify_integrity=True)
    rich=ctx[ctx.scenario.eq(NEW)].set_index("candidate_id",verify_integrity=True)
    if set(baseline.index)!=set(ids) or set(rich.index)!=set(legacy_state.index):raise ValueError("Evidence sample mismatch")
    sets={BASE:set(),"legacy_all_review":set(rich.index),
          "legacy_measured_motion_not_significant":set(legacy_state[legacy_state.eq("NO_SIGNIFICANT_MEASURED_MOTION")].index)}
    full=[]
    for sc,which in sets.items():
        q=pd.concat([baseline.loc[~baseline.index.isin(which)],rich.loc[rich.index.isin(which)]])
        q["selected_context"]=q.scenario;q["scenario"]=sc
        full.append(q.reset_index())
    allctx=pd.concat(full,ignore_index=True)
    u.csv(a.out/"all_scenario_evidence_212.csv",allctx)
    c=[]
    for sc,q in allctx.groupby("scenario"):
        if len(q)!=212 or q.candidate_id.nunique()!=212:raise ValueError("Scenario changed frozen sample")
        for metric in ["conditional","nominal","risk"]:
            d=q[metric+"_delta_BD"]
            counts=q[metric+"_winner"].value_counts()
            for winner,n in counts.items():c.append(dict(scenario=sc,metric=metric,winner=winner,n=int(n)))
            for threshold in [2,6,10]:
                c.append(dict(scenario=sc,metric=metric,winner="BD_DELTA_GE_"+str(threshold),n=int(d.ge(threshold).sum())))
    u.csv(a.out/"scenario_counts.csv",pd.DataFrame(c))
    # Object-level evidence, not a threshold-based confirmed-BD catalog.
    table=baseline.drop(columns="scenario").add_prefix("nircam_").join(rich.drop(columns="scenario").add_prefix("legacy_"),how="left")
    table["legacy_epoch_status"]=legacy_state.reindex(table.index)
    table["has_legacy_review"]=table.index.isin(rich.index)
    table["risk_BD_preferred_in_all_available_contexts"]=(table.nircam_risk_delta_BD>0)&(~table.has_legacy_review|table.legacy_risk_delta_BD.gt(0))
    table["risk_BD_delta_min_available_contexts"]=table[["nircam_risk_delta_BD","legacy_risk_delta_BD"]].min(axis=1)
    table["legacy_changes_risk_winner"]=table.has_legacy_review&table.nircam_risk_winner.ne(table.legacy_risk_winner)
    table["photometry_approved_beyond_original_four"]=False
    pmcols=[k for k in ["candidate_id","gls_status","diagnostic_grade","audit_class","fit_type","grade","baseline_year","mu_e","mu_n","mu_total","z","z20","z10","mu_total20"] if k in pm]
    table=table.reset_index().merge(pm[pmcols].rename(columns={k:"pm_"+k for k in pmcols if k!="candidate_id"}),on="candidate_id",validate="one_to_one")
    if len(table)!=212 or set(table.candidate_id)!=set(ids):raise ValueError("Candidate evidence membership changed")
    u.csv(a.out/"candidate_evidence_212.csv",table)
    u.csv(a.out/"class_search_scores_all_contexts.csv",boots)
    return {"n_candidates":212,"legacy_contexts":len(rich),"reused_nircam_contexts":len(baseline),
            "legacy_unconstrained_motion_sources":int(legacy_state.eq("MOTION_UNCONSTRAINED").sum()),
            "risk_BD_all_available_contexts":int(table.risk_BD_preferred_in_all_available_contexts.sum()),
            "risk_BD_delta_ge10_all_available_contexts":int(table.risk_BD_delta_min_available_contexts.ge(10).sum()),
            "scenario_counts":c,"note":"No new photometric approval or physical confirmation. Nominal AIC excludes unresolved custom spectra and does not penalize discrete template identity; plug-in risk is not standard AIC. Same-grid Gaussian bootstrap only. MIRI excluded."}
def selftest():
    stat.selftest()
    assert len(BANDS)==len(set(BANDS))==20
    say("PASS 20-band identity and inherited likelihood tests")
def main():
    p=argparse.ArgumentParser();p.add_argument("--bd",type=Path);p.add_argument("--reps",type=int,default=128);p.add_argument("--self-test",action="store_true");a=p.parse_args()
    selftest()
    if a.self_test:return
    if not a.bd or not 32<=a.reps<=256:p.error("--bd and 32-256 replicates required")
    a.results=a.bd/"results";a.out=a.results/"sed06a_evidence_v1";a.out.mkdir(parents=True,exist_ok=True)
    info={"stage":"SED06a","status":"RUNNING"};report(a,info)
    try:
        prov={"code_sha":u.sha(Path(__file__)),"grid_helper_sha":u.sha(Path(jwst.__file__)),
              "bootstrap_helper_sha":u.sha(Path(stat.__file__)),"utility_sha":u.sha(Path(u.__file__)),
              "inputs":HASH,"grid_inputs":jwst.HASH,"phot_sha":screen.PHOT_SHA,"seed":SEED,"replicates":a.reps,
              "policy":"legacy review only; no approval; nominal and bootstrap scores distinct; MIRI excluded"}
        pp=a.out/"provenance.json"
        if pp.exists() and u.readj(pp)!=prov:raise ValueError("Provenance changed")
        u.dump(pp,prov)
        best,old,nom,l,pm,tasks,ids=inputs(a)
        mat=grid(a);new=simulate(a,mat,best,tasks);del mat
        info.update(status="COMPLETE_WITH_REVIEW",result=summaries(a,old,new,nom,l,pm,ids))
    except Exception as e:
        info.update(status="FAILED",error=type(e).__name__+": "+str(e));(a.out/"error.txt").write_text(traceback.format_exc(),encoding="utf-8");traceback.print_exc()
    finally:report(a,info);say(json.dumps(info,indent=2))
    if info["status"]=="FAILED":raise SystemExit(1)
if __name__=="__main__":main()
