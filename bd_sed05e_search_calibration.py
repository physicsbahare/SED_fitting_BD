#!/usr/bin/env python3
"""SED05e: nominal parameter audit and parametric search-optimism diagnostics.
Use frozen, hash-verified grids; no spectrum integration or new approvals.
The plug-in bootstrap is a local diagnostic, not a final AIC or population
contamination/completeness estimate. Fixed observational error assumption.
"""
import argparse, json, traceback, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import bd_sed05d_full_jwst_review as last
import bd_sed04c_repair_v3 as u

CLASSES=sorted(last.CLASSES)
OLD=list(last.OLD)
BANDS=list(last.BANDS)
SCENARIO="nircam_crosscal_supported"
VARIANT="dust_sensitivity"
INPUT_HASH="fdbec217293191e49cd857a50b6e464b09d281bffa5b59f5855f9f4d3d49a3e9"
PHOT_HASH="e17054bd78d7ab80c4509a320ac01f8e1f233fe4e7366d19bbbd170165e1098d"
SEED=560521
def say(*x):print(*x,flush=True)
def report(a,info):
    u.dump(a.out/"summary.json",info)
    dest=a.out/"review_sed05e_search.zip";tmp=dest.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
        for p in sorted(a.out.iterdir()):
            if p.is_file() and p.suffix in (".csv",".json",".txt") and p.name!="run.log":z.write(p,p.name)
    tmp.replace(dest)
def prepare(m,s):
    x=m/s[None,:]
    n=np.linalg.norm(x,axis=1)
    if not np.isfinite(x).all() or np.any(n<=0):raise ValueError("Invalid whitened model")
    return x/n[:,None],n
def search(U,Y,block=16384):
    # Y and U are whitened, each template in U is a unit vector.
    # Nonnegative scale means projection onto a ray, not a line.
    best=np.full(len(Y),-np.inf);ix=np.full(len(Y),-1,dtype=int)
    for i in range(0,len(U),block):
        p=np.maximum(U[i:i+block]@Y.T,0.)
        j=np.argmax(p,axis=0);v=p[j,np.arange(len(Y))]
        take=v>best;best[take]=v[take];ix[take]=i+j[take]
    if np.any(ix<0):raise ValueError("Empty model search")
    fit=U[ix]*best[:,None]
    chi=np.sum((Y-fit)**2,axis=1)
    return ix,best,chi,fit
def nominal_lookup(a):
    t=pd.read_csv(a.results/"sed05d_full_jwst_v1/previous_nominal_parameter_counts.csv")
    u.verify(a.results/"sed05d_full_jwst_v1/previous_nominal_parameter_counts.csv",last.HASH["nominal_parameter_counts.csv"])
    t=t[t.variant.isin(["both",VARIANT])]
    if t.duplicated(["family","subfamily","source_class"]).any():raise ValueError("Ambiguous nominal counts")
    return {(r.family,r.subfamily,r.source_class):r for r in t.itertuples()}
def nominal(key,lookup,n,chi):
    cl,fam,sub=key
    row=lookup.get((fam,sub,cl))
    k=np.nan;role="UNRESOLVED"
    if fam.startswith("ATMO2020pp") and sub.endswith("_custom"):
        role="CUSTOM_FIXED_SPECTRUM_CONDITIONAL_ONLY"
    elif fam.startswith("ATMO2020pp") and sub==fam and row is not None:
        # Reviewed standard filenames have three varying axes, with only the
        # two separately identified custom files excluded from these groups.
        if set(str(row.varied_axes).split(";"))!={"teff","logg","metallicity"} or int(row.unresolved_rows)!=1:
            raise ValueError("Unexpected standard ATMO audit")
        k=4.;role="PHYSICAL_NOMINAL"
    elif row is not None and np.isfinite(row.nominal_k) and int(row.unresolved_rows)==0:
        k=float(row.nominal_k)
        role="DISCRETE_TEMPLATE_CONDITIONAL" if int(row.discrete_template_count)>0 else "PHYSICAL_NOMINAL"
    val=chi+2*k if np.isfinite(k) else np.nan
    aicc=val+2*k*(k+1)/(n-k-1) if np.isfinite(k) and n>k+1 else np.nan
    return {"nominal_k":k,"nominal_role":role,"nominal_AIC_minus_constant":val,"nominal_AICc_formula_only":aicc,
            "aicc_defined":bool(np.isfinite(aicc))}
def contexts(a,phot,ids,extra):
    y=phot.pivot(index="candidate_id",columns="band",values="flux_njy").loc[ids,OLD]
    e=phot.pivot(index="candidate_id",columns="band",values="corrected_error_catalog").loc[ids,OLD]
    q=extra[(extra.source=="CAL")&extra.crosscal_supported].copy()
    if len(q)!=99 or q.candidate_id.nunique()!=38:raise ValueError("Supported CAL inventory mismatch")
    lookup={int(cid):h.set_index("band") for cid,h in q.groupby("candidate_id")}
    tasks=[]
    for cid0 in ids:
        cid=int(cid0)
        f=y.loc[cid].to_numpy(float);s=np.hypot(e.loc[cid].to_numpy(float),.05*abs(f))
        tasks.append((cid,"original_four",OLD,f,s))
        if cid in lookup:
            h=lookup[cid];add=[b for b in BANDS if b in h.index]
            if "F770W" in add or set(add)&set(OLD):raise ValueError("Unexpected new band")
            tasks.append((cid,SCENARIO,OLD+add,np.r_[f,h.loc[add,"flux_njy"].to_numpy(float)],np.r_[s,h.loc[add,"error_njy"].to_numpy(float)]))
    if len(tasks)!=250:raise ValueError("Unexpected context count")
    # Pilot is stratified by available band count only, not by observed winner.
    # Each source enters once at its richest NIRCam context.
    rich={t[0]:t for t in tasks};rng=np.random.default_rng(SEED)
    pilot=set()
    for lo,hi in [(4,4),(5,6),(7,15)]:
        pool=sorted(cid for cid,t in rich.items() if lo<=len(t[2])<=hi)
        for cid in rng.choice(pool,min(4,len(pool)),replace=False):
            t=rich[int(cid)];pilot.add((t[0],t[1]))
    u.csv(a.out/"pilot_contexts.csv",pd.DataFrame([{"candidate_id":c,"scenario":s,"n_bands":len(rich[c][2])} for c,s in sorted(pilot)]))
    return tasks,pilot
def selftest():
    U,n=prepare(np.array([[1.,2.,3.]]),np.ones(3))
    mu=20*U[0];rng=np.random.default_rng(44);eps=rng.normal(size=(8192,3))
    j,p,c,f=search(U,mu+eps)
    pen=2*np.sum(eps*(f-mu),axis=1)
    assert np.all(j==0) and abs(pen.mean()-2)<.15
    assert np.allclose(c,np.sum((mu+eps-f)**2,axis=1))
    j,p,c,f=search(U,-U)
    assert p[0]==0 and np.all(f==0) and np.isclose(c[0],1.)
    say("PASS: fixed-ray Gaussian optimism and nonnegative amplitude")
def run(a):
    root=a.results/"sed05d_full_jwst_v1"
    p=root/"best_by_class_212_all_scenarios.csv";u.verify(p,INPUT_HASH)
    prev=pd.read_csv(p)
    prev=prev[(prev.variant==VARIANT)&prev.scenario.isin(["original_four",SCENARIO])]
    if len(prev)!=212*2*5 or prev.duplicated(["candidate_id","scenario","source_class"]).any():raise ValueError("Prior score identity")
    prior=prev.set_index(["candidate_id","scenario","source_class"])
    u.verify(root/"review_photometry_185.csv",PHOT_HASH)
    # Reuse the exact validated loader and photometric policy from SED05d.
    phot,_,ids,extra,_,_=last.inputs(a)
    tasks,pilot=contexts(a,phot,ids,extra)
    look=nominal_lookup(a)
    prov={"code_sha":u.sha(Path(__file__)),"loader_sha":u.sha(Path(last.__file__)),
          "utilities_sha":u.sha(Path(u.__file__)),"prior_scores_sha":INPUT_HASH,
          "review_photometry_sha":PHOT_HASH,"grid_input_hashes":last.HASH,
          "variant":VARIANT,"scenario":SCENARIO,"replicates":a.reps,"seed":SEED,
          "pilot":"four contexts each at n=4,5-6,7+ if available; same-grid plug-in truth",
          "noise":"fixed adopted diagonal errors; independent Gaussian draws; not population selection"}
    pp=a.out/"provenance.json"
    if pp.exists() and u.readj(pp)!=prov:raise ValueError("Provenance changed")
    u.dump(pp,prov)
    g=last.load_grid(a)
    # Retain the model rows, not the individual spectrum files.
    matrices={};groups={}
    for cl in CLASSES:
        h=g[g.source_class.eq(cl)].reset_index(drop=True)
        matrices[cl]=h[BANDS].to_numpy(float)
        groups[cl]=[(key,sub.index.to_numpy()) for key,sub in h.groupby(["source_class","family","subfamily"],sort=True)]
    del g
    parts=a.out/"parts";parts.mkdir(exist_ok=True)
    allrows=[]
    for i,(cid,sc,bands,y,s) in enumerate(tasks,1):
        if not np.isfinite(y+s).all() or (s<=0).any():raise ValueError("Invalid observations")
        ind=[BANDS.index(b) for b in bands];Y=y/s;nb=len(bands)
        dopilot=(cid,sc) in pilot
        sig={"cid":cid,"scenario":sc,"bands":bands,"y":y.tolist(),"s":s.tolist(),"replicates":a.reps,"pilot":dopilot}
        def compute():
            # Independent Gaussian draws. Reuse across classes for paired comparisons.
            rng=np.random.default_rng(np.random.SeedSequence([SEED,cid,0 if sc=="original_four" else 1]))
            eps=rng.normal(size=(a.reps,nb))
            models={};truth={};rec=[]
            for cl in CLASSES:
                U,n=prepare(matrices[cl][:,ind],s)
                models[cl]=U
                pp=np.maximum(U@Y,0.)
                j=int(np.argmax(pp));mu=U[j]*pp[j];obschi=float(np.sum((Y-mu)**2))
                prior_chi=float(prior.loc[(cid,sc,cl),"chi2"])
                if not np.isclose(obschi,prior_chi,atol=5e-6,rtol=1e-7):raise ValueError("Prior chi2 reconstruction mismatch")
                truth[cl]=(mu,obschi)
                for key,idx in groups[cl]:
                    k=idx[int(np.argmax(pp[idx]))];ch=float(np.sum((Y-U[k]*pp[k])**2))
                    rec.append(dict(kind="family_nominal",candidate_id=cid,scenario=sc,source_class=cl,family=key[1],subfamily=key[2],
                                    n_bands=nb,chi2=ch,conditional_AIC=ch+2,
                                    **nominal(key,look,nb,ch)))
            for cl in CLASSES:
                mu,chi=truth[cl];sim=mu+eps
                _,_,c,fit=search(models[cl],sim)
                # Efron covariance identity: E[2 eps dot (fit-mu)] equals
                # expected out-of-sample minus training squared error.
                pen=2*np.sum(eps*(fit-mu),axis=1)
                risk=nb+np.sum((fit-mu)**2,axis=1)
                optimism=float(pen.mean())
                rec.append(dict(kind="class_bootstrap",candidate_id=cid,scenario=sc,source_class=cl,n_bands=nb,
                                chi2=chi,conditional_AIC=chi+2,optimism=optimism,
                                optimism_mcse=float(pen.std(ddof=1)/np.sqrt(a.reps)),
                                effective_df_plugin=optimism/2.,risk_score_plugin=chi+optimism,
                                mean_train_chi2=float(c.mean()),mean_test_expected_chi2=float(risk.mean()),
                                alternative_optimism=float((risk-c).mean()),replicates=a.reps,
                                plugin_gof_tail=float((1+np.sum(c>=chi))/(a.reps+1)),
                                generating_amplitude_zero=bool(np.all(mu==0))))
                if dopilot:
                    scores=[]
                    for other in CLASSES:
                        scores.append(c if other==cl else search(models[other],sim)[2])
                    ss=np.stack(scores);wins=np.argmin(ss,axis=0)
                    # Exact/near ties are ambiguous, not assigned to alphabetic first.
                    unique=(np.sort(ss,axis=0)[1]-np.sort(ss,axis=0)[0])>1e-8
                    for j,other in enumerate(CLASSES+["TIE"]):
                        count=int(np.sum(unique&(wins==j))) if other!="TIE" else int(np.sum(~unique))
                        rec.append(dict(kind="pilot_confusion",candidate_id=cid,scenario=sc,source_class=cl,
                                        predicted_class=other,n_bands=nb,n_wins=count,replicates=a.reps))
            return pd.DataFrame(rec)
        t=u.checkpoint(parts/f"{cid}_{sc}.csv",sig,compute)
        if len(t[t.kind.eq("class_bootstrap")])!=5:raise ValueError("Incomplete class bootstrap")
        allrows.append(t)
        u.dump(a.out/"progress.json",{"phase":"bootstrap","completed_contexts":i,"planned_contexts":len(tasks),"replicates_per_class":a.reps})
        say("CALIBRATE",i,len(tasks),"bands",nb,"pilot",dopilot)
        if i%25==0:report(a,{"stage":"SED05e","status":"RUNNING","completed_contexts":i,"planned_contexts":len(tasks)})
    t=pd.concat(allrows,ignore_index=True)
    f=t[t.kind.eq("family_nominal")].copy();b=t[t.kind.eq("class_bootstrap")].copy();p=t[t.kind.eq("pilot_confusion")].copy()
    if len(b)!=250*5 or b.duplicated(["candidate_id","scenario","source_class"]).any():raise ValueError("Incomplete bootstrap coverage")
    u.csv(a.out/"family_nominal_aic_sensitivity.csv",f)
    u.csv(a.out/"class_search_optimism.csv",b)
    u.csv(a.out/"pilot_confusion_by_context.csv",p)
    pc=p.groupby(["source_class","predicted_class"],as_index=False).n_wins.sum()
    pc["fraction"]=pc.n_wins/pc.groupby("source_class").n_wins.transform("sum")
    u.csv(a.out/"pilot_confusion_summary.csv",pc)
    q=b.groupby(["source_class","n_bands"]).agg(n_contexts=("candidate_id","size"),median_optimism=("optimism","median"),median_mcse=("optimism_mcse","median")).reset_index()
    u.csv(a.out/"optimism_by_class_bandcount.csv",q)
    # Local risk comparison is explicitly diagnostic, not a calibrated classifier.
    w=b.sort_values(["risk_score_plugin","source_class"]).drop_duplicates(["candidate_id","scenario"])
    u.csv(a.out/"plugin_risk_winners_diagnostic.csv",w)
    return {"contexts":250,"candidates":212,"class_bootstrap_rows":len(b),"replicates_per_class":a.reps,
            "pilot_contexts":len(pilot),"nominal_family_rows":len(f),"aicc_defined_rows":int(f.aicc_defined.eq(True).sum()),
            "note":"Plug-in local search optimism, fixed diagonal errors; same-grid pilot not survey contamination or completeness. NIRCam review only; MIRI excluded. No final AIC or candidate approval."}
def main():
    p=argparse.ArgumentParser();p.add_argument("--bd",type=Path);p.add_argument("--reps",type=int,default=64);p.add_argument("--self-test",action="store_true");a=p.parse_args()
    selftest()
    if a.self_test:return
    if not a.bd or not 32<=a.reps<=256:p.error("--bd and --reps 32-256 required")
    a.results=a.bd/"results";a.out=a.results/"sed05e_search_v1";a.out.mkdir(parents=True,exist_ok=True)
    info={"stage":"SED05e","status":"RUNNING"};report(a,info)
    try:
        result=run(a);info.update(status="COMPLETE_WITH_REVIEW",result=result)
    except Exception as exc:
        info.update(status="FAILED",error=type(exc).__name__+": "+str(exc));(a.out/"error.txt").write_text(traceback.format_exc(),encoding="utf-8");traceback.print_exc()
    finally:report(a,info);say(json.dumps(info,indent=2))
    if info["status"]=="FAILED":raise SystemExit(1)
if __name__=="__main__":main()
