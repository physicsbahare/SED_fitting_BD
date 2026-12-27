#!/usr/bin/env python3
"""External photometry flag sensitivity; reuse SED06d for unaffected sources.
No substitution, photometric approval, or population-classification claim.
"""
import argparse,json,traceback,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import bd_sed04c_repair_v3 as u
import bd_sed06a_evidence as ev
import bd_sed05e_search_calibration as stat
import bd_sed06d_flag_sensitivity as old
HASH={
"sed08b_photometry_v1/public_flux_comparison.csv":"78b6a29a622aa97f43417a9fdf603c8bd8262f1658dbd69d52307247932b65b9",
"sed08b_photometry_v1/legacy_original_quality_review.csv":"4bc110e7e4103f934bc8f6fdab9c9e4dd4ab2b99a311bebe02d284a080c40a7b",
"sed08b_photometry_v1/photometry_validation_212.csv":"f62c92b0511362758a509f6c9d5cd177bd72fefbb820213949d54f688e8ca61c",
"sed06d_flag_sensitivity_v1/flag_sensitivity_by_class.csv":"2275dabfbf49e37d3aca0c99ffdf33617d76bb33686af6d3479bf5a9c05d5e9b",
"sed06d_flag_sensitivity_v1/flag_sensitivity_212.csv":"2e85aa24c532986cf2f73f9b761b112b270c586a1b744ac43e3d2d5144166c9f"}
def say(*x):print(*x,flush=True)
def read(a,k):
    p=a.results/k;u.verify(p,HASH[k]);return pd.read_csv(p)
def masks(q,p):
    f=q.loc[old.flags(q),["candidate_id","band"]].drop_duplicates()
    g=p.loc[p.comparison_status.eq("METHOD_DISAGREEMENT_REVIEW"),["candidate_id","band"]].drop_duplicates()
    original=set(map(tuple,f.to_numpy()))
    external=set(map(tuple,g.to_numpy()))
    allpairs=original|external
    if not allpairs.issubset(set(map(tuple,q[["candidate_id","band"]].to_numpy()))):raise ValueError("Flag not present in legacy measurements")
    return original,external,allpairs
def selftest():
    # Validate deduplication and inheritance without touching real data.
    x={(1,"J"),(1,"H")};y={(1,"J"),(2,"Y")}
    assert len(x|y)==3 and len(y-x)==1
    say("PASS flag set arithmetic")
def run(a):
    q=read(a,"sed08b_photometry_v1/legacy_original_quality_review.csv")
    p=read(a,"sed08b_photometry_v1/public_flux_comparison.csv")
    qc=read(a,"sed08b_photometry_v1/photometry_validation_212.csv")
    orig,external,union=masks(q,p)
    if (len(orig),len(external),len(union))!=(31,15,42) or not old.flags(q).eq(q.independent_quality_review).all():raise ValueError("Frozen flag counts")
    lookup={}
    for cid,b in union:lookup.setdefault(cid,set()).add(b)
    changed=sorted({cid for cid,b in union-orig})
    if len(changed)!=5 or len(lookup)!=20 or len(union-orig)!=11:raise ValueError("New flag membership")
    u.csv(a.out/"combined_flag_ledger.csv",pd.DataFrame([dict(candidate_id=c,band=b,prior_flag=(c,b) in orig,external_method_disagreement=(c,b) in external,new_flag=(c,b) not in orig) for c,b in sorted(union)]))
    previous=read(a,"sed06d_flag_sensitivity_v1/flag_sensitivity_212.csv")
    classes=read(a,"sed06d_flag_sensitivity_v1/flag_sensitivity_by_class.csv")
    if len(previous)!=212 or previous.candidate_id.nunique()!=212 or len(classes)!=75 or classes.duplicated(["candidate_id","source_class"]).any():raise ValueError("Previous sample mismatch")
    if len(qc)!=212 or set(qc.candidate_id)!=set(previous.candidate_id):raise ValueError("QC membership")
    best,older,nom,leg,pm,tasks,ids=ev.inputs(a)
    if set(ids)!=set(previous.candidate_id):raise ValueError("Frozen IDs")
    todo=[t for t in tasks if t[0] in changed]
    if len(todo)!=5 or len({t[0] for t in todo})!=5:raise ValueError("Affected contexts not unique")
    mat=ev.grid(a);parts=a.out/"parts";parts.mkdir(exist_ok=True)
    prior=best[best.scenario.eq(ev.NEW)].set_index(["candidate_id","source_class"])
    rows=[]
    for i,(cid,bands,y,s) in enumerate(todo,1):
        keep=np.array([b not in lookup[cid] for b in bands]);ret=[b for b,k in zip(bands,keep) if k]
        if not set(ev.OLD).issubset(ret) or set(bands)-set(ret)!=lookup[cid]:raise ValueError("Unexpected band mask")
        idx0=[ev.BANDS.index(b) for b in bands];idx=[ev.BANDS.index(b) for b in ret]
        def compute():
            yy=y[keep]/s[keep];ss=s[keep]
            rng=np.random.default_rng(np.random.SeedSequence([606041,int(cid)]))
            eps=rng.normal(size=(a.reps,len(ret)));rr=[];pens={}
            for cl in ev.CLASSES:
                U,_=stat.prepare(mat[cl][:,idx0],s)
                _,_,c,_=stat.search(U,(y/s)[None,:])
                if not np.isclose(c[0],prior.loc[(cid,cl),"chi2"],atol=5e-6,rtol=1e-7):raise ValueError("Prior reconstruction mismatch")
                del U
                U,_=stat.prepare(mat[cl][:,idx],ss)
                _,_,c,fit=stat.search(U,yy[None,:]);mu=fit[0]
                _,_,train,f=stat.search(U,mu+eps)
                pen=2*np.sum(eps*(f-mu),axis=1);pens[cl]=pen
                rr.append(dict(candidate_id=cid,source_class=cl,n_bands=len(ret),bands=";".join(ret),omitted_bands=";".join(sorted(lookup[cid])),chi2=float(c[0]),conditional_AIC=float(c[0]+2),optimism=float(pen.mean()),risk_score_plugin=float(c[0]+pen.mean()),optimism_mcse=float(pen.std(ddof=1)/np.sqrt(a.reps)),plugin_gof_tail=float((1+np.sum(train>=c[0]))/(a.reps+1)),replicates=a.reps))
                del U
            for r in rr:r["paired_margin_mcse_vs_BD"]=float((pens[r["source_class"]]-pens[ev.BD]).std(ddof=1)/np.sqrt(a.reps))
            return pd.DataFrame(rr)
        sig={"cid":cid,"bands":list(bands),"ret":ret,"y":y.tolist(),"s":s.tolist(),"reps":a.reps,"code_sha":u.sha(Path(__file__))}
        t=u.checkpoint(parts/f"{cid}.csv",sig,compute)
        if len(t)!=5 or set(t.source_class)!=set(ev.CLASSES):raise ValueError("Incomplete class scores")
        rows.append(t);say("SENSITIVITY",i,len(todo));u.dump(a.out/"progress.json",{"completed":i,"planned":len(todo)})
    del mat
    t=pd.concat(rows,ignore_index=True)
    u.csv(a.out/"external_flag_refit_5_by_class.csv",t)
    allclasses=pd.concat([classes[~classes.candidate_id.isin(changed)],t],ignore_index=True)
    if len(allclasses)!=100 or allclasses.duplicated(["candidate_id","source_class"]).any():raise ValueError("Combined class results")
    u.csv(a.out/"combined_flag_20_by_class.csv",allclasses)
    out=[]
    for cid,h in t.groupby("candidate_id"):
        h=h.set_index("source_class");bd=h.loc[ev.BD];o=h.drop(index=ev.BD)
        x=o.risk_score_plugin.idxmin();c=o.chi2.idxmin()
        delta=float(o.loc[x,"risk_score_plugin"]-bd.risk_score_plugin)
        dc=float(o.loc[c,"chi2"]-bd.chi2)
        out.append(dict(candidate_id=cid,n_bands=int(bd.n_bands),conditional_winner=ev.BD if dc>1e-8 else c if dc< -1e-8 else "TIE",conditional_delta_BD=dc,risk_winner=ev.BD if delta>1e-8 else x if delta< -1e-8 else "TIE",risk_delta_BD=delta,risk_margin_mcse=float(o.loc[x,"paired_margin_mcse_vs_BD"]),BD_plugin_gof_tail=float(bd.plugin_gof_tail),BD_chi2=float(bd.chi2),sensitivity_flag_mask_applied=True))
    v=pd.DataFrame(out)
    full=pd.concat([previous[~previous.candidate_id.isin(changed)],v],ignore_index=True).sort_values("candidate_id")
    if len(full)!=212 or full.candidate_id.nunique()!=212 or not full.sensitivity_flag_mask_applied.eq(full.candidate_id.isin(lookup)).all():raise ValueError("Full membership")
    diff=v.merge(previous,on="candidate_id",suffixes=("_new","_previous"),validate="one_to_one")
    u.csv(a.out/"external_flag_effect_5.csv",diff)
    u.csv(a.out/"combined_flag_sensitivity_212.csv",full)
    u.csv(a.out/"photometry_validation_with_sensitivity_212.csv",qc.merge(full,on="candidate_id",validate="one_to_one"))
    return dict(candidates=212,prior_flagged_pairs=31,external_discrepant_pairs=15,union_flagged_pairs=42,affected_sources=20,newly_refit_sources=5,reused_sources=207,changed_risk_winner=int(diff.risk_winner_new.ne(diff.risk_winner_previous).sum()),risk_winners=full.risk_winner.value_counts().to_dict(),note="Sensitivity only. No replacement, no approval, no changes to original atmospheric posterior. Shared imaging prevents independent-noise interpretation of pulls.")
def report(a,info):
    u.dump(a.out/"summary.json",info)
    dest=a.out/"review_sed08c_flags.zip";tmp=dest.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
        for p in sorted(a.out.iterdir()):
            if p.is_file() and p.suffix in (".csv",".json",".txt") and p.name!="exit_code.txt":z.write(p,p.name)
    tmp.replace(dest)
def main():
    p=argparse.ArgumentParser();p.add_argument("--bd",type=Path);p.add_argument("--reps",type=int,default=128);p.add_argument("--self-test",action="store_true");a=p.parse_args()
    if a.self_test:selftest();return
    if not a.bd or a.reps!=128:p.error("--bd and 128 replicates required")
    a.results=a.bd/"results";a.out=a.results/"sed08c_external_flags_v1";a.out.mkdir(parents=True,exist_ok=True)
    info={"stage":"SED08c","status":"RUNNING"};report(a,info)
    try:
        selftest()
        prov={"code_sha":u.sha(Path(__file__)),"input_hashes":HASH,"previous_inputs":ev.HASH,"grid_inputs":ev.jwst.HASH,"reps":a.reps}
        pp=a.out/"provenance.json"
        if pp.exists() and u.readj(pp)!=prov:raise ValueError("Provenance changed")
        u.dump(pp,prov)
        info.update(status="COMPLETE_WITH_REVIEW",result=run(a))
    except Exception as e:
        info.update(status="FAILED",error=type(e).__name__+": "+str(e));(a.out/"error.txt").write_text(traceback.format_exc());traceback.print_exc()
    finally:report(a,info);say(json.dumps(info,indent=2))
    if info["status"]=="FAILED":raise SystemExit(1)
if __name__=="__main__":main()
