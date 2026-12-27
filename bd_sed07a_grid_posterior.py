#!/usr/bin/env python3
"""Exact discrete-grid Bayesian characterization conditional on BD, all 212.
Two explicit discrete template priors, common bounded amplitude prior.
No interpolation, no class probability, no final photometric approval.
"""
import argparse,json,traceback,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import log_ndtr,logsumexp
from scipy.stats import truncnorm
import bd_sed06b_physical_profiles_v2 as prof
import bd_sed06d_flag_sensitivity as fl
import bd_sed04c_repair_v3 as u
AMAX=1.e7 # nJy in the existing brightest-original-band normalization
SEED=70173
def say(*x):print(*x,flush=True)
def report(a,info):
    u.dump(a.out/"summary.json",info)
    z=a.out/"review_sed07a_posterior.zip";tmp=z.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as f:
        for p in sorted(a.out.iterdir()):
            if p.is_file() and p.suffix in (".csv",".json",".txt",".gz") and p.name!="run.log":f.write(p,p.name)
    tmp.replace(z)
def log_interval(lo,hi):
    # Stable probability of a standard normal falling in [lo,hi].
    a=np.where(lo>=0,log_ndtr(-lo),log_ndtr(hi))
    b=np.where(lo>=0,log_ndtr(-hi),log_ndtr(lo))
    with np.errstate(divide="ignore",invalid="ignore"):
        return a+np.log(-np.expm1(np.minimum(b-a,0.)))
def likelihood(x,y,s):
    x=x/s;v=y/s
    den=np.einsum("ij,ij->i",x,x)
    if not np.isfinite(x).all() or not np.isfinite(v).all() or np.any(den<=0):raise ValueError("Invalid likelihood")
    mu=(x@v)/den;sd=1/np.sqrt(den)
    d=v-x*mu[:,None];chi=np.einsum("ij,ij->i",d,d)
    lo=-mu/sd;hi=(AMAX-mu)/sd
    ll=-.5*chi+np.log(sd)+.5*np.log(2*np.pi)+log_interval(lo,hi)-np.log(AMAX)
    if np.isnan(ll).any() or not np.isfinite(ll).any():raise ValueError("Invalid marginal likelihood")
    bounded=np.clip(mu,0,AMAX)
    chi_bound=np.sum((v-x*bounded[:,None])**2,axis=1)
    return ll,mu,sd,lo,hi,chi_bound
def weighted_q(v,w):
    keep=np.isfinite(v)&(w>0)
    if not keep.any():return [np.nan]*5
    x=v[keep];p=w[keep];i=np.argsort(x,kind="stable")
    c=np.cumsum(p[i]);c/=c[-1]
    return x[i[np.minimum(np.searchsorted(c,[.025,.16,.5,.84,.975]),len(i)-1)]].tolist()
def selftest():
    from scipy.integrate import quad
    x=np.array([[1.,.4,.2],[.2,1.,.4]])
    for y in (np.array([2.,-.1,1.]),np.array([-3.,-2.,-1.])):
        s=np.ones(3);ll,mu,sd,lo,hi,chi=likelihood(x,y,s)
        for i in range(2):
            q=quad(lambda a:np.exp(-.5*np.sum((y-a*x[i])**2)),0,50,epsabs=1e-13)[0]/AMAX
            assert np.isclose(np.exp(ll[i]),q,rtol=1e-6,atol=1e-20)
        assert np.isfinite(ll).all()
    assert weighted_q(np.array([1.,2.,3.]),np.array([.1,.8,.1]))[2]==2
    say("PASS analytic marginal likelihood including negative flux, discrete quantiles")
def run(a):
    evidence,ctx,tasks=prof.inputs(a)
    g,m,P=prof.grid(a)
    # Equal total prior mass per atmosphere family, equal mass per subfamily
    # within a family, and equal mass per available template within subfamily.
    # Compare against equal weight per grid row; neither is a population prior.
    groups={k:np.asarray(ix) for k,ix in g.groupby(["family","subfamily"],sort=True).indices.items()}
    fams=sorted(g.family.unique());prior=np.zeros(len(g))
    for fam in fams:
        keys=[k for k in groups if k[0]==fam]
        for k in keys:prior[groups[k]]=1/(len(fams)*len(keys)*len(groups[k]))
    if not np.isclose(prior.sum(),1) or np.any(prior<=0):raise ValueError("Prior normalization")
    # Also run the already-defined independent photometric-flag sensitivity.
    q=fl.read(a.results/"sed06c_validation_v2/legacy_photometry_audit.csv")
    bad=q[fl.flags(q)]
    if len(bad)!=31 or bad.candidate_id.nunique()!=15:raise ValueError("Flag membership")
    lookup={int(cid):set(h.band) for cid,h in bad.groupby("candidate_id")}
    extra=[]
    for cid,sc,bands,y,s,sources,fit in tasks:
        if sc!=prof.NEW or cid not in lookup:continue
        keep=np.array([b not in lookup[cid] for b in bands])
        extra.append((cid,"legacy_flag_sensitivity",tuple(b for b,k in zip(bands,keep) if k),y[keep],s[keep],[v for v,k in zip(sources,keep) if k],None))
    if len(extra)!=15:raise ValueError("Missing masked contexts")
    masked_path=a.results/"sed06d_flag_sensitivity_v1/flag_sensitivity_by_class.csv"
    masked=pd.read_csv(masked_path)
    if len(masked)!=75 or masked.duplicated(["candidate_id","source_class"]).any() or set(masked.candidate_id)!=set(lookup):raise ValueError("Masked score identity")
    masked=masked[masked.source_class.eq(prof.BD)].set_index("candidate_id")
    for row in extra:
        if masked.loc[row[0],"bands"]!=";".join(row[2]):raise ValueError("Masked band order mismatch")
    prov={"code_sha":u.sha(Path(__file__)),"helper_sha":{Path(x.__file__).name:u.sha(Path(x.__file__)) for x in [prof,fl,u]},
          "profile_inputs":{"evidence":prof.EH,"context":prof.CH,"grid":prof.jw.HASH,"prior":prof.ev.HASH},
          "flag_inputs":fl.HASH,"masked_scores_sha":u.sha(masked_path),"amplitude_prior":"Uniform 0..1e7 nJy in normalized shape coordinate; not physical radius/distance prior",
          "template_priors":["equal_family_subfamily","equal_grid_row"],"draws_per_context":a.draws,"seed":SEED}
    pp=a.out/"bayesian_provenance.json"
    if pp.exists() and u.readj(pp)!=prov:raise ValueError("Provenance changed")
    u.dump(pp,prov)
    tasks=tasks+extra
    alias=pd.read_csv(a.out/"scenario_aliases.csv")
    if len(tasks)!=410 or len(alias)!=636:raise ValueError("Context accounting")
    priorlog={"equal_family_subfamily":np.log(prior),"equal_grid_row":np.full(len(g),-np.log(len(g)))}
    axiscols=list(P.columns)
    vals={k:P[k].to_numpy(float) for k in axiscols}
    parts=a.out/"parts";parts.mkdir(exist_ok=True);results=[]
    for i,(cid,sc,bands,y,s,sources,fit) in enumerate(tasks,1):
        ind=[prof.BANDS.index(b) for b in bands];x=m[:,ind]
        def compute():
            ll,mu,sd,lo,hi,chi=likelihood(x,y,s)
            expected=float(masked.loc[cid,"chi2"]) if fit is None else float(fit[fit.source_class.eq(prof.BD)].chi2.iloc[0])
            if not np.isclose(chi.min(),expected,atol=5e-6,rtol=1e-7):raise ValueError("Saved chi2 mismatch")
            if np.any(mu>AMAX):raise ValueError("Amplitude prior clips unconstrained optimum; review prior")
            rec=[];key=dict(candidate_id=cid,scenario=sc,n_bands=len(bands),bands=";".join(bands))
            rng=np.random.default_rng(np.random.SeedSequence([SEED,cid,i]))
            for name,lp in priorlog.items():
                lw=ll+lp;w=np.exp(lw-logsumexp(lw))
                def summary(axis,v,ww,**kw):
                    z=weighted_q(v,ww)
                    rec.append(dict(kind="quantile",**key,prior=name,axis=axis,q025=z[0],q16=z[1],q50=z[2],q84=z[3],q975=z[4],**kw))
                summary("teff_K",vals["teff_K"],w,scope="all_BD",family="ALL",subfamily="ALL",posterior_mass=1.)
                for fam in fams:
                    ix=np.flatnonzero(g.family.to_numpy()==fam)
                    rec.append(dict(kind="family_mass",**key,prior=name,family=fam,posterior_mass=float(w[ix].sum())))
                for (fam,sub),ix in groups.items():
                    mass=float(w[ix].sum())
                    if mass<=0:continue
                    ww=w[ix]/mass
                    for col in axiscols:
                        vv=vals[col][ix]
                        if np.isfinite(vv).any():
                            summary(col,vv,ww,scope="within_family",family=fam,subfamily=sub,posterior_mass=mass)
                # Exact weighted discrete marginal for Teff, retains multimodality.
                T=vals["teff_K"];v,inv=np.unique(T,return_inverse=True);pm=np.bincount(inv,weights=w)
                for tt,p in zip(v,pm):rec.append(dict(kind="teff_pmf",**key,prior=name,teff_K=float(tt),posterior_mass=float(p)))
                if name=="equal_family_subfamily":
                    ix=rng.choice(len(g),size=a.draws,p=w)
                    # Independent posterior draws, not an MCMC chain.
                    aa=truncnorm.rvs(lo[ix],hi[ix],loc=mu[ix],scale=sd[ix],random_state=rng)
                    for j,k in enumerate(ix):
                        r=g.iloc[k]
                        rec.append(dict(kind="draw",**key,prior=name,draw=j,family=r.family,subfamily=r.subfamily,
                            path=r.path,input_file=r.input_file,library=r.library,grid_row=int(r.grid_row),
                            amplitude_njy=float(aa[j]),**{col:float(vals[col][k]) for col in axiscols if np.isfinite(vals[col][k])}))
            return pd.DataFrame(rec)
        z=u.checkpoint(parts/f"{cid}_{sc}.csv.gz",{"cid":cid,"scenario":sc,"bands":list(bands),"y":y.tolist(),"s":s.tolist(),"draws":a.draws},compute)
        if len(z[z.kind.eq("draw")])!=a.draws:raise ValueError("Incomplete posterior checkpoint")
        results.append(z)
        say("POSTERIOR",i,len(tasks),"bands",len(bands));u.dump(a.out/"progress.json",{"completed":i,"planned":len(tasks)})
    z=pd.concat(results,ignore_index=True)
    qu=z[z.kind.eq("quantile")].dropna(axis=1,how="all")
    mass=z[z.kind.eq("family_mass")].dropna(axis=1,how="all")
    pmf=z[z.kind.eq("teff_pmf")].dropna(axis=1,how="all")
    draw=z[z.kind.eq("draw")].dropna(axis=1,how="all")
    u.csv(a.out/"posterior_parameter_quantiles.csv",qu)
    u.csv(a.out/"posterior_family_weights.csv",mass)
    u.csv(a.out/"posterior_teff_pmf.csv.gz",pmf)
    u.csv(a.out/"posterior_draws.csv.gz",draw)
    glob=qu[(qu.scope=="all_BD")&(qu.axis=="teff_K")].copy()
    if len(glob)!=820:raise ValueError("Posterior context count mismatch")
    allq=alias.merge(glob.rename(columns={"scenario":"computed_scenario"}),on=["candidate_id","computed_scenario"],validate="many_to_many")
    if len(allq)!=1272:raise ValueError("Aliased posterior count")
    u.csv(a.out/"teff_posterior_all_scenarios_212.csv",allq)
    return {"candidates":int(evidence.candidate_id.nunique()),"grid_rows":len(g),"unique_contexts":len(tasks),"masked_contexts":15,"posterior_draws":len(draw),"note":"Exact finite-grid Bayesian posterior conditional on BD; two explicit discrete priors; additional photometry is review only. No distance, mass, age or class posterior. Native physical axes not merged across families."}
def main():
    p=argparse.ArgumentParser();p.add_argument("--bd",type=Path);p.add_argument("--draws",type=int,default=256);p.add_argument("--self-test",action="store_true");a=p.parse_args()
    selftest()
    if a.self_test:return
    if not a.bd or not 64<=a.draws<=1024:p.error("--bd and 64-1024 draws required")
    a.results=a.bd/"results";a.out=a.results/"sed07a_posterior_v1";a.out.mkdir(parents=True,exist_ok=True)
    info={"stage":"SED07a","status":"RUNNING"};report(a,info)
    try:info.update(status="COMPLETE_WITH_REVIEW",result=run(a))
    except Exception as e:
        info.update(status="FAILED",error=type(e).__name__+": "+str(e));(a.out/"error.txt").write_text(traceback.format_exc(),encoding="utf-8");traceback.print_exc()
    finally:report(a,info);say(json.dumps(info,indent=2))
    if info["status"]=="FAILED":raise SystemExit(1)
if __name__=="__main__":main()
