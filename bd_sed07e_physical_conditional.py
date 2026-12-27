#!/usr/bin/env python3
"""SED07e: modular track-conditional physical distributions, frozen sample.
Atmospheric posterior is unchanged. Condition on supported sampled atmosphere
nodes; within each node use explicit mass/age quadrature weights. Not a joint
generative evolutionary posterior or a population prior. No new downloads.
"""
import argparse,hashlib,json,traceback,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import bd_sed06f_evolution_review_v2 as ev
import bd_sed07d_extended_tracks as ext

KEY=["library","input_file","grid_row"]
REV="c1bc1d2dea7a1ce25d8621725ca3f1b909bf82a6"
HASH={
"extended_model_support.csv.gz":"74abce8152745b2afa8134d7926798784cd53c23a1a6f57a8ce0d7dbadf1b48a",
"extended_draw_track_support.csv.gz":"663d68db0d16c4155fdb9c1c985a80f431a25a7076f3ab15042884d202a90530",
"physical_review_catalog_212.csv":"df89fc6a53cb182ac7c109331b2c7c535d30f2e327719dfb9bbfdd2a64c17d4a",
"extended_support_all_scenarios.csv":"e344f5a04f47c90cb1ab30f76babd38bc7bdad5baae668b84658a837723ec0d6",
"new_receipts":"b8c702c2f13471dc859b14f9781ac89122d48d8a0be0b479aba08424e92a39e4",
"old_receipts":"231568829776f8ad387aede490a77c656f5beb44a88347d8e5d328cfc6848b43"}
MATCH={"SAME_GRID","BOBCAT_MATCHED_SOLAR","ATMO_ORIGINAL_CEQ_MATCHED","SAND_SANDEE_AGE_GE_1GYR"}
PROXY="FLAME_SKIMMER_PROXY_FOR_ELF_OWL"
# name, include proxy, window K, window dex, age measure, lower age Gyr
POLICIES=[
("matched_logage",False,50.,.25,"log",0.),
("proxy_logage",True,50.,.25,"log",0.),
("proxy_uniform_age",True,50.,.25,"linear",0.),
("proxy_logage_ge_0p1Gyr",True,50.,.25,"log",.1),
("proxy_narrow_logage",True,25.,.125,"log",0.)]
Q=[.025,.16,.5,.84,.975]
TAGS=["q025","q16","q50","q84","q975"]
SEED=70705
def sha(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def read(p,key=None):
    if sha(p)!=HASH[key or p.name]:raise ValueError("Input SHA mismatch: "+str(p))
    return json.loads(p.read_text()) if p.suffix==".json" else pd.read_csv(p)
def dump(p,x):
    p=Path(p);tmp=p.with_name(p.name+".tmp");tmp.write_text(json.dumps(x,indent=2,default=str)+"\n");tmp.replace(p)
def csv(p,x):
    p=Path(p);tmp=p.with_name(p.name+".tmp");x.to_csv(tmp,index=False,compression="gzip" if p.suffix==".gz" else None);tmp.replace(p)
def say(*x):print(*x,flush=True)
def widths(x):
    # Cell boundaries: midpoints, endpoints clipped to sampled domain.
    # No extrapolation. Single point is a declared discrete atom.
    x=np.asarray(x,float)
    if len(x)==1:return np.ones(1)
    if len(x)==0 or not np.isfinite(x).all() or np.any(np.diff(x)<=0):raise ValueError("Invalid quadrature axis")
    return np.diff(np.r_[x[0],(x[1:]+x[:-1])/2,x[-1]])
def add_weights(t):
    t=t.sort_values(["mass","age"]).reset_index(drop=True).copy()
    if t.duplicated(["mass","age"]).any():raise ValueError("Duplicate mass-age point")
    mass=np.sort(t.mass.unique())
    mw=dict(zip(mass,widths(np.log(mass))))
    t["w_log"]=0.;t["w_linear"]=0.
    for m,h in t.groupby("mass",sort=False):
        age=h.age.to_numpy(float)
        t.loc[h.index,"w_log"]=mw[m]*widths(np.log(age))
        t.loc[h.index,"w_linear"]=mw[m]*widths(age)
    if (t[["w_log","w_linear"]]<=0).to_numpy().any():raise ValueError("Invalid quadrature weights")
    return t
def weighted_q(v,w):
    v=np.asarray(v,float);w=np.asarray(w,float)
    ok=np.isfinite(v)&np.isfinite(w)&(w>0)
    if not ok.any():return [np.nan]*len(Q)
    v=v[ok];w=w[ok];i=np.argsort(v,kind="stable");v=v[i];w=w[i]
    c=np.cumsum(w);c/=c[-1]
    return v[np.minimum(np.searchsorted(c,Q),len(v)-1)].tolist()
def nearby(t,T,g,dt,dg,measure,age_min):
    h=t[(t.Teff-T).abs().le(dt)&(t.logg-g).abs().le(dg)&t.age.ge(age_min)].copy()
    if h.empty:return None
    # The entire existing window is a top-hat compatibility kernel, not
    # an additional measurement likelihood. Normalize within each node.
    w=h["w_"+measure].to_numpy(dtype=float,copy=True)
    total=float(w.sum())
    if not np.isfinite(total) or total<=0 or not np.isfinite(w).all() or np.any(w<=0):
        raise ValueError("Invalid conditional weights")
    w=w/total
    return h[["mass","age","radius","logL","Teff","logg"]].to_numpy(float),w
def selftest():
    assert np.allclose(widths([0.,1.,3.]),[.5,1.5,1.])
    t=pd.DataFrame({"mass":[1.,1.,2.,2.],"age":[.1,1.,.1,1.],"radius":[1.,.9,1.1,1.],"logL":[-6.,-7.,-6.,-7.],"Teff":[500.]*4,"logg":[4.]*4})
    t=add_weights(t)
    before=t[["w_log","w_linear"]].copy(deep=True)
    with pd.option_context("mode.copy_on_write",True):
        for measure in ("log","linear"):
            x,w=nearby(t,500.,4.,50.,.25,measure,0.)
            assert len(x)==4 and np.isclose(w.sum(),1)
            assert np.isfinite(w).all() and np.all(w>0)
            x1,w1=nearby(t,500.,4.,50.,.25,measure,.5)
            assert len(x1)==2 and np.isclose(w1.sum(),1)
        pd.testing.assert_frame_equal(t[["w_log","w_linear"]],before)
    # NumPy read-only input must not affect the weighted quantile helper.
    v=np.array([1.,2.,3.]);p=np.array([.1,.8,.1])
    v.setflags(write=False);p.setflags(write=False)
    assert weighted_q(v,p)[2]==2
    assert nearby(t,1000.,4.,50.,.25,"log",0.) is None
    assert weighted_q([1,2,3],[.1,.8,.1])[2]==2
    assert np.isclose(weighted_q([1.,2.],[.5,.5])[2],1)
    say("PASS: quadrature, conditional weights, weighted quantiles")
def tables(a,m,receipts):
    result={};audit=[]
    for key in sorted(m.loc[m.wide_n.gt(0),"table"].dropna().unique()):
        if key not in receipts or Path(key).is_absolute() or ".." in Path(key).parts:raise ValueError("Missing or unsafe table receipt")
        p=a.assets/"sed06f_evolution"/REV/key
        rec=receipts[key]
        if sha(p)!=rec["sha256"]:raise ValueError("Cached track hash mismatch: "+key)
        if key.startswith(("SANDee/","Sonora_Bobcat/")):
            t=ext.table(p,key)
        else:
            t=ev.table(p,key);t=t[t.identity_ok&t.age.le(13.8)].copy()
        if len(t)!=rec["validated_rows"]:raise ValueError("Track count changed: "+key)
        t=add_weights(t)
        result[key]=t
        audit.append({"table":key,"sha256":sha(p),"validated_rows":len(t),"mass_min":float(t.mass.min()),"mass_max":float(t.mass.max()),"age_min":float(t.age.min()),"age_max":float(t.age.max())})
        say("TABLE",key,len(t))
    csv(a.out/"track_weight_audit.csv",pd.DataFrame(audit))
    return result
def run(a):
    root=a.bd/"results/sed07d_extended_tracks_v1"
    m=read(root/"extended_model_support.csv.gz")
    d=read(root/"extended_draw_track_support.csv.gz")
    cat=read(root/"physical_review_catalog_212.csv")
    alias=read(root/"extended_support_all_scenarios.csv")[["candidate_id","scenario","computed_scenario"]]
    old=read(a.bd/"results/sed07c_tracks_v1/table_receipts.json","old_receipts")
    new=read(root/"table_receipts.json","new_receipts")
    for k in set(old)&set(new):
        if old[k]["sha256"]!=new[k]["sha256"] or old[k]["validated_rows"]!=new[k]["validated_rows"]:raise ValueError("Conflicting receipts")
    receipts={**old,**new}
    if len(receipts)!=84 or len(m)!=18011 or m.duplicated(KEY).any() or len(d)!=104960 or d.duplicated(["candidate_id","scenario","draw"]).any() or d.candidate_id.nunique()!=212 or len(cat)!=212 or cat.candidate_id.nunique()!=212 or len(alias)!=651:raise ValueError("Frozen membership")
    if not d.groupby(["candidate_id","scenario"]).size().eq(256).all():raise ValueError("Draw counts")
    T=tables(a,m,receipts)
    # Reconstruct every supported node and reproduce old point counts.
    cache={};modeldist={}
    for i,r in enumerate(m.itertuples(index=False),1):
        k=tuple(getattr(r,v) for v in KEY);results={}
        if r.wide_n>0:
            if r.track_role not in MATCH|{PROXY}:raise ValueError("Unexpected supported role")
            ck=(r.table,float(r.teff_K),float(r.logg_cgs))
            if ck not in cache:
                out={}
                for _,_,dt,dg,measure,amin in POLICIES:
                    params=(dt,dg,measure,amin)
                    if params not in out:out[params]=nearby(T[r.table],r.teff_K,r.logg_cgs,dt,dg,measure,amin)
                for label,params in [("wide_n",(50.,.25,"log",0.)),("narrow_n",(25.,.125,"log",0.)),("wide_age_ge_0p1Gyr_n",(50.,.25,"log",.1))]:
                    got=0 if out[params] is None else len(out[params][0])
                    if got!=int(getattr(r,label)):raise ValueError("Previous track count mismatch: "+str(k))
                cache[ck]=out
            out=cache[ck]
            for name,proxy,dt,dg,measure,amin in POLICIES:
                if r.track_role in MATCH or proxy:results[name]=out[(dt,dg,measure,amin)]
        modeldist[k]=results
        if i%1000==0 or i==len(m):say("NODES",i,len(m))
    # Each eligible atmospheric draw contributes equal total weight. Missing
    # nodes keep their original missing fraction; no global prior reweighting.
    rows=[];samples=[];catalog=cat.set_index("candidate_id",verify_integrity=True)
    groups=d.groupby(["candidate_id","scenario"],sort=True)
    names=["mass_Mjup","age_Gyr","radius_Rjup","logL_Lsun","track_Teff_K","track_logg_cgs"]
    for i,((cid,sc),h) in enumerate(groups,1):
        h=h.sort_values("draw")
        pm=catalog.loc[cid];mu=float(pm.pm_mu_total) if pm.pm_audit_class=="ROBUST_RELATIVE_MOTION" else np.nan
        for pol,_,_,_,_,_ in POLICIES:
            vals=[];weights=[];dist=[];extended=[];at=[];proxy_count=0;n=0;ns=0;ne=0
            rng=np.random.default_rng(np.random.SeedSequence([SEED,int(cid),i,POLICIES.index(next(p for p in POLICIES if p[0]==pol))]))
            for r in h.itertuples(index=False):
                k=tuple(getattr(r,v) for v in KEY);z=modeldist[k].get(pol)
                if z is None:continue
                x,w=z;n+=1;proxy_count+=int(r.track_role==PROXY)
                vals.append(x);weights.append(w);at.append(np.full(len(x),r.teff_K))
                ds=float(r.direct_distance_pc_per_Rjup);es=float(r.extended_distance_pc_per_Rjup)
                if np.isfinite(ds):ns+=1
                if np.isfinite(es):ne+=1
                dist.append(ds*x[:,2]);extended.append(es*x[:,2])
                # One independent conditional track draw per eligible atmosphere
                # draw, retained for plotting. Quantiles use all nearby points.
                j=rng.choice(len(w),p=w)
                samples.append(dict(candidate_id=int(cid),computed_scenario=sc,policy=pol,atmosphere_draw=int(r.draw),family=r.family,track_role=r.track_role,
                    atmosphere_Teff_K=r.teff_K,atmosphere_logg_cgs=r.logg_cgs,**dict(zip(names,x[j])),
                    direct_distance_pc=ds*x[j,2],extended_distance_pc=es*x[j,2],vtan_at_central_relative_pm_kms=4.74047*mu/1000*ds*x[j,2]))
            rec=dict(candidate_id=int(cid),computed_scenario=sc,policy=pol,n_atmosphere_draws=len(h),n_track_supported=n,
                     track_supported_fraction=n/len(h),n_proxy_supported=proxy_count,n_direct_distance_supported=ns,
                     direct_distance_supported_fraction=ns/len(h),n_extended_distance_supported=ne)
            if n:
                v=np.concatenate(vals);w=np.concatenate(weights)
                if not np.isclose(w.sum(),n):raise ValueError("Node mixture weights changed")
                params={name:v[:,j] for j,name in enumerate(names)}
                params.update(atmosphere_Teff_K=np.concatenate(at),direct_distance_pc=np.concatenate(dist),extended_distance_pc=np.concatenate(extended))
                if np.isfinite(mu):params["vtan_at_central_relative_pm_kms"]=4.74047*mu/1000*params["direct_distance_pc"]
                for name,vv in params.items():
                    for tag,q in zip(TAGS,weighted_q(vv,w)):rec[name+"_"+tag]=q
            rows.append(rec)
        say("PHYSICAL",i,len(groups))
        dump(a.out/"progress.json",{"completed_contexts":i,"planned":len(groups)})
    q=pd.DataFrame(rows)
    if len(q)!=410*len(POLICIES) or q.duplicated(["candidate_id","computed_scenario","policy"]).any():raise ValueError("Physical context count")
    s=alias.merge(q,on=["candidate_id","computed_scenario"],validate="many_to_many")
    if len(s)!=651*len(POLICIES):raise ValueError("Scenario count")
    csv(a.out/"conditional_physical_all_scenarios.csv",s)
    csv(a.out/"conditional_physical_samples.csv.gz",pd.DataFrame(samples))
    rich=s[s.scenario.eq("nircam_legacy_review")].copy()
    if len(rich)!=212*len(POLICIES):raise ValueError("Missing candidate")
    csv(a.out/"conditional_physical_212.csv",rich)
    # One row per source, retain original atmospheric/scale/evidence fields.
    c=cat.copy()
    for p,*_ in POLICIES:
        r=rich[rich.policy.eq(p)].drop(columns=["scenario","computed_scenario","policy"])
        r=r.rename(columns={k:p+"__"+k for k in r if k!="candidate_id"})
        c=c.merge(r,on="candidate_id",validate="one_to_one")
    csv(a.out/"physical_conditional_catalog_212.csv",c)
    counts={}
    for p,*_ in POLICIES:
        r=rich[rich.policy.eq(p)]
        counts[p]=dict(sources_with_track_support=int(r.n_track_supported.gt(0).sum()),
                       sources_with_half_support=int(r.track_supported_fraction.ge(.5).sum()),
                       sources_with_direct_distance=int(r.n_direct_distance_supported.gt(0).sum()),
                       richest_supported_draws=int(r.n_track_supported.sum()))
    return {"candidates":212,"contexts":410,"policies":len(POLICIES),"unique_tables_used":len(T),"counts":counts,
            "note":"Modular conditional distributions, not fully joint evolutionary posterior. Age/mass weights only within existing top-hat support of atmospheric draws. Direct distance subset differs from mass/radius subset; proxy, age, window and extended-scale sensitivity separate. Vtan uses central relative PM only, not its uncertainty."}
def report(a,info):
    dump(a.out/"summary.json",info)
    z=a.out/"review_sed07e_physical.zip";tmp=z.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as f:
        for p in sorted(a.out.iterdir()):
            if p.is_file() and p.suffix in (".csv",".gz",".json",".txt") and p.name not in ("exit_code.txt","run.log"):f.write(p,p.name)
    tmp.replace(z)
def main():
    p=argparse.ArgumentParser();p.add_argument("--bd",type=Path);p.add_argument("--assets",type=Path);p.add_argument("--self-test",action="store_true");a=p.parse_args()
    if a.self_test:
        selftest();return
    if not a.bd or not a.assets:p.error("--bd --assets required")
    a.out=a.bd/"results/sed07e_physical_v1";a.out.mkdir(parents=True,exist_ok=True)
    info={"stage":"SED07e","status":"RUNNING"};report(a,info)
    try:
        selftest()
        dump(a.out/"provenance.json",{"code_sha":sha(Path(__file__)),"inputs":HASH,"source_revision":REV,"helper_sha":{Path(mod.__file__).name:sha(Path(mod.__file__)) for mod in (ev,ext)},"policies":POLICIES,"mass_measure":"log mass, midpoint cells","age_measure":"log or linear age, midpoint cells within published domain","seed":SEED})
        info.update(status="COMPLETE_WITH_REVIEW",result=run(a))
    except Exception as e:
        info.update(status="FAILED",error=type(e).__name__+": "+str(e));(a.out/"error.txt").write_text(traceback.format_exc());traceback.print_exc()
    finally:report(a,info);say(json.dumps(info,indent=2))
    if info["status"]=="FAILED":raise SystemExit(1)
if __name__=="__main__":main()
