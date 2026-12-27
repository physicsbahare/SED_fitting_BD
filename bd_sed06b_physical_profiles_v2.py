#!/usr/bin/env python3
"""SED06b: conditional atmospheric parameter profiles and band residual audit.
Keep all 212 sources. Read only BD grid shards; reuse class fits from SED05d/f.
No posterior without a prior, calibrated confidence interval, radius/distance,
final photometry approval, or confirmed-BD classification is claimed.
"""
import argparse,gzip,json,traceback,zipfile,tempfile
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import pandas as pd
import bd_sed04c_repair_v3 as u
import bd_sed05d_full_jwst_review as jw
import bd_sed05e_search_calibration as stat
import bd_sed06a_evidence as ev
import bd_sed05b_multiband_review as ax
import bd_sed04b_extra_bands as ext
import bd_sed03b_repair_screen as screen

BANDS=list(ev.BANDS);OLD=list(ev.OLD);LEGACY=list(ev.LEGACY)
BD="BD_atmosphere";BASE=ev.BASE;NEW=ev.NEW;ORIG="original_four"
EH="f907b053dcd3bed37d9ba2d5153453598323fdcda5e8895d3a0fe2196b9b3d9a"
CH="38ed25f46cb0d09039cf8561686dabac1d0367912d2c047203383699f6566d4d"
CUTS=(1.,4.,9.)
def say(*x):print(*x,flush=True)
def report(a,info):
    u.dump(a.out/"summary.json",info)
    p=a.out/"review_sed06b_profiles.zip";tmp=p.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
        for f in sorted(a.out.iterdir()):
            if f.is_file() and (f.suffix in (".csv",".json",".txt",".gz")) and f.name!="run.log":z.write(f,f.name)
    tmp.replace(p)
def verified(p,h):
    u.verify(p,h);return pd.read_csv(p)
def score(m,y,s):
    # Nonnegative amplitude; compute residuals directly to avoid cancellation.
    x=m/s;v=y/s;den=np.einsum("ij,ij->i",x,x)
    if not np.isfinite(x).all() or not np.isfinite(v).all() or np.any(den<=0):raise ValueError("Invalid model or observation")
    amp=np.maximum(x@v,0.)/den
    d=x*amp[:,None]-v
    return amp,np.einsum("ij,ij->i",d,d)
def inputs(a):
    r=a.results;root=r/"sed06a_evidence_v1"
    t=verified(root/"candidate_evidence_212.csv",EH)
    ctx=verified(root/"context_evidence.csv",CH)
    ids=set(u.selected(a).candidate_id)
    if len(t)!=212 or set(t.candidate_id)!=ids or t.candidate_id.duplicated().any() or len(ctx)!=357:raise ValueError("Frozen evidence mismatch")
    if t.photometry_approved_beyond_original_four.astype(str).str.lower().ne("false").any():raise ValueError("Approval policy changed")
    best=ev.read(r/"sed05f_legacy_v1/best_by_class_212.csv")
    j=verified(r/"sed05d_full_jwst_v1/best_by_class_212_all_scenarios.csv",stat.INPUT_HASH)
    j=j[(j.scenario==ORIG)&(j.variant==ev.stat.VARIANT)].copy()
    if len(j)!=1060 or len(best)!=2120:raise ValueError("Class fit membership")
    best=pd.concat([j,best],ignore_index=True)
    if best.duplicated(["candidate_id","scenario","source_class"]).any():raise ValueError("Duplicate fits")
    s=ext.unique_dir(r,"sed01_pm212_*","photometry_long_212.csv",screen.PHOT_SHA)
    ph=verified(s/"photometry_long_212.csv",screen.PHOT_SHA)
    if len(ph)!=848 or set(ph.candidate_id)!=ids:raise ValueError("Original photometry mismatch")
    ph["error_njy"]=np.hypot(ph.corrected_error_catalog,.05*abs(ph.flux_njy))
    ph["source"]="ORIGINAL"
    cal=ev.read(r/"sed05d_full_jwst_v1/review_photometry_185.csv")
    cal=cal[cal.source.eq("CAL")&cal.crosscal_supported.eq(True)].copy()
    le=ev.read(r/"sed05f_legacy_v1/legacy_photometry_review.csv")
    le=le[le.use_in_legacy_sensitivity.eq(True)].copy()
    if len(cal)!=99 or cal.candidate_id.nunique()!=38 or len(le)!=723 or le.candidate_id.nunique()!=145:raise ValueError("Review photometry membership")
    if le.legacy_epoch_status.eq("MOTION_REVIEW").any():raise ValueError("Moving legacy source")
    cols=["candidate_id","band","flux_njy","error_njy","source"]
    obs=pd.concat([ph[cols],cal[cols],le[cols]],ignore_index=True)
    jw.check_flux(obs)
    by={(int(k),sc):h for (k,sc),h in best.groupby(["candidate_id","scenario"])}
    tasks=[];aliases=[]
    for cid in sorted(ids):
        o=obs[obs.candidate_id.eq(cid)].set_index("band")
        seen={}
        for sc in (ORIG,BASE,NEW):
            q=by[(int(cid),sc)]
            if len(q)!=5 or q.bands.nunique()!=1 or set(q.source_class)!=set(ev.CLASSES):raise ValueError("Class coverage mismatch")
            bands=tuple(q.bands.iloc[0].split(";"))
            want=set(OLD)
            if sc!=ORIG:want|=set(cal.loc[cal.candidate_id.eq(cid),"band"])
            if sc==NEW:want|=set(le.loc[le.candidate_id.eq(cid),"band"])
            if len(bands)!=len(set(bands)) or set(bands)!=want or not want.issubset(BANDS):raise ValueError("Band membership mismatch")
            if bands in seen:
                # Reuse only if all class minima are numerically identical.
                p=by[(int(cid),seen[bands])].set_index("source_class").loc[sorted(ev.CLASSES)]
                v=q.set_index("source_class").loc[sorted(ev.CLASSES)]
                if not np.allclose(p.chi2,v.chi2,atol=5e-6,rtol=1e-7):raise ValueError("Aliased scenario mismatch")
                aliases.append(dict(candidate_id=int(cid),scenario=sc,computed_scenario=seen[bands]))
                continue
            seen[bands]=sc
            z=o.loc[list(bands)]
            tasks.append((int(cid),sc,bands,z.flux_njy.to_numpy(float),z.error_njy.to_numpy(float),z.source.tolist(),q))
            aliases.append(dict(candidate_id=int(cid),scenario=sc,computed_scenario=sc))
    if len(tasks)!=395 or len(aliases)!=636:raise ValueError("Unique context membership mismatch")
    u.csv(a.out/"scenario_aliases.csv",pd.DataFrame(aliases))
    return t,ctx,tasks

def reconcile_teff(row,filename_teff):
    """Accept only documented small Bobcat label/header differences.
    The previous synthetic grid already used the spectrum header Teff.
    Validate original file identity and independently reread the header.
    No photometric or spectral values are modified.
    """
    stored=float(row.teff_K);label=float(filename_teff)
    if np.isclose(label,stored):  # preserve v1 numerical comparison tolerance
        return None
    rec=dict(family=row.family,path=str(row.path),grid_row=int(row.grid_row),
             filename_teff_K=label,grid_teff_K=stored,delta_K=stored-label,
             header_teff_K=np.nan,status="UNRESOLVED",reason="")
    if row.family!="Bobcat":
        rec["reason"]="Unexpected non-Bobcat label/metadata discrepancy"
        return rec
    try:
        path=Path(row.path);st=path.stat()
        if not np.isfinite(float(row.bytes)) or not np.isfinite(float(row.mtime_ns)):
            raise ValueError("Missing original spectrum identity")
        if st.st_size!=int(row.bytes) or st.st_mtime_ns!=int(row.mtime_ns):
            raise ValueError("Original spectrum identity changed")
        with gzip.open(path,"rt") as f:
            header=f.readline().split()
            unitline=f.readline().lower()
        if "microns" not in unitline or "erg/cm^2/s/hz" not in unitline:
            raise ValueError("Unexpected Bobcat header format")
        header_teff=float(header[0]);rec["header_teff_K"]=header_teff
        if not np.isclose(header_teff,stored,rtol=0.,atol=1e-6):
            raise ValueError("Header disagrees with cached grid Teff")
        if abs(label-header_teff)>1.000001:
            raise ValueError("Difference exceeds observed 1 K label offset")
        rec.update(status="HEADER_VERIFIED_1K_LABEL_OFFSET",reason="Retain original header temperature; filename is nominal label")
    except Exception as exc:
        rec["reason"]=type(exc).__name__+": "+str(exc)
    return rec

def grid(a):
    r=a.results
    old=jw.read(r/"sed04d_fit_v1/input_grid_manifest.csv")
    ex1=jw.read(r/"sed05c_bands_v1/extension_manifest.csv")
    ex2=ev.read(r/"sed05f_legacy_v1/extension_manifest.csv")
    sel=old[old.library.eq("morley")|(old.library.eq("existing")&old.file.str.startswith("local_"))]
    if int(sel.rows.sum())!=158859:raise ValueError("Local input count mismatch")
    roots={"existing":r/"sed04b_pm212_v1/parts","morley":r/"sed04c_morley_v2"}
    frames=[]
    for i,v in enumerate(sel.itertuples(index=False),1):
        if Path(v.file).name!=v.file:raise ValueError("Unsafe manifest path")
        p=roots[v.library]/v.file;u.verify(p,v.sha256)
        g=pd.read_csv(p,usecols=lambda k:k in jw.META+jw.BANDS[:8]+["status","bytes","mtime_ns"])
        if len(g)!=v.rows or not g.status.eq("OK").all():raise ValueError("Invalid local shard")
        if v.library=="morley":
            g["grid_row"]=np.arange(len(g));g["teff_K"]=pd.to_numeric(g.teff,errors="raise")
        g=g[g.source_class.eq(BD)].copy()
        if not len(g):continue
        if g.grid_row.duplicated().any():raise ValueError("Duplicate grid identity")
        g=g.drop(columns="status")
        for manifest,root,bands in [(ex1,r/"sed05c_bands_v1/parts",jw.NIR[4:]),(ex2,r/"sed05f_legacy_v1/parts",LEGACY)]:
            q=manifest[(manifest.library==v.library)&(manifest.input_file==v.file)]
            if len(q)!=1 or q.input_sha.iloc[0]!=v.sha256 or int(q.rows.iloc[0])!=v.rows:raise ValueError("Extension provenance mismatch")
            row=q.iloc[0]
            if Path(row.extension_file).name!=row.extension_file:raise ValueError("Unsafe extension path")
            p=root/row.extension_file;u.verify(p,row.sha256)
            x=pd.read_csv(p,usecols=["grid_row","status"]+bands).set_index("grid_row",verify_integrity=True)
            if len(x)!=v.rows or not x.status.eq("OK").all():raise ValueError("Invalid extension")
            g=g.merge(x[bands].reset_index(),on="grid_row",validate="one_to_one",how="left")
        g["input_file"]=v.file;g["library"]=v.library;frames.append(g)
        if i%50==0:say("LOAD ATMOSPHERES",i,len(sel))
    g=pd.concat(frames,ignore_index=True)
    if len(g)!=154149 or g.duplicated(["library","input_file","grid_row"]).any():raise ValueError("Unexpected BD-class grid")
    m=g[BANDS].to_numpy(float);T=pd.to_numeric(g.teff_K,errors="coerce")
    if not np.isfinite(m).all() or (m<0).any() or not np.isfinite(T).all() or (T<=0).any() or not np.allclose(m[:,:4].max(axis=1),1,atol=1e-8,rtol=1e-6):raise ValueError("Invalid BD grid")
    params=[];sub=[];unresolved=[];teff_audit=[]
    for row in g.itertuples(index=False):
        fam=row.family;name=Path(row.path).name
        if fam=="Morley2012":
            p={"teff":float(row.teff),"logg":float(row.logg),"fsed":float(row.fsed)};sf=fam
        else:
            regime,p=ax.axes_for(fam,name)
            sf=fam
            if fam=="Flame_Skimmer":sf=fam+("_DEQ" if regime=="disequilibrium" else "_EQ")
            if p is None:
                # Two previously separated custom ATMO spectra: preserve Teff
                # and their identity, not unverified physical axes.
                if not fam.startswith("ATMO2020pp"):raise ValueError("Unexpected unparsed family "+fam)
                sf=fam+"_custom";p={}
                unresolved.append(dict(family=fam,path=row.path,grid_row=row.grid_row))
        if "teff" in p:
            rec=reconcile_teff(row,p["teff"])
            if rec is not None:
                teff_audit.append(rec)
        p["teff_K"]=float(row.teff_K);p.pop("teff",None)
        # Preserve library-native coordinates rather than mixing g in m/s2,
        # log g, logZ, [M/H], and [Fe/H] across libraries.
        if "gravity" in p:p["gravity_native"]=p.pop("gravity")
        if "metallicity" in p:p["metallicity_native"]=p.pop("metallicity")
        params.append(p);sub.append(sf)
    audit_cols=["family","path","grid_row","filename_teff_K","grid_teff_K","delta_K","header_teff_K","status","reason"]
    audit=pd.DataFrame(teff_audit,columns=audit_cols)
    u.csv(a.out/"teff_metadata_audit.csv",audit)
    say("TEFF METADATA AUDIT",audit.status.value_counts().to_dict())
    bad=audit[audit.status.eq("UNRESOLVED")]
    if len(bad):
        raise ValueError(f"{len(bad)} unexplained Teff discrepancies; see teff_metadata_audit.csv; first: {bad.iloc[0].to_dict()}")
    if len(unresolved)!=2:raise ValueError("Custom ATMO count changed")
    u.csv(a.out/"unresolved_axes.csv",pd.DataFrame(unresolved))
    g["subfamily"]=sub
    P=pd.DataFrame(params)
    return g,m,P
def profiles(a,t,tasks,g,m,P):
    group={k:np.asarray(v) for k,v in g.groupby(["family","subfamily"],sort=True).indices.items()}
    # Precompute axis bin indices; no equal-grid-row posterior weighting.
    axes=[]
    def add(scope,fam,sub,ix,col):
        vals=P.loc[ix,col].to_numpy(float)
        ok=np.isfinite(vals);ii=ix[ok]
        if not len(ii):return
        unique,inv=np.unique(vals[ok],return_inverse=True)
        axes.append((scope,fam,sub,ii,col,unique,inv))
    allix=np.arange(len(g))
    add("all_BD","ALL","ALL",allix,"teff_K")
    for (fam,sub),ix in group.items():
        for col in P.columns:add("within_family",fam,sub,ix,col)
    parts=a.out/"parts";parts.mkdir(exist_ok=True);rows=[]
    for i,(cid,sc,bands,y,s,sources,q) in enumerate(tasks,1):
        ind=[BANDS.index(b) for b in bands]
        if not np.isfinite(y+s).all() or (s<=0).any():raise ValueError("Invalid photometry")
        x=m[:,ind]
        sig={"cid":cid,"scenario":sc,"bands":list(bands),"flux":y.tolist(),"error":s.tolist()}
        def compute():
            amp,ch=score(x,y,s);j=int(np.argmin(ch));mn=float(ch[j])
            bd=q[q.source_class.eq(BD)].iloc[0]
            if not np.isclose(mn,bd.chi2,atol=5e-6,rtol=1e-7):raise ValueError("Prior BD chi2 mismatch")
            out=[];key=dict(candidate_id=cid,scenario=sc,n_bands=len(bands))
            for fam,sub,ix in [("ALL","ALL",allix)]+[(f,b,k) for (f,b),k in group.items()]:
                k=int(ix[np.argmin(ch[ix])]);r=g.iloc[k]
                rec=dict(kind="best_atmosphere",**key,family=fam,subfamily=sub,best_family=r.family,best_subfamily=r.subfamily,
                    path=r.path,input_file=r.input_file,library=r.library,grid_row=int(r.grid_row),chi2=float(ch[k]),delta_chi2_global=float(ch[k]-mn),amplitude_njy=float(amp[k]),**{z:float(v) for z,v in P.iloc[k].items() if np.isfinite(v)})
                out.append(rec)
            for scope,fam,sub,ix,col,values,inv in axes:
                prof=np.full(len(values),np.inf);np.minimum.at(prof,inv,ch[ix])
                local=float(prof.min())
                for v,c in zip(values,prof):
                    out.append(dict(kind="axis_profile",**key,scope=scope,family=fam,subfamily=sub,axis=col,value=float(v),chi2=float(c),delta_chi2_local=float(c-local),delta_chi2_global=float(c-mn)))
                for cutoff in CUTS:
                    keep=prof-local<=cutoff+1e-10
                    out.append(dict(kind="axis_range",**key,scope=scope,family=fam,subfamily=sub,axis=col,cutoff=cutoff,
                        grid_min=float(values[0]),grid_max=float(values[-1]),range_min=float(values[keep].min()),range_max=float(values[keep].max()),n_axis_values=len(values),n_values_within=int(keep.sum()),touches_grid_edge=bool(keep[0] or keep[-1]),disconnected=bool(np.sum(np.diff(np.r_[False,keep,False].astype(int))==1)>1)))
            # Reconstruct all five saved fits on the exact observations.
            # These residuals diagnose photometric or model mismatch; no clipping.
            for r in q.to_dict("records"):
                pred=np.array([r[b] for b in bands],float)*float(r["amplitude_njy"])
                pull=(y-pred)/s
                if not np.isfinite(pull).all() or not np.isclose(np.sum(pull**2),float(r["chi2"]),atol=5e-6,rtol=1e-7):raise ValueError("Saved class residual reconstruction mismatch")
                for b,src,obs,err,pr,pu in zip(bands,sources,y,s,pred,pull):
                    out.append(dict(kind="residual",**key,source_class=r["source_class"],best_family=r["family"],band=b,photometry_source=src,observed_njy=float(obs),error_njy=float(err),model_njy=float(pr),pull=float(pu),abs_pull_gt3=bool(abs(pu)>3)))
            return pd.DataFrame(out)
        z=u.checkpoint(parts/f"{cid}_{sc}.csv.gz",sig,compute)
        rows.append(z)
        u.dump(a.out/"progress.json",{"completed_contexts":i,"total_contexts":len(tasks),"candidate_id":cid,"scenario":sc})
        say("PROFILE",i,len(tasks),sc,len(bands))
        if i%25==0:report(a,{"stage":"SED06b","status":"RUNNING","completed_contexts":i,"total_contexts":len(tasks)})
    z=pd.concat(rows,ignore_index=True)
    best=z[z.kind.eq("best_atmosphere")].dropna(axis=1,how="all")
    prof=z[z.kind.eq("axis_profile")].dropna(axis=1,how="all")
    ran=z[z.kind.eq("axis_range")].dropna(axis=1,how="all")
    res=z[z.kind.eq("residual")].dropna(axis=1,how="all")
    u.csv(a.out/"atmosphere_best_by_family.csv",best);u.csv(a.out/"parameter_profiles.csv.gz",prof);u.csv(a.out/"parameter_grid_ranges.csv",ran);u.csv(a.out/"photometric_residuals.csv",res)
    key=["candidate_id","scenario"]
    glob=best[best.family.eq("ALL")].copy()
    if len(glob)!=395 or glob.duplicated(key).any():raise ValueError("Missing global fit")
    te=ran[(ran.scope=="all_BD")&(ran.axis=="teff_K")&(ran.cutoff==4)][key+["range_min","range_max","touches_grid_edge","disconnected"]]
    glob=glob.merge(te,on=key,validate="one_to_one")
    # Expand duplicate contexts without recomputation.
    alias=pd.read_csv(a.out/"scenario_aliases.csv")
    v=alias.merge(glob.rename(columns={"scenario":"computed_scenario"}),on=["candidate_id","computed_scenario"],validate="many_to_one")
    u.csv(a.out/"teff_all_scenarios.csv",v)
    t=t.copy()
    t["strong_stable_diagnostic"]=(t.risk_BD_delta_min_available_contexts>=10)
    t["strong_stable_gof_mc_diagnostic"]=t.strong_stable_diagnostic&(~t.nircam_BD_gof_review)&(~t.legacy_BD_gof_review.eq(True))&t.nircam_risk_margin_exceeds_2MCSE&(~t.has_legacy_review|t.legacy_risk_margin_exceeds_2MCSE.eq(True))
    if int(t.strong_stable_gof_mc_diagnostic.sum())!=43:raise ValueError("Evidence diagnostic count changed")
    tab=t.merge(v[v.scenario.eq(NEW)][["candidate_id","teff_K","range_min","range_max","best_family","best_subfamily","touches_grid_edge","disconnected"]],on="candidate_id",validate="one_to_one")
    tab=tab.rename(columns={"teff_K":"review_best_teff_K","range_min":"review_delta_chi2_4_teff_min_K","range_max":"review_delta_chi2_4_teff_max_K"})
    u.csv(a.out/"candidate_physical_review_212.csv",tab)
    s=res.groupby(["scenario","source_class","photometry_source","band"],as_index=False).agg(n=("pull","size"),n_abs_pull_gt3=("abs_pull_gt3","sum"),median_pull=("pull","median"))
    u.csv(a.out/"band_residual_summary.csv",s)
    return {"n_candidates":212,"unique_profile_contexts":len(glob),"BD_class_grid_rows":len(g),"strong_stable_diagnostic":int(t.strong_stable_diagnostic.sum()),"strong_stable_gof_mc_diagnostic":int(t.strong_stable_gof_mc_diagnostic.sum()),"profile_rows":len(prof),"residual_rows":len(res),"note":"Descriptive discrete-grid profile ranges at delta chi2 1,4,9, not calibrated confidence intervals; all atmospheric parameters conditional on BD hypothesis. No photometric approval, final classification, radius or distance."}
def selftest():
    m=np.array([[1.,.1,1.],[.1,1.,.1]])
    y=np.array([2.,-.1,2.]);a,c=score(m,y,np.ones(3))
    assert np.argmin(c)==0 and a[1]>=0 and np.allclose(c,np.sum((m*a[:,None]-y)**2,axis=1))
    a,c=score(m,-np.ones(3),np.ones(3));assert np.all(a==0) and np.allclose(c,3)
    assert len(BANDS)==len(set(BANDS))==20
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/"sp_t1200g31nc_m0.0.gz"
        with gzip.open(path,"wt") as f:
            f.write("1201. 32. 0.28 0.00 1.0000E+05 0.00 1.00 1.00\nmicrons erg/cm^2/s/Hz\n")
        st=path.stat()
        row=SimpleNamespace(family="Bobcat",path=str(path),grid_row=0,teff_K=1201.,bytes=st.st_size,mtime_ns=st.st_mtime_ns)
        assert reconcile_teff(row,1200.)["status"]=="HEADER_VERIFIED_1K_LABEL_OFFSET"
        assert reconcile_teff(row,1190.)["status"]=="UNRESOLVED"
        row.teff_K=1202.
        assert reconcile_teff(row,1201.)["status"]=="UNRESOLVED"
        row.family="SAND"
        assert reconcile_teff(row,1200.)["status"]=="UNRESOLVED"
    say("PASS signed-flux profile and Bobcat header identity self-tests")
def main():
    p=argparse.ArgumentParser();p.add_argument("--bd",type=Path);p.add_argument("--self-test",action="store_true");a=p.parse_args()
    selftest()
    if a.self_test:return
    if not a.bd:p.error("--bd required")
    a.results=a.bd/"results";a.out=a.results/"sed06b_profiles_v2";a.out.mkdir(parents=True,exist_ok=True)
    info={"stage":"SED06b","status":"RUNNING"};report(a,info)
    try:
        prov={"code_sha":u.sha(Path(__file__)),"helper_hashes":{Path(k.__file__).name:u.sha(Path(k.__file__)) for k in [u,jw,stat,ev,ax,ext,screen]},"evidence_sha":EH,"context_sha":CH,"grid_input_hashes":jw.HASH,"prior_input_hashes":ev.HASH,"original_phot_sha":screen.PHOT_SHA,"prior_jwst_sha":stat.INPUT_HASH,"profile_cutoffs":list(CUTS),"teff_policy":"Retain original grid header Teff; independently verify Bobcat <=1 K offsets with original identity; other mismatches block profiles"}
        p=a.out/"provenance.json"
        if p.exists() and u.readj(p)!=prov:raise ValueError("Provenance changed")
        u.dump(p,prov)
        t,ctx,tasks=inputs(a);g,m,P=grid(a)
        info.update(status="COMPLETE_WITH_REVIEW",result=profiles(a,t,tasks,g,m,P))
    except Exception as exc:
        info.update(status="FAILED",error=type(exc).__name__+": "+str(exc));(a.out/"error.txt").write_text(traceback.format_exc(),encoding="utf-8");traceback.print_exc()
    finally:report(a,info);say(json.dumps(info,indent=2))
    if info["status"]=="FAILED":raise SystemExit(1)
if __name__=="__main__":main()
