#!/usr/bin/env python3
"""SED05b: exploratory multiband comparison, plus full-grid nominal axis audit.
Never approves review photometry or promotes conditional scores to final AIC.
No spectral integration, acquisition, or alteration of earlier results.
"""
import argparse, hashlib, json, re, traceback, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import bd_sed04c_repair_v3 as u
import bd_sed04a_multiband_predictive as prev
import bd_sed03b_repair_screen as screen
from bd_sed04b_extra_bands import unique_dir

OLD=list(u.OLD)
EXTRA=["F090W","F200W","F356W","F410M"]
BANDS=OLD+EXTRA
CLASSES={"BD_atmosphere","Star","Galaxy","QSO_AGN","Galaxy_or_AGN"}
EXPECTED={
"combined_photometry_review.csv":"6c637849dd8eaded55cdd31aa305e6522823a6622303f30bc0e35946d7b9c38c",
"original_band_crosscal.csv":"a31335167419d04c7b979cd64d1b86815d1f75cd0b1f7891c64ef1dc21fca77e",
"best_by_class_212.csv":"648c9f1f94cf010bc4f06247c5429a7d84507e78ee35ead0efe8e2f77c3eec4c",
"input_grid_manifest.csv":"af980435ffa621c45dc25f6e5be3316877c256fc4c5e89f016b50eddf47b32aa"}
SAY=u.say
COLS=["family","source_class","path","column","teff_K","redshift","extra_av","dust_slope","population","model_id","age","tau","burst","metallicity","logU","EBV","alpha","teff","logg","fsed","meta","grid_row"]+BANDS
def report(a,info):
    u.dump(a.out/"summary.json",info)
    dest=a.out/"review_sed05b_multiband.zip";tmp=dest.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
        for p in sorted(a.out.iterdir()):
            if p.is_file() and p.suffix in (".csv",".json",".txt") and p.name!="run.log":
                z.write(p,p.name)
    tmp.replace(dest)
def read_verified(p):
    u.verify(p,EXPECTED[p.name]);return pd.read_csv(p)
def load(a):
    fit=a.results/"sed04d_fit_v1";cal=a.results/"sed05a_cal_v1"
    prior=read_verified(fit/"best_by_class_212.csv")
    manifest=read_verified(fit/"input_grid_manifest.csv")
    c=read_verified(cal/"combined_photometry_review.csv")
    cross=read_verified(cal/"original_band_crosscal.csv")
    s=unique_dir(a.results,"sed01_pm212_*","photometry_long_212.csv",screen.PHOT_SHA)
    ph=s/"photometry_long_212.csv";u.verify(ph,screen.PHOT_SHA);phot=pd.read_csv(ph)
    ids=np.sort(phot.candidate_id.unique())
    if len(ids)!=212 or len(phot)!=848 or phot.duplicated(["candidate_id","band"]).any():raise ValueError("Frozen photometry mismatch")
    if set(ids)!=set(u.selected(a).candidate_id):raise ValueError("Frozen candidate mismatch")
    if len(prior)!=212*2*5 or prior.duplicated(["candidate_id","variant","source_class"]).any() or set(prior.candidate_id)!=set(ids):raise ValueError("Prior class fits mismatch")
    if len(c)!=319 or c.duplicated(["candidate_id","band"]).any() or not set(c.candidate_id).issubset(ids):raise ValueError("CAL photometry mismatch")
    if c.approved_for_fit.astype(str).str.lower().ne("false").any():raise ValueError("Unexpected approved input; review policy changed")
    e=c[c.band.isin(EXTRA)].copy()
    if len(e)!=74 or e.candidate_id.nunique()!=46:raise ValueError("Extra-band inventory mismatch")
    if not np.isfinite(e[["flux_njy","error_njy"]].to_numpy(float)).all() or (e.error_njy<=0).any():raise ValueError("Invalid review flux")
    bad=set(cross.loc[cross.comparison_pull.abs()>3,"candidate_id"])
    e["source_crosscal"]=np.where(e.candidate_id.isin(bad),"DISCREPANT",np.where(e.candidate_id.isin(cross.candidate_id),"NO_GT3_PULL","NO_COMMON_BAND"))
    e["approved_for_fit"]=False
    u.csv(a.out/"exploratory_input_photometry.csv",e)
    roots={"existing":a.results/"sed04b_pm212_v1"/"parts","cigale":a.results/"sed04c_cigale_v3"/"parts","morley":a.results/"sed04c_morley_v2"}
    frames=[]
    for lib,g in manifest.groupby("library",sort=True):
        sub=[]
        for i,r in enumerate(g.itertuples(),1):
            if Path(r.file).name!=r.file:raise ValueError("Unsafe manifest path")
            p=roots[lib]/r.file;u.verify(p,r.sha256)
            t=pd.read_csv(p,usecols=lambda k:k in COLS+["status"])
            if len(t)!=r.rows or not t.status.eq("OK").all():raise ValueError("Grid shard failure "+r.file)
            if not set(BANDS).issubset(t):raise ValueError("Incomplete band grid")
            t=t.reindex(columns=COLS)
            if lib=="morley":t["teff_K"]=t.teff
            sub.append(t)
            if i%100==0:SAY("READ",lib,i,len(g))
        d=pd.concat(sub,ignore_index=True);d["library"]=lib;frames.append(d);SAY("LOADED",lib,len(d))
    grid=pd.concat(frames,ignore_index=True)
    if len(grid)!=1311755 or set(grid.source_class)!=CLASSES:raise ValueError("Unexpected combined grid")
    m=grid[BANDS].to_numpy(float)
    if not np.isfinite(m).all() or (m<0).any() or not np.allclose(m[:,:4].max(axis=1),1,atol=1e-8,rtol=1e-6):raise ValueError("Invalid synthetic flux")
    prov={"code_sha":u.sha(Path(__file__)),"manifest_sha":EXPECTED["input_grid_manifest.csv"],"input_hashes":EXPECTED,"phot_sha":u.sha(ph),"bands":BANDS,"original_floor":.05,"extra_errors":"already include 5 percent floor","policy":"exploratory only; no S/N cut; same bands across classes; no automatic approval"}
    p=a.out/"provenance.json"
    if p.exists() and u.readj(p)!=prov:raise ValueError("Provenance changed")
    u.dump(p,prov)
    return grid,phot,prior,e,ids

NUM=r"[+-]?\d+(?:\.\d+)?"
def extract(pattern,name):
    m=re.search(pattern,name,re.I)
    if m is None:return None
    return m.groups()
def axes_for(fam,name):
    # Full path names, not a subset of example names. Parse model coordinates;
    # a quality/convergence label is not a physical fitted parameter.
    if fam=="Flame_Skimmer":
        q=extract(r"teff_("+NUM+r")_grav_("+NUM+r")_mh_("+NUM+r")_co_("+NUM+r")",name)
        if q is None:return None,None
        k=extract(r"logkzz_("+NUM+r")",name)
        deq=k is not None and float(k[0])!=0.
        return ("disequilibrium" if deq else "equilibrium"),dict(zip(["teff","gravity","metallicity","co"],map(float,q)),**({"logkzz":float(k[0])} if deq else {}))
    if fam=="Elf_Owl":
        q=extract(r"logzz_("+NUM+r")_teff_("+NUM+r")_grav_("+NUM+r")_mh_("+NUM+r")_co_("+NUM+r")",name)
        return "default",None if q is None else dict(zip(["logkzz","teff","gravity","metallicity","co"],map(float,q)))
    if fam=="LOWZ":
        q=extract(r"Teff_("+NUM+r")_logg_("+NUM+r")_logZ_("+NUM+r")_CtoO_("+NUM+r")_logKzz_("+NUM+r")",name)
        return "default",None if q is None else dict(zip(["teff","logg","metallicity","co","logkzz"],map(float,q)))
    if fam=="SAND":
        q=extract(r"SAND_z("+NUM+r")_a("+NUM+r")_t("+NUM+r")_g("+NUM+r")_",name)
        return "default",None if q is None else dict(zip(["metallicity","alpha_fe","teff","logg"],map(float,q)))
    if fam=="Bobcat":
        q=extract(r"^sp_t("+NUM+r")g("+NUM+r")nc_m("+NUM+r")(.*)\.gz$",name)
        if q is None or q[3]:return "default",None
        return "default",dict(zip(["teff","gravity","metallicity"],map(float,q[:3])))
    if fam.startswith("ATMO2020pp"):
        q=extract(r"_t("+NUM+r")_g("+NUM+r")_([pm])("+NUM+r")_kg_g("+NUM+r")\.dat$",name)
        if q is None:return "default",None
        return "default",dict(teff=float(q[0]),logg=float(q[1]),metallicity=float(q[3])*(-1 if q[2].lower()=="m" else 1),gamma=float(q[4]))
    if fam.startswith("ATMO2020"):
        q=extract(r"spec_t("+NUM+r")_lg("+NUM+r")_",name)
        return "default",None if q is None else dict(zip(["teff","logg"],map(float,q)))
    return "default",None

def audit(a,g):
    # Assign fit subfamilies and count actual physical axes per searched class.
    # Treat empirical template identity as a separate discrete search, not k=1.
    g["subfamily"]=g.family.astype(str)
    flame=g.family.eq("Flame_Skimmer")
    kzz=pd.to_numeric(g.loc[flame,"path"].str.extract(r"logkzz_("+NUM+r")",flags=re.I,expand=False),errors="coerce").fillna(0.)
    g.loc[flame,"subfamily"]=np.where(kzz.ne(0.),"Flame_Skimmer_DEQ","Flame_Skimmer_EQ")
    ci=g.family.eq("CIGALE_BC03")
    g.loc[ci,"subfamily"]=g.loc[ci,"population"]
    results=[];details=[];fail=[]
    physical=set(g[g.library.eq("existing") & g.redshift.isna()].family)
    # PHOENIX metallicity and logg are in the validated original grid.
    star_grid=None
    try:
        root=a.results/"sed03a_pm212_v1";rec=u.readj(root/"stars_done.json")
        p=root/rec["grid_file"];u.verify(p,rec["grid_sha256"])
        star_grid=pd.read_csv(p)
        if len(star_grid)!=1213:raise ValueError("PHOENIX count")
    except Exception as exc:
        SAY("PHOENIX METADATA REVIEW",str(exc))
    for (fam,sub,cl),h in g.groupby(["family","subfamily","source_class"],sort=True):
        arrays={};unknown=0;discrete=0;method="physical grid axes"
        if fam=="CIGALE_BC03":
            arrays={k:h[k] for k in ["age","tau","burst","metallicity","logU","EBV","redshift","alpha"]}
        elif fam=="Morley2012":
            arrays={k:pd.to_numeric(h[k],errors="coerce") for k in ["teff","logg","fsed"]}
        elif fam=="PHOENIX":
            if star_grid is None:unknown=len(h)
            else:
                t=h[["path","column"]].merge(star_grid[["path","column","teff_K","mh","logg"]],on=["path","column"],how="left",validate="one_to_one")
                arrays={k:t[k] for k in ["teff_K","mh","logg"]}
        elif fam in physical:
            parsed=[]
            for p in h.path:
                regime,row=axes_for(fam,Path(p).name)
                if row is None:unknown+=1
                else:parsed.append(row)
            if parsed:arrays={k:pd.Series([r.get(k,np.nan) for r in parsed]) for k in parsed[0]}
            if unknown:fail.append(dict(family=fam,subfamily=sub,source_class=cl,n_unparsed=unknown))
        else:
            method="conditional on a discrete template; family search penalty unresolved"
            discrete=h.path.nunique()
            arrays={k:h[k] for k in ["redshift","extra_av","dust_slope"] if h[k].notna().any()}
        for variant in (["base","dust_sensitivity"] if method.startswith("conditional") else ["both"]):
            vals=arrays
            if variant=="base":
                b=h[h.extra_av.fillna(0).eq(0)];vals={k:b[k] for k in arrays}
            elif variant=="dust_sensitivity":b=h
            else:b=h
            varied=[]
            for k,v in vals.items():
                n=int(v.nunique(dropna=True));present=int(v.notna().sum())
                details.append(dict(family=fam,subfamily=sub,source_class=cl,variant=variant,axis=k,n_distinct=n,n_present=present))
                if n>1:varied.append(k)
                if not method.startswith("conditional") and present!=len(h):unknown=max(unknown,len(h)-present)
            # Unknown or unparsed fields must not silently yield a smaller k.
            k=1+len(varied) if arrays and unknown==0 else np.nan
            results.append(dict(family=fam,subfamily=sub,source_class=cl,variant=variant,n_grid_rows=len(b),varied_axes=";".join(varied),nominal_k=k,unresolved_rows=unknown,discrete_template_count=discrete,method=method))
        SAY("AXES",fam,sub,cl,"unresolved",unknown)
    u.csv(a.out/"axis_cardinalities.csv",pd.DataFrame(details))
    u.csv(a.out/"nominal_parameter_counts.csv",pd.DataFrame(results))
    u.csv(a.out/"unresolved_filename_axes.csv",pd.DataFrame(fail,columns=["family","subfamily","source_class","n_unparsed"]))

def fit(a,g,phot,prior,e,ids):
    y=phot.pivot(index="candidate_id",columns="band",values="flux_njy").loc[ids,OLD]
    err=phot.pivot(index="candidate_id",columns="band",values="corrected_error_catalog").loc[ids,OLD]
    groups={}
    for v in ("base","dust_sensitivity"):
        q=g if v=="dust_sensitivity" else g[g.extra_av.fillna(0).eq(0)]
        groups[v]=[(key,h.index.to_numpy(),h[BANDS].to_numpy(float)) for key,h in q.groupby(["source_class","family","subfamily"],sort=True)]
    parts=a.out/"parts";parts.mkdir(exist_ok=True)
    rows=[]
    for i,(cid,h) in enumerate(e.groupby("candidate_id",sort=True),1):
        h=h.set_index("band").loc[[b for b in EXTRA if b in set(h.band)]]
        bands=OLD+list(h.index);ind=np.array([BANDS.index(b) for b in bands])
        f0=y.loc[cid].to_numpy(float);s0=np.hypot(err.loc[cid].to_numpy(float),.05*abs(f0))
        yy=np.r_[f0,h.flux_njy.to_numpy(float)];ss=np.r_[s0,h.error_njy.to_numpy(float)]
        if not np.isfinite(yy+ss).all() or (ss<=0).any():raise ValueError("Invalid observed bands")
        def run():
            rr=[]
            for v,gg in groups.items():
                for (cl,fam,sub),idx,m in gg:
                    # Slice the model to precisely the same valid observed bands.
                    x=m[:,ind]
                    j,amp,chi=prev.select_predictions(x,yy[None,:],ss[None,:],np.arange(len(ind)))
                    best=g.loc[idx[int(j[0])]]
                    rec=best.to_dict();rec.update(candidate_id=int(cid),variant=v,n_bands=len(ind),bands=";".join(bands),chi2=float(chi[0]),conditional_AIC=float(chi[0]+2),amplitude_njy=float(amp[0]),n_grid_rows=len(idx),source_crosscal=h.source_crosscal.iloc[0],approved_for_fit=False)
                    for k,b in enumerate(bands):
                        rec["obs_"+b]=yy[k];rec["err_"+b]=ss[k]
                        rec["pred_"+b]=float(x[int(j[0]),k]*amp[0])
                    rr.append(rec)
            return pd.DataFrame(rr)
        t=u.checkpoint(parts/f"candidate_{cid}.csv",{"candidate_id":int(cid),"bands":bands,"flux":yy.tolist(),"err":ss.tolist()},run)
        rows.append(t)
        u.dump(a.out/"progress.json",{"fitted_extra_candidates":i,"total_extra_candidates":46})
        SAY("MULTIBAND FIT",i,46)
    family=pd.concat(rows,ignore_index=True);u.csv(a.out/"extra_best_by_family.csv",family)
    key=["candidate_id","variant","source_class"]
    b=family.sort_values(["chi2","family","subfamily"],kind="stable").drop_duplicates(key)
    if len(b)!=46*2*5:raise ValueError("Incomplete multiband fits")
    u.csv(a.out/"extra_best_by_class.csv",b)
    prior=prior.copy();prior["n_bands"]=4;prior["bands"]=";".join(OLD);prior["source_crosscal"]="ORIGINAL_ONLY"
    allout=[]
    scenarios={"original_four":set(),"all_extra_review":set(e.candidate_id),"exclude_crosscal_discrepant":set(e.loc[e.source_crosscal.ne("DISCREPANT"),"candidate_id"])}
    for name,sids in scenarios.items():
        p=pd.concat([prior[~prior.candidate_id.isin(sids)],b[b.candidate_id.isin(sids)]],ignore_index=True)
        p["scenario"]=name
        if len(p)!=212*2*5 or p.duplicated(key).any():raise ValueError("Sample or class membership changed")
        allout.append(p)
    t=pd.concat(allout,ignore_index=True);u.csv(a.out/"best_by_class_all_scenarios_212.csv",t)
    k=["scenario","variant","candidate_id"]
    w=t.sort_values(["chi2","source_class"],kind="stable").drop_duplicates(k).copy()
    bd=t[t.source_class.eq("BD_atmosphere")].set_index(k).chi2
    other=t[~t.source_class.eq("BD_atmosphere")].groupby(k).chi2.min()
    w=w.merge((other-bd).rename("delta_conditional_AIC_BD").reset_index(),on=k,validate="one_to_one")
    w["is_provisional_multiband"]=w.n_bands.gt(4)
    u.csv(a.out/"winners_all_scenarios_212.csv",w)
    cnt=w.groupby(["scenario","variant","source_class"]).size().rename("n").reset_index()
    u.csv(a.out/"class_counts.csv",cnt)
    change=w[w.scenario.ne("original_four")].merge(w[w.scenario.eq("original_four")][["variant","candidate_id","source_class","delta_conditional_AIC_BD"]],on=["variant","candidate_id"],suffixes=("","_original"),validate="many_to_one")
    change["changed_class"]=change.source_class.ne(change.source_class_original)
    u.csv(a.out/"classification_changes.csv",change)
    return dict(n_candidates=212,n_grid_rows=len(g),n_extra_pairs=len(e),n_extra_candidates=len(scenarios["all_extra_review"]),n_extra_candidates_without_crosscal_discrepancy=len(scenarios["exclude_crosscal_discrepant"]),counts=cnt.to_dict("records"),note="Exploratory CAL photometry only, conditional AIC=chi2+2; no final classification or physical confirmation.")
def selftest():
    eq,axes=axes_for("Flame_Skimmer","spectra_teff_500_grav_100_mh_+0.0_co_1.5_R30000.nc")
    assert eq=="equilibrium" and len(axes)==4
    deq,axes=axes_for("Flame_Skimmer","spectra_logkzz_7_teff_500_grav_100_mh_+0.0_co_1.5_R30000.nc")
    assert deq=="disequilibrium" and axes["logkzz"]==7
    assert axes_for("ATMO2020pp_Meisner","spec_jwst_t225_g3.0_m0.5_kg_g1.25.dat")[1]["metallicity"]==-.5
    assert axes_for("SAND","SAND_z-0.15_a-0.05_t1100_g4.0_bronze.fits")[1]["alpha_fe"]==-.05
    m=np.array([[1.,.1,1.],[.1,1.,.1]])
    y=np.array([[2.,-.1,2.]])
    err=np.ones_like(y)
    j,amp,chi=prev.select_predictions(m,y,err,np.arange(3))
    assert j[0]==0 and amp[0]>0 and np.isclose(chi[0],np.sum((y[0]-amp[0]*m[0])**2))
    SAY("PASS: physical filename parsing and signed-flux likelihood")
def main():
    p=argparse.ArgumentParser();p.add_argument("--bd",type=Path);p.add_argument("--self-test",action="store_true");a=p.parse_args()
    selftest()
    if a.self_test:return
    if not a.bd:p.error("--bd required")
    a.results=a.bd/"results";a.out=a.results/"sed05b_multiband_v1";a.out.mkdir(parents=True,exist_ok=True)
    info={"stage":"SED05b","status":"RUNNING"};report(a,info)
    try:
        grid,phot,prior,e,ids=load(a)
        audit(a,grid);report(a,info)
        result=fit(a,grid,phot,prior,e,ids)
        info.update(status="COMPLETE_WITH_REVIEW",result=result)
    except Exception as exc:
        info.update(status="FAILED",error=type(exc).__name__+": "+str(exc));(a.out/"error.txt").write_text(traceback.format_exc(),encoding="utf-8");traceback.print_exc()
    finally:report(a,info);SAY(json.dumps(info,indent=2))
    if info["status"]=="FAILED":raise SystemExit(1)
if __name__=="__main__":main()
