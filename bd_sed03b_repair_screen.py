#!/usr/bin/env python3
"""SED03b: repair duplicate knots in pinned extragalactic templates, evaluate
additional dust-screen sensitivity, and screen all 212 frozen sources.

The AIC below is conditional on a fixed grid row (only amplitude fitted).
It is NOT family-level AIC for optimized physical axes/redshift/dust.
No final classifications; no modifications to SED03a or raw inputs.
"""
import argparse, hashlib, json, subprocess, traceback, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import bd_sed03a_grid as base
import bd_sed02_assets as assets

BANDS=base.BANDS
TRAP=base.TRAP
PHOT_SHA=assets.PHOT_SHA
REVIEW={"summary.json":"1f575cb3b5c9e09649a45d7197a04b2fee16accc67253c98b682c6addbfc8031",
"extragal_done.json":"9bd853998d25d7632b83e676621d0735432c20e5754ea89d21488063d5035969",
"stars_done.json":"5efe8045da8c224060d20b0295a55fea15cdfb9b1d52abb2b09b8729fe862973",
"provenance.json":"83883e283df3f933e5388050b8225a31b0b72a230362a3a9c53e4ee993e089f3",
"local_family_counts.csv":"932329671e09ce66e1eb40d5722b55d7c6572ec5d617dfcd94974a4eaf3",
"extragal_failures.csv":"7f857816063a116378b3c7c1512883e3b72997a96131f684472a6a89bd6a8d50"}
DUST=[(0.,-.7)]+[(a,s) for s in (-.7,-1.2) for a in (.25,.5,1.,2.,3.,4.,6.)]
HOST={"S0_template_norm.sed","Sb_template_norm.sed","Spi4_template_norm.sed","M82_template_norm.sed"}
AMBIG={"CB1_0_LOIII4.sed","I22491_template_norm.sed.save"}
DUP_TOL=.001
def say(*x):print(*x,flush=True)
def readj(p):return json.loads(p.read_text())
def dump(p,x):base.dump(p,x)
def sha(p):return base.sha(p)
def csvwrite(p,t):base.csvwrite(p,t)
def verify(p,h):base.verify(p,h)
def class_extragal(fam,name):
    if fam!="Salvato_QSO" or name in HOST:return "Galaxy"
    if name in AMBIG:return "Galaxy_or_AGN"
    return "QSO_AGN"
def repair(w,f):
    w=np.asarray(w,float);f=np.asarray(f,float)
    if w.shape!=f.shape or not np.isfinite(w+f).all():raise ValueError("Nonfinite spectrum")
    k=np.argsort(w,kind="stable");w=w[k];f=f[k]
    u,start,count=np.unique(w,return_index=True,return_counts=True)
    lo=np.minimum.reduceat(f,start);hi=np.maximum.reduceat(f,start)
    rel=(hi-lo)/np.maximum(np.maximum(abs(hi),abs(lo)),1e-300)
    audit=[dict(wavelength_A=float(u[i]),n=int(count[i]),flux_min=float(lo[i]),flux_max=float(hi[i]),relative_spread=float(rel[i]))
           for i in np.flatnonzero(count>1)]
    # Equal knots are redundant. Tiny differences at a spectral splice are
    # averaged; larger discrepancies require inspection, never silently dropped.
    if any(x["relative_spread"]>DUP_TOL for x in audit):return None,None,audit
    return u,np.add.reduceat(f,start)/count,audit
def phot_rows(w,f,z,filters,igm):
    values=[];cover=[]
    for b in BANDS:
        fw,ft,den=filters[b];ow=w*(1+z)
        lo=max(fw[0],ow[0]);hi=min(fw[-1],ow[-1])
        if hi<=lo:raise ValueError("No overlap "+b)
        native=ow[np.searchsorted(ow,lo,"right"):np.searchsorted(ow,hi,"left")]
        filt=fw[np.searchsorted(fw,lo,"right"):np.searchsorted(fw,hi,"left")]
        x=np.unique(np.r_[lo,native,filt,hi]);q=np.r_[lo,filt,hi]
        cov=min(1.,float(TRAP(np.interp(q,fw,ft)/q,q)/den))
        if cov<base.MIN_COVERAGE:raise ValueError(f"Coverage {b} {cov:.6f}")
        wt=np.interp(x,fw,ft)/x;rest=x/(1+z)
        trans=np.ones(len(x));m=rest*1e4<1300
        if m.any() and z>0:trans[m]=igm.full_IGM(float(z),x[m]*1e4)
        if not np.isfinite(trans).all() or (trans<0).any() or (trans>1.00001).any():raise ValueError("Invalid IGM")
        # Explicit phenomenological foreground screens, not a full energy-
        # balance model. -0.7 follows Charlot & Fall (2000)'s effective slope;
        # -1.2 is a steeper sensitivity scenario, not a named SMC law.
        attenuation=10**(-.4*np.array([a*(rest/.55)**s for a,s in DUST]))
        y=np.interp(x,ow,f)*np.clip(trans,0,1)*wt
        v=TRAP(attenuation*y[None,:],x,axis=1)/TRAP(wt,x)
        values.append(v);cover.append(cov)
    v=np.array(values).T;mx=v.max(axis=1)
    if not np.isfinite(v).all() or (v<0).any() or (mx<=0).any():raise ValueError("Invalid model band flux")
    return v/mx[:,None],min(cover)
def self_test():
    w=np.array([100.,200.,200.,300.]);f=np.array([1.,2.,2.001,4.])
    a,b,d=repair(w,f);assert np.allclose(a,[100,200,300]) and np.isclose(b[1],2.0005) and len(d)==1
    a,b,d=repair(w,np.array([1,2,3,4]));assert a is None
    class Clear:
        def full_IGM(self,z,x):return np.ones_like(x)
    w=np.geomspace(.01,8.,5000);f=np.ones(len(w))
    filters={b:(q,np.ones(len(q)),float(TRAP(1/q,q))) for b,x in zip(BANDS,[1.,1.4,2.6,4.2]) for q in [np.linspace(x,x+.3,100)]}
    v,c=phot_rows(w,f,0,filters,Clear())
    assert np.allclose(v[0],1) and v[-1,0]<v[-1,-1] and c>.999
    a,b=fit_vector(np.array([[1.,2,3,4],[4.,3,2,1]]),np.array([2.,4,6,8]),np.ones(4))
    assert np.isclose(a[0],2) and np.isclose(b[0],0) and b[1]>0
    say("Duplicate knot, band integration, dust and signed-flux fit tests passed")
def extragal(a,filters,ledger,info):
    a.assets.joinpath("igm_inoue14").mkdir(parents=True,exist_ok=True)
    igm,rev=base.prepare_igm(a.assets/"igm_inoue14",ledger)
    if rev!="5c0792342ed556f0a3a2dcb5b90650261f94d5b3":raise ValueError("IGM revision changed")
    verified={r["path"]:r["sha256"] for r in readj(a.sed02/"downloads.json")}
    d=a.out/"extragal_parts";d.mkdir(exist_ok=True)
    grids=[];audits=[];failures=[]
    for fname,fam,n in (("eazy_probes.json","EAZY_FSPS",12),("cosmos_gal_probes.json","LePHARE_COSMOS",31),("salvato_qso_probes.json","Salvato_QSO",30)):
        items=readj(a.sed02/fname)
        if len(items)!=n or len({r["path"] for r in items})!=n:raise ValueError("Template inventory mismatch "+fam)
        for i,r in enumerate(items):
            p=Path(r["path"]);verify(p,verified[str(p)])
            stem=f"{fam}_{i:03d}";part=d/(stem+".csv.gz");receipt=d/(stem+".json")
            if part.exists() and receipt.exists():
                rec=readj(receipt);verify(part,rec["sha256"])
                if rec["path"]!=str(p):raise ValueError("Template shard mismatch")
                t=pd.read_csv(part)
            else:
                rows=[];dup=[];bad=[]
                try:
                    w,f=np.loadtxt(p,usecols=(0,1)).T;w,f,dup=repair(w,f)
                    if w is None:raise ValueError("Duplicate flux difference exceeds 0.1%")
                    w,f=base.clean(w/1e4,f,"lambda")
                    for z in base.ZGRID:
                        try:
                            v,c=phot_rows(w,f,z,filters,igm)
                            for (av,s),m in zip(DUST,v):
                                rows.append(dict(family=fam,path=str(p),source_class=class_extragal(fam,p.name),redshift=float(z),extra_av=av,dust_slope=s,coverage=c,**dict(zip(BANDS,m))))
                        except Exception as e:bad.append(dict(family=fam,path=str(p),redshift=float(z),reason=str(e)[:200]))
                except Exception as e:bad.append(dict(family=fam,path=str(p),redshift=None,reason=str(e)[:200]))
                t=pd.DataFrame(rows,columns=["family","path","source_class","redshift","extra_av","dust_slope","coverage",*BANDS])
                csvwrite(part,t);rec=dict(path=str(p),sha256=sha(part),duplicates=dup,failures=bad,rows=len(t));dump(receipt,rec)
            grids.append(t);audits.extend(dict(family=fam,path=str(p),**x) for x in rec["duplicates"]);failures.extend(rec["failures"])
            say("EXTRAGAL",fam,i+1,"/",n,"rows",len(t),"dup",len(rec["duplicates"]),"failures",len(rec["failures"]))
    t=pd.concat(grids,ignore_index=True)
    csvwrite(a.out/"extragal_extended_grid.csv.gz",t)
    csvwrite(a.out/"duplicate_knots.csv",pd.DataFrame(audits,columns=["family","path","wavelength_A","n","flux_min","flux_max","relative_spread"]))
    csvwrite(a.out/"extragal_failures.csv",pd.DataFrame(failures,columns=["family","path","redshift","reason"]))
    info["extragal"]=dict(n_rows=len(t),n_templates=int(t.path.nunique()),n_duplicate_knots=len(audits),n_failures=len(failures),
        base_rows=int(t.extra_av.eq(0).sum()),per_family={str(k):int(v) for k,v in t[t.extra_av.eq(0)].groupby("family").path.nunique().items()})
    return t
def local_grid(a):
    count=pd.read_csv(a.sed03a/"local_family_counts.csv")
    good=[]
    for r in count.itertuples(index=False):
        n=ok=0
        for p in sorted((a.sed03a/"parts"/r.family).glob("*.csv.gz")):
            rec=readj(p.with_suffix(".json"));verify(p,rec["sha256"])
            t=pd.read_csv(p)
            if len(t)!=rec["rows"] or not t.family.eq(r.family).all():raise ValueError("Atmosphere shard mismatch "+str(p))
            n+=len(t);g=t[t.status.eq("OK")].copy();ok+=len(g);good.append(g)
        if n!=r.n_files or ok!=r.ok:raise ValueError("Incomplete atmosphere shards "+r.family)
    t=pd.concat(good,ignore_index=True)
    if len(t)!=157464 or t.path.duplicated().any():raise ValueError("Atmosphere inventory mismatch")
    # Family is a spectral hypothesis, not a mass diagnosis. Warm atmospheric
    # templates are assigned a separate temperature-screened star class rather
    # than automatically being called brown dwarfs; boundary is operational.
    t["source_class"]=np.where(t.teff_K<2500,"BD_atmosphere","Star")
    return t
def fit_vector(m,y,s):
    w=1/s**2;den=(m*m)@w
    if (den<=0).any():raise ValueError("Nonpositive fit denominator")
    a=np.maximum(0,(m@(y*w))/den)
    chi=np.sum(((m*a[:,None]-y)/s)**2,axis=1)
    return a,chi
def screening(a,ext,info):
    p=a.sed01/"photometry_long_212.csv";verify(p,PHOT_SHA)
    data=pd.read_csv(p,dtype={"candidate_id":"int64"})
    if len(data)!=848 or data.candidate_id.nunique()!=212 or data.duplicated(["candidate_id","band"]).any():raise ValueError("Photometry inventory mismatch")
    t=local_grid(a)
    rec=readj(a.sed03a/"stars_done.json");p=a.sed03a/rec["grid_file"];verify(p,rec["grid_sha256"])
    stars=pd.read_csv(p)
    if len(stars)!=1213:raise ValueError("Stellar grid count mismatch")
    stars["source_class"]="Star"
    grid=pd.concat([t,stars,ext],ignore_index=True)
    cols=["source_class","family","path","redshift","extra_av","dust_slope","teff_K","column","metadata",*BANDS]
    for c in cols:
        if c not in grid:grid[c]=np.nan
    grid=grid[cols].copy()
    if not np.isfinite(grid[list(BANDS)].to_numpy()).all() or (grid[list(BANDS)]<0).any().any():raise ValueError("Bad model colors")
    # Compare fixed template rows only. Do not treat optimized grid axes as free
    # of selection cost in the eventual family-level AIC analysis.
    classes=["BD_atmosphere","Star","Galaxy","QSO_AGN","Galaxy_or_AGN"]
    best=[];rank=[]
    prepared={}
    for variant in ("base","dust_sensitivity"):
        for cl in classes:
            q=grid[grid.source_class.eq(cl)]
            if variant=="base":q=q[q.extra_av.fillna(0).eq(0)]
            if len(q):prepared[variant,cl]=(q.reset_index(drop=True),q[list(BANDS)].to_numpy(float))
    for cid,g in data.groupby("candidate_id"):
        q=g.set_index("band").loc[list(BANDS)]
        y=q.flux_njy.to_numpy(float);e=q.corrected_error_catalog.to_numpy(float)
        if not np.isfinite(y+e).all() or (e<=0).any():raise ValueError("Invalid target photometry")
        for floor in (0.,.05):
            s=np.hypot(e,floor*abs(y))
            for variant in ("base","dust_sensitivity"):
                candidates=[]
                for cl in classes:
                    if (variant,cl) not in prepared:continue
                    models,m=prepared[variant,cl];amp,chi=fit_vector(m,y,s);i=int(np.argmin(chi))
                    row=models.iloc[i].to_dict()
                    row.update(candidate_id=int(cid),variant=variant,error_floor_fraction=floor,
                         n_models_tested=len(models),amplitude_njy=float(amp[i]),chi2=float(chi[i]),
                         conditional_AIC=float(chi[i]+2),conditional_AICc=float(chi[i]+4))
                    for j,b in enumerate(BANDS):
                        row["observed_"+b]=float(y[j]);row["sigma_"+b]=float(s[j]);row["model_"+b]=float(amp[i]*m[i,j])
                    candidates.append(row)
                candidates.sort(key=lambda r:r["conditional_AIC"])
                if not all(x in {r["source_class"] for r in candidates} for x in classes[:4]):raise ValueError("Missing comparison class")
                for i,row in enumerate(candidates):
                    row["delta_conditional_AIC"]=row["conditional_AIC"]-candidates[0]["conditional_AIC"];row["rank"]=i+1;best.append(row)
                bd=next(x for x in candidates if x["source_class"]=="BD_atmosphere")
                comp=next(x for x in candidates if x["source_class"]!="BD_atmosphere")
                rank.append(dict(candidate_id=int(cid),variant=variant,error_floor_fraction=floor,
                    provisional_winner=candidates[0]["source_class"],winner_family=candidates[0]["family"],
                    best_chi2=candidates[0]["chi2"],gap_to_second=candidates[1]["delta_conditional_AIC"],
                    delta_BD_vs_competitor=comp["conditional_AIC"]-bd["conditional_AIC"],
                    ambiguous_gap_lt2=bool(candidates[1]["delta_conditional_AIC"]<2)))
    bt=pd.DataFrame(best);rt=pd.DataFrame(rank)
    csvwrite(a.out/"preliminary_best_by_class.csv",bt);csvwrite(a.out/"preliminary_rank_212.csv",rt)
    counts=rt.groupby(["variant","error_floor_fraction","provisional_winner"]).size().rename("n").reset_index()
    csvwrite(a.out/"preliminary_counts.csv",counts)
    # Grid-based colors only, not full spectral curves.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    pv=np.array([1.15408,1.50090,2.77623,4.40174])
    primary=bt[(bt.variant=="base")&(bt.error_floor_fraction==.05)]
    with PdfPages(a.out/"preliminary_SED_212.pdf") as pdf:
        for cid,g in primary.groupby("candidate_id"):
            fig,ax=plt.subplots(figsize=(7,4.5))
            r=g.iloc[0];ax.errorbar(pv,[r["observed_"+b] for b in BANDS],yerr=[r["sigma_"+b] for b in BANDS],fmt="ko",capsize=3,label="Observed")
            for row in g.to_dict("records"):
                ax.plot(pv,[row["model_"+b] for b in BANDS],"o--",ms=3,label=f'{row["source_class"]} ({row["conditional_AIC"]:.1f})')
            ax.set(xlabel="Pivot wavelength (micron)",ylabel="Flux density (nJy)",title=f"ID {cid} | conditional fixed-template AIC")
            ax.legend(fontsize=8);fig.tight_layout();pdf.savefig(fig);plt.close(fig)
    info["screening"]=dict(n_candidates=int(rt.candidate_id.nunique()),n_rank_rows=len(rt),n_grid_rows=len(grid),counts=counts.to_dict("records"))
def report(a,info):
    dump(a.out/"summary.json",info)
    z=a.out/"review_sed03b_pm212.zip";tmp=z.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as f:
        for p in sorted(a.out.iterdir()):
            if p.is_file() and p.suffix in {".json",".csv",".txt",".pdf"} and p.name!="run.log":f.write(p,p.name)
    tmp.replace(z);say("REVIEW_ZIP",z)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("sed01","sed02","sed03a","assets","out"):p.add_argument("--"+n,type=Path)
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args();self_test()
    if a.self_test:return
    if not all(getattr(a,n) for n in ("sed01","sed02","sed03a","assets","out")):p.error("all paths required")
    for n in ("sed01","sed02","sed03a","assets","out"):setattr(a,n,getattr(a,n).resolve())
    if a.out in {a.sed01,a.sed02,a.sed03a,a.assets}:raise ValueError("Separate output required")
    a.out.mkdir(parents=True,exist_ok=True)
    info=dict(stage="SED03b",status="RUNNING",fitting_performed=False,gate="PRELIMINARY_ONLY",
        note="Fixed-template conditional AIC (k=1 amplitude), not searched-family AIC. Dust screens are sensitivity only; warm atmosphere class boundary 2500 K is operational, not physical. Salvato pure hosts are galaxy, two uncertain templates remain a separate class. CIGALE/Larson/Morley not included; no final classifications.")
    try:
        for n,h in REVIEW.items():verify(a.sed03a/n,h)
        for n,h in (("summary.json",base.S02_SHA),("downloads.json",base.DOWNLOAD_SHA),("filters.json",base.FILTER_SHA)):verify(a.sed02/n,h)
        verify(a.sed01/"photometry_long_212.csv",PHOT_SHA)
        prov=dict(code=subprocess.check_output(["git","-C",str(Path(__file__).resolve().parent),"rev-parse","HEAD"],text=True).strip(),review=REVIEW,phot_sha=PHOT_SHA,sed02_sha=base.S02_SHA,dust=DUST,duplicate_tol=DUP_TOL)
        p=a.out/"provenance.json"
        if p.exists() and readj(p)!=json.loads(json.dumps(prov)):raise ValueError("Resume provenance mismatch")
        dump(p,prov)
        filters=base.load_filters(readj(a.sed02/"filters.json"));ledger=[]
        ext=extragal(a,filters,ledger,info);dump(a.out/"igm_ledger.json",ledger)
        report(a,info)
        if not all(info["extragal"]["per_family"].get(k,0)==n for k,n in (("EAZY_FSPS",12),("LePHARE_COSMOS",31),("Salvato_QSO",30))):
            info["status"]="TEMPLATE_REVIEW_REQUIRED";raise ValueError("At least one template still lacks valid grid coverage; inspect failures")
        screening(a,ext,info);info.update(status="PRELIMINARY_COMPLETE",fitting_performed=True)
    except Exception as e:
        if info["status"]=="RUNNING":info["status"]="FAILED"
        info["error"]=type(e).__name__+": "+str(e);(a.out/"error.txt").write_text(traceback.format_exc());say(info["error"])
    finally:report(a,info)
    if info["status"]!="PRELIMINARY_COMPLETE":raise SystemExit(1)
if __name__=="__main__":main()
