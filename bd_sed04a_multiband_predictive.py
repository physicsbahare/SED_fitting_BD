#!/usr/bin/env python3
"""SED04a: frozen-sample additional photometry, Larson templates, and
leave-one-band-out prediction. No new sample cuts or final classifications.

All cross-survey photometry remains separate pending association, aperture,
epoch and bandpass review. Predictive tests use the existing four signed fluxes.
"""
import argparse, hashlib, json, os, re, shutil, subprocess, tarfile, traceback, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from astropy.io import fits
from astropy import units as u
import bd_sed03a_grid as base
import bd_sed03b_repair_screen as screen
import bd_sed02_assets as assets

BANDS=base.BANDS
SEL_SHA="6afbbfdc09b0fbca5f2113a2af8e9cda9fc224d87df7d395d18fb1c25975415f"
RANK_SHA="46474c4f17aee118e7e1accbc8f18ada0d50a69cafb4a0a39a791a16660cb99d"
BEST_SHA="fc3788cc51a7a3a0b85d7ba27c070c9897e2da4805140d4049bcafb8293fc70e"
S03B_SHA="b0e3bb6d88b6c4a15cf20ded832aa3e2528d8bedb2f76a4ec7bf136d1dca2613"
LARSON="https://web.corral.tacc.utexas.edu/ceersdata/ancillary_data/LarsonSEDTemplates/LarsonSEDTemplates.tar.xz"
CLASSES=["BD_atmosphere","Star","Galaxy","QSO_AGN","Galaxy_or_AGN"]
def say(*x):print(*x,flush=True)
def readj(p):return json.loads(p.read_text())
def dump(p,x):base.dump(p,x)
def write(p,t):base.csvwrite(p,t)
def verify(p,h):base.verify(p,h)
def xyz(ra,dec):
    r,d=np.deg2rad(ra),np.deg2rad(dec)
    return np.column_stack([np.cos(d)*np.cos(r),np.cos(d)*np.sin(r),np.sin(d)])
def sep(d):return np.rad2deg(2*np.arcsin(np.clip(d/2,0,1)))*3600
def matches(ra,dec,targets):
    ra=np.asarray(ra,float);dec=np.asarray(dec,float)
    ok=np.flatnonzero(np.isfinite(ra+dec)&(abs(dec)<=90)&(ra>=0)&(ra<360))
    if len(ok)<2:raise ValueError("Too few valid catalog coordinates")
    tree=cKDTree(xyz(ra[ok],dec[ok]))
    d,j=tree.query(xyz(targets.RA,targets.Dec),k=2)
    d=sep(d);idx=ok[j[:,0]]
    unique=(d[:,0]<=.2)&(d[:,1]>=.4)
    for k in np.unique(idx[unique]):
        q=np.flatnonzero(unique&(idx==k))
        if len(q)>1:unique[q]=False
    return idx,d[:,0],d[:,1],unique

def unit_factor(col,documented=False):
    # COSMOS2025 and DJA documentation use microJy; keep missing-header
    # assumption explicit, and reject incompatible declared units.
    unit=col.unit
    if not unit:
        if documented:return 1000.,"documented_uJy_missing_TUNIT"
        raise ValueError("No flux unit: "+col.name)
    return float(u.Unit(unit).to(u.nJy)),str(unit)
def val(d,key,i):
    if key is None:return np.nan
    try:return float(d[key][i])
    except (TypeError,ValueError):return np.nan
def valid(f,e):
    return bool(np.isfinite(f) and np.isfinite(e) and e>0 and f not in (-99.,-999.,-9999.))
def file_info(p):
    s=p.stat();return dict(path=str(p),bytes=s.st_size,mtime_ns=s.st_mtime_ns)
def phot_catalog(path,targets,kind):
    rows=[];associations=[];schema=[]
    with fits.open(path,memmap=not str(path).endswith(".gz")) as h:
        if kind=="COSMOS2025":
            choices=[h["PHOTOMETRY HOTCOLD AND SE++"]]
        else:choices=[x for x in h if isinstance(x,fits.BinTableHDU)]
        table=None
        for q in choices:
            n={x.lower():x for x in q.columns.names}
            if {"ra","dec"}.issubset(n) and (kind=="COSMOS2025" or any("_flux_aper_" in x or "_tot_" in x for x in n)):
                table=q;break
        if table is None:raise ValueError("No documented photometry HDU")
        names={c.name.lower():c.name for c in table.columns}
        schema=[dict(path=str(path),hdu=table.name,column=c.name,unit=c.unit or "",format=c.format) for c in table.columns]
        d=table.data
        if kind=="COSMOS2025" and len(d)!=784016:raise ValueError("Unexpected COSMOS2025 row count")
        idx,dist,nextdist,unique=matches(d[names["ra"]],d[names["dec"]],targets)
        idcol=next((names[k] for k in ("id","number","source_id") if k in names),None)
        pairs=[]
        if kind=="COSMOS2025":
            for k in sorted(names):
                if k.startswith("flux_model_"):
                    band=k.removeprefix("flux_model_");err="flux_err-cal_model_"+band
                    if err in names:pairs.append((band,"SE++_model",k,err,None))
                elif k.startswith("flux_auto_"):
                    band=k.removeprefix("flux_auto_");err="flux_err_auto_"+band
                    if err in names:pairs.append((band,"PSF_corrected_auto",k,err,None))
        else:
            # Keep PSF/aperture-corrected totals separate from raw apertures.
            # Do not derive unverified total corrections or merge releases.
            for k in sorted(names):
                m=re.fullmatch(r"(.+)_tot_1",k)
                if m and m[1]+"_etot_1" in names:
                    pairs.append((m[1],"DJA_total_aper1",k,m[1]+"_etot_1",m[1]+"_flag_aper_1"))
                m=re.fullmatch(r"(.+)_flux_aper_1",k)
                if m and m[1]+"_fluxerr_aper_1" in names:
                    pairs.append((m[1],"DJA_raw_aper1",k,m[1]+"_fluxerr_aper_1",m[1]+"_flag_aper_1"))
        if not pairs:raise ValueError("No recognized flux/error column pairs")
        units={};usable=[]
        for band,method,f,e,flag in pairs:
            try:
                ff,fu=unit_factor(table.columns[names[f]],documented=True)
                ef,eu=unit_factor(table.columns[names[e]],documented=True)
            except Exception as exc:
                schema.append(dict(path=str(path),hdu=table.name,column=f,unit="",format="REJECTED_UNIT:"+str(exc)));continue
            usable.append((band,method,f,e,flag,ff,ef,fu,eu))
        for k,r in enumerate(targets.itertuples(index=False)):
            i=idx[k]
            cid=int(r.candidate_id)
            aid=str(d[idcol][i]) if idcol else str(i)
            warn=val(d,names.get("warn_flag"),i)
            blend=val(d,names.get("flag_blend"),i)
            starflag=val(d,names.get("flag_star"),i)
            associations.append(dict(candidate_id=cid,catalog=kind,path=str(path),nearest_catalog_id=aid,
                sep_arcsec=float(dist[k]),second_sep_arcsec=float(nextdist[k]),unique_match=bool(unique[k]),
                warn_flag=warn,flag_blend=blend,flag_star=starflag))
            if not unique[k]:continue
            for band,method,f,e,flag,ff,ef,fu,eu in usable:
                fv=val(d,names[f],i);ev=val(d,names[e],i)
                flagval=val(d,names.get(flag),i) if flag else np.nan
                wht=val(d,names.get("wht_"+band),i)
                flag_ok=(warn==0 and blend==0 and starflag==0) if kind=="COSMOS2025" else (flagval==0 if flag in names else False)
                coverage_ok=not np.isfinite(wht) or wht>0
                # Positive errors are required; signed low-SNR flux is retained.
                # This is a review flag, NOT a final band usability decision.
                status="MEASURED_REVIEW" if valid(fv,ev) and coverage_ok else "MISSING_OR_INVALID"
                if status=="MEASURED_REVIEW" and not flag_ok:status="FLAGGED_REVIEW"
                b=band.upper().removesuffix("-CLEAR")
                rows.append(dict(candidate_id=cid,catalog=kind,path=str(path),catalog_id=aid,
                    band=b,original_band=band,method=method,flux_njy=fv*ff,error_njy=ev*ef,
                    raw_flux=fv,raw_error=ev,flux_unit=fu,error_unit=eu,
                    wht=wht,band_flag=flagval,warn_flag=warn,flag_blend=blend,flag_star=starflag,
                    sep_arcsec=float(dist[k]),status=status,extra_band=b not in BANDS,
                    approved_for_fit=False))
    return pd.DataFrame(associations),pd.DataFrame(rows),pd.DataFrame(schema)

def catalog_step(a,targets):
    root=a.jwst/"PRIMER"
    paths=[]
    if root.is_dir():
        for p in root.rglob("*"):
            n=p.name.lower()
            if p.is_file() and "cosmos" in str(p.relative_to(root)).lower() and n.endswith((".fits",".fits.gz")) and any(x in n for x in ("phot","catalog","cat.fits","cat.fits.gz")) and not any(x in n for x in ("psf","_sci","_wht","_seg","_err","_resid")):
                paths.append(p)
    paths=sorted(set(paths))
    write(a.out/"primer_catalog_inventory.csv",pd.DataFrame([file_info(p) for p in paths],columns=["path","bytes","mtime_ns"]))
    m=[];f=[];s=[];audit=[]
    items=[("COSMOS2025",a.jwst/"COSMOS-Web/COSMOSWeb_mastercatalog_v1.1.fits")]+[("PRIMER",p) for p in paths]
    for kind,p in items:
        try:
            # Compressed large catalogs need a disk-backed copy in a later
            # explicit step rather than an unbounded in-memory FITS load.
            if str(p).endswith(".gz") and p.stat().st_size>120*1024**2:
                audit.append(dict(catalog=kind,path=str(p),status="LARGE_COMPRESSED_REVIEW"));continue
            ma,fl,sc=phot_catalog(p,targets,kind);m.append(ma);f.append(fl);s.append(sc)
            audit.append(dict(catalog=kind,path=str(p),status="OK",n_matches=int(ma.unique_match.sum()),n_measurements=len(fl)))
            say("CATALOG",kind,p.name,int(ma.unique_match.sum()),"matches")
        except Exception as e:
            audit.append(dict(catalog=kind,path=str(p),status="ERROR",reason=type(e).__name__+": "+str(e)[:300]));say("CATALOG_ERROR",p.name,str(e)[:200])
    M=pd.concat(m,ignore_index=True) if m else pd.DataFrame()
    F=pd.concat(f,ignore_index=True) if f else pd.DataFrame()
    S=pd.concat(s,ignore_index=True) if s else pd.DataFrame()
    write(a.out/"catalog_matches.csv",M);write(a.out/"additional_photometry_review.csv",F);write(a.out/"catalog_schema.csv",S);write(a.out/"catalog_audit.csv",pd.DataFrame(audit))
    if len(F):
        v=F[F.extra_band & F.status.eq("MEASURED_REVIEW")]
        coverage=v.groupby(["catalog","method","band"]).candidate_id.nunique().rename("n_candidates").reset_index()
        write(a.out/"extra_band_coverage.csv",coverage)
        counts=v.groupby("candidate_id").band.nunique().reindex(targets.candidate_id,fill_value=0)
    else:
        counts=pd.Series(0,index=targets.candidate_id)
    write(a.out/"additional_band_counts_212.csv",counts.rename("n_distinct_extra_band_labels").reset_index())
    return dict(n_primer_catalog_paths=len(paths),catalog_audit=audit,n_sources_with_candidate_extra_measurement=int((counts>0).sum()),
                note="Catalog matches are provisional; no duplicated bands enter fitting. Missing matches do not imply missing imaging coverage. Raw apertures are not total photometry.")

def cal_inventory(a,targets):
    root=a.sed01.parent/"pm212_followup_v1"
    p=root/"acquisition_audit.csv"
    verify(p,"1b7f2709b3a3ab91ceb058a69d05f46a6e1c0bd38572ade29e2c49a13ff08053")
    t=pd.read_csv(p)
    if not set(t.candidate_id).issubset(set(targets.candidate_id)):raise ValueError("Unexpected CAL candidate")
    q=t[t.status.eq("CACHED") & ~t["filter"].isin(BANDS)].copy()
    if q.candidate_id.nunique()!=140:raise ValueError("Reviewed CAL coverage count mismatch")
    v=q.groupby(["candidate_id","filter"],as_index=False).agg(n_cached_files=("filename","nunique"),first_mjd=("mjd","min"),last_mjd=("mjd","max"))
    write(a.out/"extra_cal_candidate_bands.csv",v)
    counts=v.groupby("filter").candidate_id.nunique().rename("n_candidates").reset_index()
    write(a.out/"extra_cal_band_counts.csv",counts)
    # Receipt coverage is not a validated flux measurement. A proper-motion
    # aware forced-photometry step must check masks, units and aperture/PSF.
    return dict(n_candidates=int(q.candidate_id.nunique()),n_candidate_band_pairs=len(v),n_cached_records=len(q),note="Previously reviewed cached CAL receipts only; no new photometry or downloads.")

def larson_step(a,filters):
    root=a.assets/"larson_2023";root.mkdir(parents=True,exist_ok=True)
    ledger=[];arc=assets.get(LARSON,root/"LarsonSEDTemplates.tar.xz",ledger,limit=100*1024**2)
    # Official recommendation: Set 1 + Set 4, age 6, 6.5, 7.
    wanted={f"binc100z001age{age}{suffix}.dat" for age in ("6","65","7") for suffix in ("","_cloudy")}
    files={};members=[]
    with tarfile.open(arc,"r:*") as tar:
        for m in tar:
            members.append(dict(name=m.name,size=m.size,is_file=m.isfile()))
            name=Path(m.name).name
            if m.isfile() and name in wanted:
                if name in files:raise ValueError("Duplicate Larson archive member "+name)
                if m.size>20*1024**2:raise ValueError("Oversize template")
                b=tar.extractfile(m).read()
                p=root/name
                if p.exists() and p.read_bytes()!=b:raise ValueError("Existing Larson template differs")
                if not p.exists():p.write_bytes(b)
                files[name]=p
    write(a.out/"larson_archive_inventory.csv",pd.DataFrame(members))
    if set(files)!=wanted:raise ValueError("Missing Set 1/4 templates: "+str(sorted(wanted-set(files))))
    igm,rev=base.prepare_igm(a.assets/"igm_inoue14",ledger)
    if rev!="5c0792342ed556f0a3a2dcb5b90650261f94d5b3":raise ValueError("Unexpected IGM revision")
    rows=[];fail=[]
    for name,p in sorted(files.items()):
        w,f=np.loadtxt(p,usecols=(0,1)).T;w,f,dups=screen.repair(w,f)
        if w is None:raise ValueError("Unresolved duplicate Larson knots")
        w,f=base.clean(w/1e4,f,"lambda")
        for z in base.ZGRID:
            try:
                vals,cov=screen.phot_rows(w,f,z,filters,igm)
                for (av,slope),v in zip(screen.DUST,vals):
                    rows.append(dict(family="Larson_BPASS_Cloudy",source_class="Galaxy",path=str(p),redshift=float(z),extra_av=av,dust_slope=slope,coverage=cov,**dict(zip(BANDS,v))))
            except Exception as e:fail.append(dict(path=str(p),redshift=float(z),reason=str(e)[:200]))
        say("LARSON",name,"rows total",len(rows))
    t=pd.DataFrame(rows)
    write(a.out/"larson_grid.csv.gz",t);write(a.out/"larson_failures.csv",pd.DataFrame(fail,columns=["path","redshift","reason"]))
    dump(a.out/"larson_sources.json",dict(downloads=ledger,templates=[dict(path=str(p),sha256=base.sha(p)) for p in files.values()]))
    if t.empty or t.path.nunique()!=6:raise ValueError("Incomplete Larson library")
    return t,dict(n_templates=6,n_grid_rows=len(t),n_redshift_failures=len(fail))

def grids(a):
    local=screen.local_grid(a)
    rec=readj(a.sed03a/"stars_done.json");p=a.sed03a/rec["grid_file"];verify(p,rec["grid_sha256"])
    star=pd.read_csv(p);star["source_class"]="Star"
    if len(star)!=1213:raise ValueError("Stellar inventory mismatch")
    # Verify every immutable extragal template shard rather than trust a
    # regenerated combined CSV or change reviewed input hashes.
    parts=[]
    for p in sorted((a.sed03b/"extragal_parts").glob("*.csv.gz")):
        rec=readj(p.with_name(p.name.removesuffix(".csv.gz")+".json"));verify(p,rec["sha256"])
        t=pd.read_csv(p)
        if len(t)!=rec["rows"]:raise ValueError("Extragal shard row mismatch")
        parts.append(t)
    if len(parts)!=73:raise ValueError("Extragal shard count mismatch")
    ext=pd.concat(parts,ignore_index=True)
    if len(ext)!=608820 or ext.path.nunique()!=73:raise ValueError("Extragal grid inventory mismatch")
    return local,star,ext

def select_predictions(m,Y,E,train):
    # Batched weighted least squares with nonnegative amplitude; choose
    # template solely from training bands, never use the held-out measurement.
    x=m[:,train];y=Y[:,train];e=E[:,train];w=1/e**2
    n=len(y);best=np.full(n,np.inf);ix=np.full(n,-1,dtype=int);am=np.full(n,np.nan)
    constant=np.sum(y*y*w,axis=1)
    for start in range(0,len(x),8192):
        q=x[start:start+8192];den=(q*q)@w.T;num=q@(y*w).T
        amp=np.divide(np.maximum(num,0),den,out=np.zeros_like(num),where=den>0)
        score=constant[None,:]-np.divide(np.maximum(num,0)**2,den,out=np.zeros_like(num),where=den>0)
        score[den<=0]=np.inf;score=np.maximum(score,0)
        j=np.argmin(score,axis=0);v=score[j,np.arange(n)]
        good=v<best
        best[good]=v[good];ix[good]=start+j[good];am[good]=amp[j,np.arange(n)][good]
    if (ix<0).any():raise ValueError("No eligible model")
    # Direct residual recomputation avoids round-off in the reported score.
    best=np.sum(((m[ix][:,train]*am[:,None]-y)/e)**2,axis=1)
    return ix,am,best

def predictions(a,phot,local,star,ext):
    # Keep only required columns; no reload of atmospheric spectra.
    cs=["source_class","family","path","redshift","extra_av","column","teff_K","dust_slope",*BANDS]
    grid=pd.concat([x.reindex(columns=cs) for x in (local,star,ext)],ignore_index=True)
    ids=np.array(sorted(phot.candidate_id.unique()),dtype=np.int64)
    Y=phot.pivot(index="candidate_id",columns="band",values="flux_njy").loc[ids,list(BANDS)].to_numpy(float)
    E=phot.pivot(index="candidate_id",columns="band",values="corrected_error_catalog").loc[ids,list(BANDS)].to_numpy(float)
    E=np.hypot(E,.05*abs(Y))
    if not np.isfinite(Y+E).all() or (E<=0).any():raise ValueError("Invalid observed photometry")
    out=[];full=[]
    # Two library variants: old base spectra and full dust-screen grid.
    for variant in ("base","dust_sensitivity"):
        for cl in CLASSES:
            q=grid[grid.source_class.eq(cl)]
            if variant=="base":q=q[q.extra_av.fillna(0).eq(0)]
            q=q.reset_index(drop=True);m=q[list(BANDS)].to_numpy(float)
            if not len(m) or not np.isfinite(m).all() or (m<0).any():raise ValueError("Invalid class grid "+cl)
            j,amp,chi=select_predictions(m,Y,E,np.arange(4))
            for i,k in enumerate(j):
                r=q.iloc[k];full.append(dict(candidate_id=int(ids[i]),variant=variant,source_class=cl,family=r.family,path=r.path,
                    redshift=r.redshift,extra_av=r.extra_av,dust_slope=r.dust_slope,column=r.column,teff_K=r.teff_K,
                    chi2=float(chi[i]),conditional_AIC=float(chi[i]+2),amplitude_njy=float(amp[i]),n_grid_rows=len(q)))
            for hold,b in enumerate(BANDS):
                train=np.delete(np.arange(4),hold);j,amp,chi=select_predictions(m,Y,E,train)
                pred=m[j,hold]*amp
                for i,k in enumerate(j):
                    r=q.iloc[k];out.append(dict(candidate_id=int(ids[i]),variant=variant,source_class=cl,held_out=b,family=r.family,path=r.path,
                      train_chi2=float(chi[i]),prediction_njy=float(pred[i]),observed_njy=float(Y[i,hold]),sigma_njy=float(E[i,hold]),
                      predictive_chi2=float(((Y[i,hold]-pred[i])/E[i,hold])**2)))
            say("PREDICTIVE",variant,cl,len(q))
    F=pd.DataFrame(full);L=pd.DataFrame(out)
    write(a.out/"extended_four_band_best.csv",F);write(a.out/"leave_one_band_out.csv",L)
    W=F.sort_values(["conditional_AIC","source_class"]).drop_duplicates(["candidate_id","variant"])
    write(a.out/"extended_four_band_winners.csv",W)
    G=L.groupby(["candidate_id","variant","source_class"],as_index=False).agg(predictive_chi2=("predictive_chi2","sum"),n_heldout=("held_out","nunique"))
    if not G.n_heldout.eq(4).all():raise ValueError("Incomplete held-out folds")
    write(a.out/"predictive_scores.csv",G)
    V=G.sort_values(["predictive_chi2","source_class"]).drop_duplicates(["candidate_id","variant"])
    write(a.out/"predictive_winners.csv",V)
    return dict(n_sources=len(ids),n_folds=len(L),n_models=len(grid),
        full_fit_counts=W.groupby(["variant","source_class"]).size().rename("n").reset_index().to_dict("records"),
        predictive_counts=V.groupby(["variant","source_class"]).size().rename("n").reset_index().to_dict("records"),
        note="Held-out prediction ranks are diagnostic; folds share data and are not independent. Conditional AIC ignores searched axes. No final class acceptance.")

def self_test():
    targets=pd.DataFrame(dict(RA=[150.],Dec=[2.]))
    i,d,n,ok=matches([150.,150.01],[2.,2.],targets)
    assert i[0]==0 and ok[0]
    i,d,n,ok=matches([150.,150.+.1/3600],[2.,2.],targets)
    assert not ok[0]
    m=np.array([[1.,1.,1.,1.],[1.,1.,1.,9.],[2.,1.,1.,2.]])
    Y=np.array([[1.,1.,1.,9.]]);E=np.ones_like(Y)
    j,amp,score=select_predictions(m,Y,E,np.array([0,1,2]))
    assert j[0]==0 and abs(amp[0]-1)<1e-12 and score[0]<1e-12
    j,amp,score=select_predictions(m,Y,E,np.arange(4));assert j[0]==1
    assert valid(-.1,.2) and not valid(-999,1) and not valid(0,0)
    say("PASS: spherical association, signed flux, and no held-out leakage")

def report(a,info):
    dump(a.out/"summary.json",info)
    z=a.out/"review_sed04a_pm212.zip";tmp=z.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as f:
        for p in sorted(a.out.iterdir()):
            if p.is_file() and p.suffix in (".json",".csv",".txt") and p.name!="run.log":f.write(p,p.name)
    tmp.replace(z)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("sed01","sed02","sed03a","sed03b","jwst","assets","out"):p.add_argument("--"+n,type=Path)
    p.add_argument("--self-test",action="store_true");a=p.parse_args();self_test()
    if a.self_test:return
    if not all(getattr(a,n) for n in ("sed01","sed02","sed03a","sed03b","jwst","assets","out")):p.error("all paths required")
    for n in ("sed01","sed02","sed03a","sed03b","jwst","assets","out"):setattr(a,n,getattr(a,n).resolve())
    if a.out in {a.sed01,a.sed02,a.sed03a,a.sed03b,a.jwst,a.assets}:raise ValueError("Separate output required")
    a.out.mkdir(parents=True,exist_ok=True)
    info=dict(stage="SED04a",status="RUNNING",blocks={},errors={},note="No final classifications or new survey photometry used in likelihood. CIGALE and Morley pending format/acquisition review.")
    try:
        verify(a.sed01/"sed_selected_212.csv",SEL_SHA);verify(a.sed01/"photometry_long_212.csv",screen.PHOT_SHA)
        verify(a.sed03b/"preliminary_rank_212.csv",RANK_SHA);verify(a.sed03b/"preliminary_best_by_class.csv",BEST_SHA);verify(a.sed03b/"summary.json",S03B_SHA)
        for n,h in screen.REVIEW.items():verify(a.sed03a/n,h)
        verify(a.sed02/"filters.json",base.FILTER_SHA)
        targets=pd.read_csv(a.sed01/"sed_selected_212.csv");phot=pd.read_csv(a.sed01/"photometry_long_212.csv")
        if len(targets)!=212 or targets.candidate_id.nunique()!=212 or len(phot)!=848 or set(targets.candidate_id)!=set(phot.candidate_id):raise ValueError("Frozen sample mismatch")
        prov=dict(code=subprocess.check_output(["git","-C",str(Path(__file__).resolve().parent),"rev-parse","HEAD"],text=True).strip(),
                  selected_sha=SEL_SHA,rank_sha=RANK_SHA,best_sha=BEST_SHA,sed03b_summary_sha=S03B_SHA)
        q=a.out/"provenance.json"
        if q.exists() and readj(q)!=prov:raise ValueError("Output provenance mismatch; use a new directory")
        dump(q,prov)
        rank=pd.read_csv(a.sed03b/"preliminary_rank_212.csv")
        r=rank[(rank.variant=="base")&np.isclose(rank.error_floor_fraction,.05)]
        d=r.delta_BD_vs_competitor
        write(a.out/"aic_penalty_sensitivity.csv",pd.DataFrame([dict(extra_k_BD=k,n_BD_preferred=int((d-2*k>0).sum()),n_delta_ge2=int((d-2*k>=2).sum()),n_delta_ge10=int((d-2*k>=10).sum())) for k in range(6)]))
        # Catalog issues must not block the model predictive experiment.
        try:info["blocks"]["catalogs"]=catalog_step(a,targets)
        except Exception as e:info["errors"]["catalogs"]=str(e);(a.out/"catalog_error.txt").write_text(traceback.format_exc())
        try:info["blocks"]["cal_coverage"]=cal_inventory(a,targets)
        except Exception as e:info["errors"]["cal_coverage"]=str(e);(a.out/"cal_coverage_error.txt").write_text(traceback.format_exc())
        report(a,info)
        # Existing saved model grids are used even if the public Larson
        # archive is temporarily inaccessible; record exactly which ran.
        filters=base.load_filters(readj(a.sed02/"filters.json"))
        local,star,ext=grids(a)
        try:
            larson,meta=larson_step(a,filters);ext=pd.concat([ext,larson],ignore_index=True);info["blocks"]["larson"]=meta
        except Exception as e:info["errors"]["larson"]=type(e).__name__+": "+str(e);(a.out/"larson_error.txt").write_text(traceback.format_exc());say("LARSON_ERROR",str(e))
        report(a,info)
        info["blocks"]["predictive"]=predictions(a,phot,local,star,ext)
        info["status"]="COMPLETE_WITH_REVIEW" if info["errors"] or any(x.get("status")!="OK" for x in info["blocks"].get("catalogs",{}).get("catalog_audit",[])) else "COMPLETE"
    except Exception as e:
        info["status"]="FAILED";info["errors"]["fatal"]=type(e).__name__+": "+str(e);(a.out/"error.txt").write_text(traceback.format_exc());say(info["errors"]["fatal"])
    finally:report(a,info);say(json.dumps(info,indent=2));say("REVIEW",a.out/"review_sed04a_pm212.zip")
    if info["status"]=="FAILED":raise SystemExit(1)
if __name__=="__main__":main()
