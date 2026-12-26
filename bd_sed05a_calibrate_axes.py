#!/usr/bin/env python3
"""SED05a: native CAL aperture correction and parameter-axis evidence.
No changes to the frozen sample, original photometry or completed model grids.
Corrected fluxes are provisional until blending and calibration review.
"""
import argparse, collections, hashlib, json, re, sys, traceback, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import bd_sed04c_repair_v3 as util
import bd_sed04a_multiband_predictive as prev
import bd_sed03b_repair_screen as screen
import bd_sed02_assets as assets
from bd_sed04b_extra_bands import unique_dir
OLD=tuple(util.OLD)
EXTRA=("F090W","F200W","F356W","F410M")
CAL_HASH="198abeea5ae2a1841a24297fa5c65db6d54dd65ed622e3d4f1b4703ed2df3b1d"
FIT_HASH="99503adb9f49306f253eaa996c30f1675de1fad656c5b04373813efaa9516942"
NEW_K_HASH="1ddfec6c849303c2f30dcb62d26ca07321ed12592b847fc6676f48a88e0979f1"
EE_URL={"SW":"https://jwst-docs.stsci.edu/files/216457060/216457083/1/1762453590926/Encircled_Energy_SW_ETCv2.txt",
"LW":"https://jwst-docs.stsci.edu/files/216457060/216457084/1/1762453591836/Encircled_Energy_LW_ETCv2.txt"}
say=util.say;sha=util.sha;csv=util.csv;dump=util.dump;verify=util.verify
def report(a,info):
    dump(a.out/"summary.json",info)
    z=a.out/f"review_sed05a_{a.mode}.zip";tmp=z.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as f:
        for p in sorted(a.out.rglob("*")):
            if p.is_file() and p.suffix in (".csv",".json",".txt",".png") and p.name!="run.log" and "parts" not in p.relative_to(a.out).parts:
                f.write(p,str(p.relative_to(a.out)))
    tmp.replace(z)
def provenance(a,inputs):
    p=a.out/"provenance.json";data={"code_sha":sha(Path(__file__)),**inputs}
    if p.exists() and util.readj(p)!=data:raise ValueError("Input provenance changed; new output needed")
    dump(p,data)
def ee_factor(table,band,r):
    x=table.aper_radius.to_numpy(float);y=table[band].to_numpy(float)
    if len(x)<10 or not np.isfinite(x+y).all() or np.any(np.diff(x)<=0) or np.any(np.diff(y)<-1e-6) or np.any((y<=0)|(y>1)):raise ValueError("Invalid EE curve "+band)
    if not x.min()<=r<=x.max() or x.max()<1:raise ValueError("Unsupported aperture radius")
    E=lambda rr:float(np.interp(rr,x,y))
    # Approximate annulus subtraction: mean PSF surface brightness in the
    # annulus, whereas actual sky estimator is a clipped median.
    frac=E(r)-(r*r/(1.-.70**2))*(E(1.)-E(.70))
    if not 0<frac<=1:raise ValueError("Invalid aperture correction")
    return E(r),frac
def weighted(v,e):
    v=np.asarray(v,float);e=np.asarray(e,float)
    if not len(v) or not np.isfinite(v+e).all() or np.any(e<=0):raise ValueError("Invalid flux/error")
    w=1/e**2;f=float(np.sum(w*v)/w.sum());formal=float(1/np.sqrt(w.sum()))
    chi=float(np.sum(((v-f)/e)**2));dof=len(v)-1
    # Retain scatter inflation and conservative fully correlated-error bound
    # for repeat exposures within one visit; report formal uncertainty too.
    conservative=float(np.sum(w*e)/w.sum())
    return f,formal,max(conservative,formal*np.sqrt(max(1.,chi/max(1,dof)))),chi,dof
def get_tables(a):
    ledger=[];tables={};meta={}
    for channel,url in EE_URL.items():
        p=assets.get(url,a.assets/"sed05a_native_EE"/(channel+".txt"),ledger,limit=1024**2)
        tables[channel]=pd.read_csv(p,sep=r"\s+")
        meta[channel]={"path":str(p),"url":url,"sha256":sha(p)}
    return tables,meta
def cal(a):
    path=a.results/"sed04d_cal_v1/cal_aperture_measurements.csv";verify(path,CAL_HASH)
    t=pd.read_csv(path);targets=util.selected(a);ids=set(targets.candidate_id)
    if not set(t.candidate_id).issubset(ids) or len(t)!=7986:raise ValueError("CAL input mismatch")
    tables,meta=get_tables(a)
    s=unique_dir(a.results,"sed01_pm212_*","photometry_long_212.csv",screen.PHOT_SHA)
    p=s/"photometry_long_212.csv";phot=pd.read_csv(p)
    provenance(a,{"cal_sha":sha(path),"phot_sha":sha(p),"ee":meta,"calibration_floor":.05,"aperture_policy":"prefer 0.25 arcsec, use 0.40 if unavailable","visit_gap_days":1.0})
    q=t[t.status.eq("APERTURE_QC_REVIEW")].copy()
    if q.duplicated(["candidate_id","filename","band","aperture_arcsec"]).any():raise ValueError("Duplicated measurement")
    rows=[];cor=[]
    for r in q.to_dict("records"):
        b=r["band"];rad=float(r["aperture_arcsec"])
        channel="SW" if float(r["local_scale_arcsec"])<.045 else "LW"
        if b not in tables[channel]:raise ValueError("No native EE for "+b+"/"+channel)
        ee,frac=ee_factor(tables[channel],b,rad)
        f=float(r["aperture_flux_njy"]);e=float(r["aperture_error_njy"])
        if not np.isfinite(f+e) or e<=0:raise ValueError("Invalid QC flux")
        rows.append(dict(r,ee_channel=channel,ee=ee,ee_after_mean_sky=frac,total_flux_njy=f/frac,total_random_error_njy=e/frac,total_no_annulus_correction_njy=f/ee,approved_for_fit=False))
        cor.append(dict(band=b,channel=channel,aperture_arcsec=rad,EE=ee,EE_after_mean_sky=frac,apcorr=1/frac))
    z=pd.DataFrame(rows);csv(a.out/"native_aperture_corrected.csv",z)
    csv(a.out/"aperture_corrections.csv",pd.DataFrame(cor).drop_duplicates())
    # The two apertures share pixels: compare them but never count as two
    # independent measurements. Difference/combined error is descriptive only.
    pairs=[]
    for key,g in z.groupby(["candidate_id","band","filename"]):
        if len(g)==2:
            g=g.sort_values("aperture_arcsec");u,v=g.iloc[0],g.iloc[1]
            diff=v.total_flux_njy-u.total_flux_njy
            pairs.append(dict(candidate_id=key[0],band=key[1],filename=key[2],delta_njy=diff,diagnostic_pull=diff/np.hypot(u.total_random_error_njy,v.total_random_error_njy)))
    csv(a.out/"paired_aperture_comparison.csv",pd.DataFrame(pairs,columns=["candidate_id","band","filename","delta_njy","diagnostic_pull"]))
    pick=z.sort_values("aperture_arcsec").drop_duplicates(["candidate_id","band","filename"]).copy()
    visits=[];combined=[]
    for (cid,b),g in pick.groupby(["candidate_id","band"]):
        g=g.sort_values("mjd").copy()
        g["visit"]=np.cumsum(np.r_[False,np.diff(g.mjd.to_numpy(float))>1.0])
        vr=[]
        for visit,h in g.groupby("visit"):
            f,form,e,chi,dof=weighted(h.total_flux_njy,h.total_random_error_njy)
            row=dict(candidate_id=cid,band=b,visit=int(visit),mjd=float(np.mean(h.mjd)),n_exposures=len(h),flux_njy=f,formal_random_error_njy=form,conservative_random_error_njy=e,chi2=chi,dof=dof)
            vr.append(row);visits.append(row)
        v=pd.DataFrame(vr)
        f,form,e,chi,dof=weighted(v.flux_njy,v.conservative_random_error_njy)
        # Across visits, use the conservative repeat bound; do not infer
        # independence from the observing schedule alone.
        err=float(np.hypot(e,.05*abs(f)))
        combined.append(dict(candidate_id=cid,band=b,n_exposures=len(g),n_visits=len(v),flux_njy=f,random_error_njy=e,error_njy=err,visit_chi2=chi,visit_dof=dof,visit_consistency="REVIEW" if dof and chi/dof>9 else "NO_LARGE_DISAGREEMENT",has_existing_model_band=b in OLD+EXTRA,approved_for_fit=False))
    v=pd.DataFrame(visits);c=pd.DataFrame(combined);csv(a.out/"visit_photometry.csv",v);csv(a.out/"combined_photometry_review.csv",c)
    common=c[c.band.isin(OLD)].merge(phot[["candidate_id","band","flux_njy","corrected_error_catalog"]],on=["candidate_id","band"],suffixes=("_cal","_catalog"),validate="one_to_one")
    common["delta_njy"]=common.flux_njy_cal-common.flux_njy_catalog
    common["comparison_pull"]=common.delta_njy/np.hypot(common.error_njy,np.hypot(common.corrected_error_catalog,.05*abs(common.flux_njy_catalog)))
    csv(a.out/"original_band_crosscal.csv",common)
    # One candidate-band montage per 12 panels; choose representative exposure
    # by formal error, not measured flux. Preserve exact stamp pixels.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    roots=[a.results/"pm212_measurements_v1",a.results/"pm212_followup_v1"]
    ex=pick[~pick.band.isin(OLD)].sort_values("total_random_error_njy").drop_duplicates(["candidate_id","band"]).sort_values(["candidate_id","band"])
    plotdir=a.out/"cutout_review";plotdir.mkdir(exist_ok=True);missing=[]
    for j in range(0,len(ex),12):
        fig,axs=plt.subplots(4,3,figsize=(10,13))
        for ax in axs.flat:ax.axis("off")
        for ax,r in zip(axs.flat,ex.iloc[j:j+12].itertuples()):
            paths=[root/"patches"/r.filename.removesuffix("_cal.fits")/(str(r.candidate_id)+".npz") for root in roots]
            paths=[p for p in paths if p.is_file()]
            if not paths:
                missing.append(dict(candidate_id=r.candidate_id,filename=r.filename));continue
            p=paths[-1]
            with np.load(p,allow_pickle=False) as z0:
                im=z0["sci"].astype(float);dq=z0["dq"].astype(np.uint32)
                if str(z0["filename"])!=r.filename or str(z0["filter"])!=r.band:raise ValueError("Stamp mismatch")
            x,y=float(r.x),float(r.y);scale=float(r.local_scale_arcsec);n=int(np.ceil(1.5/scale))
            x0,x1=max(0,int(x)-n),min(im.shape[1],int(x)+n+1);y0,y1=max(0,int(y)-n),min(im.shape[0],int(y)+n+1)
            cut=im[y0:y1,x0:x1].copy()
            cut[(dq[y0:y1,x0:x1]&np.uint32(0xfffffffb))!=0]=np.nan
            finite=cut[np.isfinite(cut)]
            if not len(finite):continue
            lo,hi=np.percentile(finite,[5,99])
            ax.imshow(cut,origin="lower",cmap="gray",vmin=lo,vmax=max(hi,lo+1e-12),interpolation="nearest")
            for rad,color in [(float(r.aperture_arcsec),"cyan"),(.70,"orange"),(1.,"orange")]:
                ax.add_patch(Circle((x-x0,y-y0),rad/scale,fill=False,color=color,lw=.7))
            ax.set_title(f"{r.candidate_id} | {r.band} | S/N {r.total_flux_njy/r.total_random_error_njy:.1f}",fontsize=9)
        fig.tight_layout();fig.savefig(plotdir/f"cutouts_{j//12+1:02d}.png",dpi=130);plt.close(fig)
        say("CUTOUTS",min(j+12,len(ex)),len(ex))
    csv(a.out/"missing_cutouts.csv",pd.DataFrame(missing,columns=["candidate_id","filename"]))
    new=c[~c.band.isin(OLD)];eligible=new[new.has_existing_model_band]
    counts=new.groupby("band").candidate_id.nunique().rename("n_candidates").reset_index();csv(a.out/"corrected_extra_coverage.csv",counts)
    allcounts=new.groupby("candidate_id").band.nunique().reindex(sorted(ids),fill_value=0)
    csv(a.out/"corrected_coverage_212.csv",allcounts.rename("n_extra_review_bands").reset_index())
    return {"n_candidates":len(ids),"corrected_extra_sources":int(new.candidate_id.nunique()),"corrected_extra_pairs":len(new),"existing_grid_extra_sources":int(eligible.candidate_id.nunique()),"existing_grid_extra_pairs":len(eligible),"common_band_pairs":len(common),"common_band_abs_pull_le3":int(common.comparison_pull.abs().le(3).sum()),"approved_for_fit":0,"note":"Native simulated EE plus approximate mean-annulus correction; visual blending review and common-band validation required before likelihood."}
def flat(obj,prefix=""):
    if isinstance(obj,dict):
        for k,v in obj.items():yield from flat(v,prefix+"."+str(k) if prefix else str(k))
    elif isinstance(obj,(int,float,str,bool)) or obj is None:yield prefix,obj
def params(a):
    a.sed03a=a.results/"sed03a_pm212_v1"
    a.sed03b=a.results/"sed03b_pm212_v2"
    for n,h in screen.REVIEW.items():verify(a.sed03a/n,h)
    # Read validated cached grid metadata only; never reload spectral arrays.
    local=screen.local_grid(a)
    stars=util.readj(a.sed03a/"stars_done.json")
    p=a.sed03a/stars["grid_file"];verify(p,stars["grid_sha256"]);star=pd.read_csv(p)
    if len(local)!=157464 or len(star)!=1213:raise ValueError("Model inventory mismatch")
    kpath=a.results/"sed04d_fit_v1/new_library_nominal_k.csv";verify(kpath,NEW_K_HASH)
    wp=a.results/"sed04d_fit_v1/winners_212.csv";verify(wp,FIT_HASH)
    provenance(a,{"local_counts_sha":sha(a.sed03a/"local_family_counts.csv"),"stars_sha":sha(p),"new_k_sha":sha(kpath),"winners_sha":sha(wp)})
    axes=[];examples=[]
    for fam,g in local.groupby("family"):
        field=collections.defaultdict(collections.Counter)
        for raw in g.metadata.fillna("{}"):
            for key,v in flat(json.loads(raw)):
                field[key][str(v)]+=1
        for key,counts in sorted(field.items()):
            axes.append(dict(family=fam,field=key,n_present=sum(counts.values()),n_distinct=len(counts),examples=json.dumps(list(counts)[:12]),field_role="REVIEW_METADATA"))
        axes.append(dict(family=fam,field="teff_K",n_present=int(g.teff_K.notna().sum()),n_distinct=int(g.teff_K.nunique()),examples=json.dumps(sorted(g.teff_K.dropna().unique().tolist())[:12]),field_role="KNOWN_PHYSICAL_AXIS"))
        for pth in g.path.iloc[np.linspace(0,len(g)-1,min(len(g),12),dtype=int)]:
            examples.append(dict(family=fam,filename=Path(pth).name,parent=Path(pth).parent.name))
        say("PARAMETERS",fam,len(g),len(field))
    for key in ("teff_K","mh","logg"):
        if key not in star:raise ValueError("Missing PHOENIX axis "+key)
        axes.append(dict(family="PHOENIX",field=key,n_present=int(star[key].notna().sum()),n_distinct=int(star[key].nunique()),examples=json.dumps(sorted(star[key].dropna().unique().tolist())[:12]),field_role="KNOWN_PHYSICAL_AXIS"))
    csv(a.out/"physical_metadata_axes.csv",pd.DataFrame(axes));csv(a.out/"legacy_filename_examples.csv",pd.DataFrame(examples))
    known=pd.read_csv(kpath)
    known=pd.concat([known,pd.DataFrame([dict(family="PHOENIX",subfamily="PHOENIX",varied_axes=";".join(k for k in ("teff_K","mh","logg") if star[k].nunique()>1),nominal_k=1+sum(star[k].nunique()>1 for k in ("teff_K","mh","logg")),n_grid_rows=len(star),note="Actual cached grid axes plus scale; not final model-search penalty")])],ignore_index=True)
    csv(a.out/"known_nominal_k.csv",known)
    return {"atmospheric_rows":len(local),"stellar_rows":len(star),"metadata_fields":len(axes),"known_nominal_subfamilies":len(known),"note":"Evidence for final parameter policy. Legacy filename axes and discrete template selection require explicit physical interpretation; no final AIC."}
def selftest():
    table=pd.DataFrame({"aper_radius":[.01,.05,.1,.2,.25,.3,.4,.5,.7,1.,1.5],"F356W":[.02,.3,.5,.65,.7,.75,.8,.82,.86,.9,.95]})
    e,f=ee_factor(table,"F356W",.25);assert 0<f<e and abs(e-.7)<1e-12
    f,formal,err,chi,dof=weighted([-3.,1.],[2.,2.]);assert f==-1 and err>=2 and dof==1
def main():
    p=argparse.ArgumentParser();p.add_argument("--bd",type=Path,required=True);p.add_argument("--assets",type=Path,required=True);p.add_argument("--mode",choices=["cal","params"],required=True)
    a=p.parse_args();a.results=a.bd/"results";a.out=a.results/("sed05a_"+a.mode+"_v1");a.out.mkdir(parents=True,exist_ok=True)
    info={"stage":"SED05a","mode":a.mode,"status":"RUNNING"};report(a,info)
    try:
        selftest();say("START",a.mode);result=cal(a) if a.mode=="cal" else params(a)
        info.update(status="COMPLETE_WITH_REVIEW",result=result)
    except Exception as exc:
        info.update(status="FAILED",error=type(exc).__name__+": "+str(exc));(a.out/"error.txt").write_text(traceback.format_exc(),encoding="utf-8");traceback.print_exc()
    finally:report(a,info);say(json.dumps(info,indent=2))
    if info["status"]=="FAILED":raise SystemExit(1)
if __name__=="__main__":main()
