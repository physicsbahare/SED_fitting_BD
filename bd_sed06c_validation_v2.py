#!/usr/bin/env python3
"""SED06c: audit legacy photometry independently of the BD hypothesis,
and render verified native spectra for all 212 candidates.
No photometry is changed, no refit or candidate rejection is performed.
"""
import argparse, hashlib, json, traceback, zipfile, tempfile
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd
from astropy.io import fits,votable
from astropy import units as au
import bd_sed04c_repair_v3 as u
import bd_sed04b_extra_bands as ext
import bd_sed03a_grid as base
import bd_sed03b_repair_screen as screen
import bd_sed03c_verified_curves as curves
import bd_sed04a_multiband_predictive as catmod
import bd_sed05d_full_jwst_review as jw
import bd_sed06a_evidence as ev

HASH={
"candidate_physical_review_212.csv":"ace504589e16fe922be699a0aa79f2f503d32e22f773529b3d8e4bd9d93411de",
"photometric_residuals.csv":"59dd57dd6a20247db017ab418483e8dde0ddbb9721482929bbb9fc32b5d20451",
"scenario_aliases.csv":"7824ccfea3c92193a2b3568138da82bcf9d90d09ef1e92ead0a0f141dceb1555",
"teff_all_scenarios.csv":"198b800b25c26bed4f1cbf2d1cc19a2c002bf8a44194520cef531e9af52ea0c6"}
OLD=list(ev.OLD);LEGACY=list(ev.LEGACY);BANDS=list(ev.BANDS)
BD="BD_atmosphere";BASE=ev.BASE;NEW=ev.NEW
def say(*x):print(*x,flush=True)
def read(p):
    u.verify(p,HASH[p.name]);return pd.read_csv(p)
def report(a,info):
    u.dump(a.out/"summary.json",info)
    p=a.out/"review_sed06c_validation.zip";tmp=p.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
        for f in sorted(a.out.iterdir()):
            if f.is_file() and f.suffix in (".csv",".json",".txt",".pdf",".png") and f.name!="run.log":
                z.write(f,f.name)
    tmp.replace(p)
def inputs(a):
    r=a.results;root=r/"sed06b_profiles_v2"
    t=read(root/"candidate_physical_review_212.csv")
    residuals=read(root/"photometric_residuals.csv")
    alias=read(root/"scenario_aliases.csv")
    teff=read(root/"teff_all_scenarios.csv")
    ids=set(u.selected(a).candidate_id)
    if len(t)!=212 or set(t.candidate_id)!=ids or len(residuals)!=12355 or len(alias)!=636 or len(teff)!=636:
        raise ValueError("Unexpected SED06b membership")
    best=ev.read(r/"sed05f_legacy_v1/best_by_class_212.csv")
    if len(best)!=2120 or best.duplicated(["candidate_id","scenario","source_class"]).any():
        raise ValueError("Invalid saved class fits")
    if set(best.candidate_id)!=ids:raise ValueError("Frozen sample changed")
    if t.photometry_approved_beyond_original_four.astype(str).str.lower().ne("false").any():
        raise ValueError("Photometry approval policy changed")
    return t,residuals,alias,teff,best

def catalog_index(values):
    # FITS integer columns use big-endian byte order. Convert only the
    # identifier vector to native byte order before pandas hashes it.
    ids=np.asarray(values)
    if ids.ndim!=1 or ids.dtype.kind not in ("i","u"):
        raise ValueError("Expected integer FITS catalog identifiers")
    native=ids.astype(ids.dtype.newbyteorder("="),copy=True)
    if not native.dtype.isnative or not np.array_equal(ids,native):
        raise ValueError("Catalog ID byte-order conversion changed values")
    index=pd.Index(native)
    if not index.is_unique:raise ValueError("Nonunique catalog ID")
    return index

def selftest():
    # Actual synthetic FITS binary table, not just a native NumPy array.
    with tempfile.TemporaryDirectory() as root:
        p=Path(root)/"endian_test.fits"
        ids=np.array([7,784016,2**40],dtype=np.int64)
        f=np.array([-12.5,0.,0.125],dtype=np.float64)
        tab=fits.BinTableHDU.from_columns([
            fits.Column(name="ID",format="K",array=ids),
            fits.Column(name="FLUX",format="D",array=f)])
        tab.writeto(p)
        with fits.open(p,memmap=True) as h:
            d=h[1].data
            ix=catalog_index(d["ID"])
            assert [ix.get_loc(int(i)) for i in ids]==[0,1,2]
            assert float(d["FLUX"][ix.get_loc(7)])==-12.5
            assert np.array_equal(np.asarray(ix),ids)
    try:catalog_index(np.array([7,7],dtype=">i8"))
    except ValueError:pass
    else:raise AssertionError("Duplicate identifiers accepted")
    say("PASS: FITS big-endian IDs, signed flux, exact ID lookup, duplicate rejection")

def audit(a,t):
    r=a.results
    q=ev.read(r/"sed05f_legacy_v1/legacy_photometry_review.csv")
    q=q[q.use_in_legacy_sensitivity.eq(True)].copy()
    if len(q)!=723 or q.candidate_id.nunique()!=145 or q.duplicated(["candidate_id","band"]).any():
        raise ValueError("Legacy sample mismatch")
    q["catalog_snr"]=q.flux_njy/q.catalog_error_njy
    q["fit_snr"]=q.flux_njy/q.error_njy
    q["negative_5sigma_review"]=q.fit_snr.lt(-5)
    q["negative_3sigma_review"]=q.fit_snr.lt(-3)
    w=q.pivot(index="candidate_id",columns="band",values="raw_flux")
    repeat=w["UVISTA-Y"].eq(w["UVISTA-J"])&w["UVISTA-J"].eq(w["UVISTA-H"])
    all4=repeat&w["UVISTA-H"].eq(w["UVISTA-KS"])
    q["exact_YJH_flux_repeat"]=q.candidate_id.isin(w.index[repeat])&q.band.str.startswith("UVISTA-")
    q["exact_YJHKs_flux_repeat"]=q.candidate_id.isin(w.index[all4])&q.band.str.startswith("UVISTA-")
    # Independently verify the original FITS column values for each source.
    paths=q.path.unique()
    if len(paths)!=1:raise ValueError("Unexpected catalog path count")
    p=Path(paths[0])
    with fits.open(p,memmap=True) as h:
        table=h["PHOTOMETRY HOTCOLD AND SE++"];d=table.data
        names={x.lower():x for x in table.columns.names}
        idcol=next((names[x] for x in ("id","number","source_id") if x in names),None)
        if idcol is None:raise ValueError("Missing catalog ID")
        index=catalog_index(d[idcol])
        say("CATALOG INDEX READY",len(index),"IDs",index.dtype)
        records=[]
        for row in q.itertuples(index=False):
            i=int(index.get_loc(row.catalog_id));band=row.original_band
            fn=names["flux_model_"+band];en=names["flux_err-cal_model_"+band]
            f=float(d[fn][i]);e=float(d[en][i])
            ff,fu=catmod.unit_factor(table.columns[fn],documented=True)
            ef,eu=catmod.unit_factor(table.columns[en],documented=True)
            same=np.allclose([f,e,f*ff,e*ef],[row.raw_flux,row.raw_error,row.flux_njy,row.catalog_error_njy],rtol=1e-9,atol=1e-10)
            if not same:raise ValueError("Original FITS value mismatch for "+str(row.catalog_id)+"/"+band)
            rec=dict(candidate_id=row.candidate_id,band=row.band,catalog_id=row.catalog_id,
                     fits_flux=f,fits_error=e,verified_raw=True)
            for prefix in ("flux_auto_","flux_err_auto_","flux_aper_","flux_err_aper_","wht_"):
                k=names.get(prefix+band)
                if k is not None:
                    v=np.asarray(d[k][i])
                    rec[prefix.rstrip("_")+"_raw"]=json.dumps(v.tolist())
            records.append(rec)
    q=q.merge(pd.DataFrame(records),on=["candidate_id","band","catalog_id"],validate="one_to_one")
    q["independent_quality_review"]=q.negative_3sigma_review|q.exact_YJH_flux_repeat
    u.csv(a.out/"legacy_photometry_audit.csv",q)
    flagged=q[q.independent_quality_review].copy()
    u.csv(a.out/"legacy_flagged_measurements.csv",flagged)
    # A separate diagnostic based on model residuals is not an acceptance rule.
    s=t[t.strong_stable_diagnostic&~t.strong_stable_gof_mc_diagnostic].copy()
    review=set(flagged.candidate_id)|set(s.candidate_id)
    targets=u.selected(a)
    u.csv(a.out/"priority_image_review.csv",targets[targets.candidate_id.isin(review)].merge(
        q.groupby("candidate_id").agg(negative_5sigma=("negative_5sigma_review","any"),
        repeated_flux=("exact_YJH_flux_repeat","any")).reset_index(),on="candidate_id",how="left",validate="one_to_one"))
    u.csv(a.out/"legacy_badfit_candidates.csv",s)
    stat=p.stat()
    return {"legacy_rows":len(q),"legacy_sources":q.candidate_id.nunique(),"negative_5sigma":int(q.negative_5sigma_review.sum()),
            "negative_3sigma":int(q.negative_3sigma_review.sum()),"exact_YJH_repeat_sources":int(repeat.sum()),
            "exact_YJHKs_repeat_sources":int(all4.sum()),"priority_image_sources":len(review),
            "raw_catalog_verified_rows":int(q.verified_raw.sum()),
            "catalog_identity":{"path":str(p),"bytes":stat.st_size,"mtime_ns":stat.st_mtime_ns},
            "note":"Flags trigger review, not automatic rejection. Ground-based model photometry does not establish independent clean measurements."}

def load_filters(a):
    r=a.results
    p=ext.unique_dir(r,"sed02*","filters.json",base.FILTER_SHA)/"filters.json"
    F=base.load_filters(u.readj(p));meta=u.readj(p)
    for file in [r/"sed04b_pm212_v1/extra_filters.json",r/"sed05c_bands_v1/new_filter_metadata.json",r/"sed05f_legacy_v1/new_filter_metadata.json"]:
        for b,v in u.readj(file).items():
            if b not in BANDS:continue
            f=Path(v["path"]);u.verify(f,v["sha256"])
            if b in LEGACY:
                tab=votable.parse(f,verify="warn").get_first_table().to_table(use_names_over_ids=True)
                w=(np.asarray(tab["Wavelength"],float)*tab["Wavelength"].unit).to_value(au.um)
                t=np.asarray(tab["Transmission"],float)
            else:w,t=np.loadtxt(f,skiprows=1).T
            if not np.isfinite(w+t).all() or np.any(np.diff(w)<=0) or (w<=0).any() or (t<0).any():raise ValueError("Invalid saved response "+b)
            F[b]=(w,t,float(base.TRAP(t/w,w)));meta[b]=v
    if set(F)!=set(BANDS):raise ValueError("Filter membership mismatch")
    piv={b:float(np.sqrt(base.TRAP(t*w,w)/d)) for b,(w,t,d) in F.items()}
    u.dump(a.out/"plot_filter_hashes.json",{b:{"sha256":meta[b]["sha256"],"pivot_um":piv[b]} for b in BANDS})
    return F,piv

def plots(a,t,res,alias,best):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    F,piv=load_filters(a)
    igm,rev=base.prepare_igm(a.assets/"igm_inoue14",[])
    if rev!="5c0792342ed556f0a3a2dcb5b90650261f94d5b3":raise ValueError("IGM revision mismatch")
    @lru_cache(maxsize=12)
    def getcurve(fam,path,column,z,av,slope,obsbands):
        p=Path(path)
        if fam in ("EAZY_FSPS","LePHARE_COSMOS","Salvato_QSO","Larson_BPASS_Cloudy"):
            w,f=np.loadtxt(p,usecols=(0,1)).T
            w,f,_=screen.repair(w,f)
            if w is None:raise ValueError("Unresolved duplicate wavelength")
            w,f=base.clean(w/1e4,f,"lambda");w=w*(1+z)
            atten=lambda x:curves.extragal_atten(x,z,av,slope,igm)
        elif fam=="CIGALE_BC03":
            receipt=u.readj(p.with_suffix(".json"));u.verify(p,receipt["sha256"])
            with np.load(p,allow_pickle=False) as q:
                w=q["wavelength_um"];f=q["fnu_W_Hz"]
            f=f/f.max();w=w*(1+z)
            atten=lambda x:curves.extragal_atten(x,z,0.,-.7,igm)
        elif fam=="Morley2012":
            with np.load(p,allow_pickle=False) as q:
                w=q["wavelength_um"];f=q["flux_nu_cgs"]
            f=f/f.max();atten=curves.identity
        else:
            w,f=curves.load_local(fam,path,column);atten=curves.identity
        if not np.isfinite(w+f).all() or np.any(np.diff(w)<=0) or (f<0).any():raise ValueError("Invalid native curve")
        vals={}
        for b in dict.fromkeys(OLD+list(obsbands)):
            fw,ft,den=F[b]
            lo=max(fw[0],w[0]);hi=min(fw[-1],w[-1])
            if hi<=lo:raise ValueError("No spectral coverage "+b)
            knots=np.unique(np.r_[lo,w[(w>lo)&(w<hi)],fw[(fw>lo)&(fw<hi)],hi])
            weight=np.interp(knots,fw,ft)/knots
            cov=base.TRAP(np.interp(np.r_[lo,fw[(fw>lo)&(fw<hi)],hi],fw,ft)/np.r_[lo,fw[(fw>lo)&(fw<hi)],hi],np.r_[lo,fw[(fw>lo)&(fw<hi)],hi])/den
            if cov<base.MIN_COVERAGE:raise ValueError("Incomplete filter coverage "+b)
            vals[b]=float(base.TRAP(np.interp(knots,w,f)*atten(knots)*weight,knots)/base.TRAP(weight,knots))
        norm=max(vals[b] for b in OLD)
        if not np.isfinite(norm) or norm<=0:raise ValueError("Invalid spectrum normalization")
        lo=max(.60,w[0]);hi=min(5.35,w[-1]);x=np.unique(np.r_[lo,w[(w>lo)&(w<hi)],hi])
        return x,np.interp(x,w,f)*atten(x)/norm,{b:v/norm for b,v in vals.items()}
    mapping=alias.set_index(["candidate_id","scenario"]).computed_scenario
    rr={(int(cid),sc):h for (cid,sc),h in res.groupby(["candidate_id","scenario"])}
    bb={(int(cid),sc):h for (cid,sc),h in best.groupby(["candidate_id","scenario"])}
    rows=[]
    def page(cid,sc):
        q=bb[(cid,sc)]
        h=rr[(cid,mapping.loc[(cid,sc)])]
        bands=tuple(q.bands.iloc[0].split(";"))
        obs=h[h.source_class.eq(BD)].set_index("band").loc[list(bands)]
        y=obs.observed_njy.to_numpy(float);s=obs.error_njy.to_numpy(float)
        x=np.array([piv[b] for b in bands])
        fig,(ax,rx)=plt.subplots(2,1,figsize=(10,7.3),sharex=True,
                gridspec_kw={"height_ratios":[3.4,1.2]},constrained_layout=True)
        for row in q.sort_values("chi2").to_dict("records"):
            cl=row["source_class"];fam=row["family"];c=curves.COLORS[cl]
            def num(k,d):return float(row[k]) if pd.notna(row.get(k)) else d
            wave,fl,syn=getcurve(fam,str(row["path"]),str(row.get("column","")),num("redshift",0.),num("extra_av",0.),num("dust_slope",-.7),bands)
            amp=float(row["amplitude_njy"]);v=amp*np.array([syn[b] for b in bands])
            expected=h[h.source_class.eq(cl)].set_index("band").loc[list(bands),"model_njy"].to_numpy(float)
            stored=amp*np.array([row[b] for b in bands],float)
            if not np.allclose(v,stored,rtol=3e-5,atol=1e-6) or not np.allclose(v,expected,rtol=3e-5,atol=1e-6):
                raise ValueError("Real spectrum does not reproduce saved photometry "+str(cid)+" "+fam)
            text=f"{curves.LABELS[cl]}: {fam}"
            if pd.notna(row.get("teff_K")):text+=f", {row['teff_K']:.0f} K"
            if pd.notna(row.get("redshift")):text+=f", z={row['redshift']:.2f}"
            text+=f" | chi2={row['chi2']:.2f}"
            ax.plot(wave,amp*fl,lw=.85,color=c,label=text,alpha=.87,rasterized=True)
            ax.plot(x,v,linestyle="None",marker="s",ms=5,mfc="none",mec=c)
            rx.plot(x,(y-v)/s,linestyle="None",marker="o",ms=4,mfc="none",mec=c)
            rows.append(dict(candidate_id=cid,scenario=sc,source_class=cl,family=fam,n_native_knots=len(wave),
                             max_synthetic_discrepancy_njy=float(np.max(abs(v-expected)))))
        for src,mark,label in [("ORIGINAL","o","Original JWST"),("CAL","D","NIRCam review"),("COSMOS2025_LEGACY","^","Legacy review")]:
            ii=obs.photometry_source.eq(src).to_numpy()
            if ii.any():ax.errorbar(x[ii],y[ii],yerr=s[ii],fmt=mark,color="black",capsize=3,ms=5,label=label,zorder=10)
        # Retain all signed data; symlog avoids hiding the spectrum in extreme cases.
        pos=max(1.,float(np.median(s)))
        if float(np.max(abs(y)))/pos>300:
            ax.set_yscale("symlog",linthresh=pos)
        ax.axhline(0,color=".6",lw=.6);ax.set_ylabel("Flux density (nJy)")
        ax.set_title(f"ID {cid} | {sc} | {len(bands)} bands",fontweight="bold")
        ax.legend(fontsize=7.5,frameon=False,loc="best")
        rx.axhspan(-1,1,color=".92");rx.axhline(0,color=".4",lw=.7)
        rx.set_ylabel("Residual / sigma");rx.set_xlabel("Observed wavelength (micron)")
        rx.set_xlim(.60,5.35)
        order=np.argsort(x);rx.set_xticks(x[order],labels=[bands[i] for i in order],rotation=70,fontsize=8)
        return fig
    main=a.out/"SED_212_review_full_spectra.pdf"
    tmp=main.with_suffix(".tmp.pdf")
    priority=set(t.loc[t.strong_stable_diagnostic&~t.strong_stable_gof_mc_diagnostic,"candidate_id"])
    with PdfPages(tmp) as pdf:
        for i,cid in enumerate(sorted(t.candidate_id),1):
            fig=page(int(cid),NEW)
            try:pdf.savefig(fig,dpi=160)
            finally:plt.close(fig)
            u.dump(a.out/"progress.json",{"phase":"plot","completed":i,"total":212});say("PLOT",i,212)
    tmp.replace(main)
    comp=a.out/"SED_legacy_discrepancy_NIRCam_only.pdf";tmp=comp.with_suffix(".tmp.pdf")
    with PdfPages(tmp) as pdf:
        for cid in sorted(priority):
            fig=page(int(cid),BASE)
            try:pdf.savefig(fig,dpi=160)
            finally:plt.close(fig)
    tmp.replace(comp)
    u.csv(a.out/"plot_manifest.csv",pd.DataFrame(rows))
    return {"full_sample_pages":212,"additional_NIRCam_pages":len(priority),"verified_curves":len(rows)}

def main():
    p=argparse.ArgumentParser();p.add_argument("--bd",type=Path);p.add_argument("--assets",type=Path);p.add_argument("--self-test",action="store_true");a=p.parse_args()
    selftest()
    if a.self_test:return
    if not a.bd or not a.assets:p.error("--bd and --assets required")
    a.results=a.bd/"results";a.out=a.results/"sed06c_validation_v2";a.out.mkdir(parents=True,exist_ok=True)
    info={"stage":"SED06c","status":"RUNNING"};report(a,info)
    try:
        u.dump(a.out/"provenance.json",{"code_sha":u.sha(Path(__file__)),"input_hashes":HASH,"legacy_catalog_input_sha":ev.HASH["legacy_photometry_review.csv"],"policy":"lossless native byte order for catalog IDs only; no flux or fit changes"})
        t,r,alias,teff,best=inputs(a)
        audit_result=audit(a,t);u.dump(a.out/"audit_summary.json",audit_result)
        report(a,{"stage":"SED06c","status":"RUNNING","phase":"plot","audit_result":audit_result})
        say("CATALOG AUDIT COMPLETE",audit_result)
        plot_result=plots(a,t,r,alias,best)
        info.update(status="COMPLETE_WITH_REVIEW",result={**audit_result,**plot_result,
             "note":"Real spectra and independently reconstructed synthetic points; no photometric approval or change to classification."})
    except Exception as e:
        info.update(status="FAILED",error=type(e).__name__+": "+str(e));(a.out/"error.txt").write_text(traceback.format_exc(),encoding="utf-8");traceback.print_exc()
    finally:report(a,info);say(json.dumps(info,indent=2))
    if info["status"]=="FAILED":raise SystemExit(1)
if __name__=="__main__":main()
