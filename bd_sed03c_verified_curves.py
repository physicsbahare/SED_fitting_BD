#!/usr/bin/env python3
"""Render real best-fit spectra, never connect synthetic broadband points.
Reproduce band-integrated normalization and check against saved fitting rows.
No refit, no edits to existing model grids or results.
"""
import argparse
import json
import zipfile
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from astropy.io import fits
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import bd_sed03a_grid as base
import bd_sed03b_repair_screen as screen

BANDS=base.BANDS
PIV=np.array([1.15408,1.50090,2.77623,4.40174])
COLORS={"BD_atmosphere":"#2166ac","Star":"#16834f","Galaxy":"#b2182b","QSO_AGN":"#8148a5","Galaxy_or_AGN":"#c57913"}
LABELS={"BD_atmosphere":"BD","Star":"Star","Galaxy":"Galaxy","QSO_AGN":"QSO/AGN","Galaxy_or_AGN":"Galaxy/AGN ambiguous"}
REQUIRED=set(COLORS)-{"Galaxy_or_AGN"}
TRAP=base.TRAP

def load_local(family,path,column):
    if family=="PHOENIX":
        with fits.open(path,memmap=True) as h:
            d=h[1]
            if base.fit_units(d.columns["WAVELENGTH"].unit) not in ("angstrom","angstroms","aa") or base.fit_units(d.columns[column].unit)!="flam":
                raise ValueError("Unexpected PHOENIX units")
            w=np.array(d.data["WAVELENGTH"],float)/1e4
            f=np.array(d.data[column],float)
        return base.clean(w,f,"lambda")
    w,f,kind,*_=base.spec(family,Path(path))
    return base.clean(w,f,kind)

def raw_band_means(w,f,filters,atten):
    """Match SED03a/b quadrature exactly; retain unnormalized band means."""
    vals=[]
    for band in BANDS:
        fw,ft,den=filters[band]
        lo=max(fw[0],w[0]);hi=min(fw[-1],w[-1])
        if hi<=lo:raise ValueError("No overlap "+band)
        native=w[np.searchsorted(w,lo,"right"):np.searchsorted(w,hi,"left")]
        filt=fw[np.searchsorted(fw,lo,"right"):np.searchsorted(fw,hi,"left")]
        x=np.unique(np.r_[lo,native,filt,hi])
        q=np.r_[lo,filt,hi]
        coverage=min(1.,float(TRAP(np.interp(q,fw,ft)/q,q)/den))
        if coverage<base.MIN_COVERAGE:raise ValueError("Insufficient coverage "+band)
        weight=np.interp(x,fw,ft)/x
        y=np.interp(x,w,f)*atten(x)
        vals.append(float(TRAP(y*weight,x)/TRAP(weight,x)))
    vals=np.array(vals)
    if not np.isfinite(vals).all() or np.min(vals)<0 or np.max(vals)<=0:raise ValueError("Invalid reconstructed band means")
    return vals

def identity(x):return np.ones_like(x)

def extragal_atten(x,z,av,slope,igm):
    rest=x/(1+z)
    trans=np.ones(len(x));m=rest*1e4<1300
    if z>0 and m.any():trans[m]=igm.full_IGM(z,x[m]*1e4)
    if not np.isfinite(trans).all() or (trans<0).any() or (trans>1.00001).any():raise ValueError("Invalid IGM")
    return np.clip(trans,0,1)*10**(-.4*av*(rest/.55)**slope)

def self_test():
    # Deliberately place a narrow peak outside the bands: peak normalization
    # would be wrong. Recover a constant Fnu within all four bandpasses.
    w=np.linspace(.5,6,10001);f=np.ones_like(w)*2;f[w>5.6]=100
    filters={}
    for b,x in zip(BANDS,[1.,1.4,2.6,4.2]):
        fw=np.linspace(x,x+.2,101);ft=np.ones_like(fw)
        filters[b]=(fw,ft,float(TRAP(ft/fw,fw)))
    v=raw_band_means(w,f,filters,identity)
    assert np.allclose(v,2) and np.max(f)/np.max(v)==50
    class Clear:
        def full_IGM(self,z,x):return np.ones_like(x)
    f=np.ones_like(w)
    v=raw_band_means(w,f,filters,lambda x:extragal_atten(x,0,2.,-.7,Clear()))
    assert np.all(np.diff(v)>0)
    print("PASS: band normalization and dust attenuation tests",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("sed01","sed02","sed03b","assets","out"):p.add_argument("--"+name,type=Path)
    p.add_argument("--variant",choices=["base","dust_sensitivity"],default="base")
    p.add_argument("--floor",type=float,choices=[0.,.05],default=.05)
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args();self_test()
    if a.self_test:return
    if not all(getattr(a,n) for n in ("sed01","sed02","sed03b","assets","out")):p.error("all paths required")
    if a.out.resolve() in {a.sed01.resolve(),a.sed02.resolve(),a.sed03b.resolve(),a.assets.resolve()}:raise ValueError("Separate output directory required")
    summary=json.loads((a.sed03b/"summary.json").read_text())
    if summary.get("status")!="PRELIMINARY_COMPLETE" or not summary.get("fitting_performed"):
        raise RuntimeError("SED03b not complete; inspect its summary.json and error.txt first")
    photpath=a.sed01/"photometry_long_212.csv"
    base.verify(photpath,screen.PHOT_SHA)
    base.verify(a.sed02/"filters.json",base.FILTER_SHA)
    filters=base.load_filters(json.loads((a.sed02/"filters.json").read_text()))
    phot=pd.read_csv(photpath,dtype={"candidate_id":"int64"})
    t=pd.read_csv(a.sed03b/"preliminary_best_by_class.csv",dtype={"candidate_id":"int64"})
    t=t[(t.variant==a.variant)&np.isclose(t.error_floor_fraction,a.floor)].copy()
    if len(phot)!=848 or phot.candidate_id.nunique()!=212 or phot.duplicated(["candidate_id","band"]).any() or set(t.candidate_id)!=set(phot.candidate_id) or t.duplicated(["candidate_id","source_class"]).any():
        raise ValueError("Frozen sample or fit-row coverage mismatch")
    for cid,g in t.groupby("candidate_id"):
        if not REQUIRED.issubset(g.source_class):raise ValueError(f"Missing class for {cid}")
    igm,rev=base.prepare_igm(a.assets/"igm_inoue14",[])
    if rev!="5c0792342ed556f0a3a2dcb5b90650261f94d5b3":raise ValueError("IGM revision mismatch")
    @lru_cache(maxsize=12)
    def curve(family,path,column,z,av,slope):
        if family in {"EAZY_FSPS","LePHARE_COSMOS","Salvato_QSO"}:
            w,f=np.loadtxt(path,usecols=(0,1)).T
            w,f,_=screen.repair(w,f)
            if w is None:raise ValueError("Duplicate spectral knots unresolved")
            w,f=base.clean(w/1e4,f,"lambda")
            w=w*(1+z)
            atten=lambda x:extragal_atten(x,z,av,slope,igm)
        else:
            w,f=load_local(family,path,column);atten=identity
        v=raw_band_means(w,f,filters,atten)
        # Normalize by the brightest synthetic BAND, exactly as the grid.
        # The spectral peak can be far brighter; it is never the normalizer.
        norm=float(v.max())
        # Native spectral knots plus exact display endpoints, and filter
        # knots for accurate attenuation through the plotted wavelength range.
        lo=max(.8,float(w[0]));hi=min(5.2,float(w[-1]))
        if hi<=lo:raise ValueError("No spectrum in display range")
        knots=np.concatenate([fw[(fw>lo)&(fw<hi)] for fw,ft,den in filters.values()])
        x=np.unique(np.r_[lo,w[(w>lo)&(w<hi)],knots,hi])
        return x,np.interp(x,w,f)*atten(x)/norm,v/norm
    a.out.mkdir(parents=True,exist_ok=True)
    pdfpath=a.out/"SED_212_full_spectra.pdf"
    tmp=a.out/"SED_212_full_spectra.tmp.pdf"
    manifest=[]
    with PdfPages(tmp) as pdf:
        for cid,g in t.groupby("candidate_id",sort=True):
            q=phot[phot.candidate_id==cid].set_index("band").loc[list(BANDS)]
            y=q.flux_njy.to_numpy(float)
            e=np.hypot(q.corrected_error_catalog.to_numpy(float),a.floor*abs(y))
            fig,(ax,rx)=plt.subplots(2,1,figsize=(8.4,6.4),sharex=True,gridspec_kw={"height_ratios":[3.5,1]},constrained_layout=True)
            try:
                for row in g.sort_values("conditional_AIC").to_dict("records"):
                    cls=row["source_class"];family=row["family"];c=COLORS[cls]
                    def num(key,default):return float(row[key]) if pd.notna(row.get(key)) else default
                    x,f,v=curve(family,str(row["path"]),str(row.get("column","")),num("redshift",0.),num("extra_av",0.),num("dust_slope",-.7))
                    stored=np.array([row[b] for b in BANDS],float)
                    amp=float(row["amplitude_njy"])
                    syn=amp*v
                    expected=np.array([row["model_"+b] for b in BANDS],float)
                    if not np.allclose(v,stored,rtol=2e-6,atol=1e-9) or not np.allclose(syn,expected,rtol=2e-6,atol=1e-6):
                        raise ValueError(f"Spectrum/band normalization mismatch: {cid}, {family}")
                    if not np.allclose(y,[row["observed_"+b] for b in BANDS],rtol=1e-8,atol=1e-8) or not np.allclose(e,[row["sigma_"+b] for b in BANDS],rtol=1e-8,atol=1e-8):
                        raise ValueError(f"Observed photometry/uncertainty mismatch: {cid}")
                    param=f" z={row['redshift']:.2f}" if family in {"EAZY_FSPS","LePHARE_COSMOS","Salvato_QSO"} else f" T={row['teff_K']:.0f} K" if pd.notna(row.get("teff_K")) else ""
                    if num("extra_av",0)>0:param+=f" Av={row['extra_av']:.2g}"
                    label=f"{LABELS[cls]}: {family}{param} | AIC*={row['conditional_AIC']:.1f}"
                    ax.plot(x,amp*f,color=c,lw=.9,alpha=.88,label=label,rasterized=len(x)>20000)
                    ax.plot(PIV,syn,linestyle="None",marker="s",ms=5,mfc="none",mec=c,mew=1.1,zorder=5)
                    rx.plot(PIV,(y-syn)/e,linestyle="None",marker="o",ms=4,mfc="none",mec=c)
                    manifest.append(dict(candidate_id=int(cid),source_class=cls,family=family,n_spectral_knots=len(x),max_band_discrepancy_njy=float(np.max(abs(syn-expected)))))
                ax.errorbar(PIV,y,yerr=e,fmt="ko",capsize=3,ms=5,label="Observed (fit uncertainties)",zorder=10)
                # Linear scale preserves negative flux and all error bars.
                ax.axhline(0,color=".6",lw=.6)
                ax.set_ylabel("Flux density (nJy)")
                ax.set_title(f"ID {cid} | {a.variant}, {100*a.floor:g}% error floor")
                ax.legend(fontsize=7,loc="best",frameon=False)
                rx.axhline(0,color=".35",lw=.8)
                rx.axhspan(-1,1,color=".92",zorder=-2)
                rx.set_ylabel("(Obs - model)/sigma")
                rx.set_xlabel("Observed wavelength (micron)")
                rx.set_xlim(.8,5.2)
                rx.set_xticks(PIV,labels=list(BANDS))
                ax.text(.02,.02,"Open squares: synthetic band fluxes; curves: native spectra.\nAIC*: conditional fixed-template score.",transform=ax.transAxes,fontsize=7,va="bottom")
                pdf.savefig(fig,dpi=220)
            finally:plt.close(fig)
            print("PLOT",cid,len(g),"classes",flush=True)
    tmp.replace(pdfpath)
    pd.DataFrame(manifest).to_csv(a.out/"plot_manifest.csv",index=False)
    info=dict(status="COMPLETE",n_candidates=212,n_curves=len(manifest),variant=a.variant,error_floor=a.floor,igm_revision=rev,
              note="Real model curves; synthetic band means reproduce saved fit normalization; measured points with fit errors; residuals; no connected broadband points; no refitting.")
    (a.out/"summary.json").write_text(json.dumps(info,indent=2)+"\n")
    with zipfile.ZipFile(a.out/"review_sed03c_verified.zip","w",zipfile.ZIP_DEFLATED) as z:
        for f in (pdfpath,a.out/"plot_manifest.csv",a.out/"summary.json"):z.write(f,f.name)
    print(json.dumps(info,indent=2),flush=True)
if __name__=="__main__":main()
