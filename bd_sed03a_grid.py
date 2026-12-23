#!/usr/bin/env python3
"""SED03a: reusable photon-weighted relative Fnu grid.
Read reviewed local atmosphere spectra; coarse PHOENIX stellar library;
single-template galaxy/QSO redshift grid with Inoue14 IGM. No fitting.
The grid is a first-pass library, not the final contaminant comparison.
"""
import argparse, concurrent.futures as cf, csv, gzip, hashlib, importlib, json
import os, re, sys, traceback, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from astropy.io import fits
import h5py
import bd_sed02_assets as assets

BANDS=("F115W","F150W","F277W","F444W")
S02_SHA="35eeacf17fbf293ed04e5d88c9bee2fd269fb08dfa57b0fb6d0f41df90cc7a45"
DOWNLOAD_SHA="f43eb1bdb6b04049bf4cefd7cf9e3aec61273bb2431d63b1862ae9274ebf2006"
PROBE_SHA="65a49af79bff16e97902a380d05c47da93187d2cb54f8dd02c7c6984c0ea4703"
FILTER_SHA="db9cda9e528255fb9bada5925a341c73788196a6c68f61b17cee883136cc6365"
TRAP=getattr(np,"trapezoid",None) or np.trapz
MIN_COVERAGE=.999
ZGRID=np.unique(np.r_[0.,np.expm1(np.arange(0,np.log(16.),.005)),15.])
STAR_T=[2500,2600,2800,3000,3200,3500,3800,4000,4500,5000,5500,6000,6500,7000,8000,9000,10000,12000,15000,18000,20000,25000,30000,40000,50000]
STAR_MH=[-2.,-1.,-.5,0.,.5]
CHUNK=128
F=None
def say(*x):print(*x,flush=True)
def sha(p):return assets.sha(p)
def dump(p,x):
    tmp=p.with_name(p.name+".tmp");tmp.write_text(json.dumps(x,indent=2,default=str,allow_nan=False)+"\n");tmp.replace(p)
def csvwrite(p,x):
    tmp=p.with_name(p.name+".tmp")
    x.to_csv(tmp,index=False,compression="gzip" if p.name.endswith(".gz") else None)
    tmp.replace(p)
def txt(x):return x.decode() if isinstance(x,(bytes,np.bytes_)) else str(x)
def fit_units(x):return txt(x).lower().replace(" ","")
def verify(p,h):
    if sha(p)!=h:raise ValueError("Input hash mismatch "+str(p))
def load_filters(meta):
    q={}
    for b in BANDS:
        r=meta[b];p=Path(r["path"]);verify(p,r["sha256"])
        w,t=np.loadtxt(p,skiprows=1).T
        if not np.isfinite(w+t).all() or np.any(np.diff(w)<=0) or np.any(t<0):raise ValueError("Bad filter "+b)
        q[b]=(w,t,float(TRAP(t/w,w)))
    return q
def clean(w,f,kind):
    w=np.asarray(w,float).ravel();f=np.asarray(f,float).ravel()
    if w.shape!=f.shape or len(w)<8 or not np.isfinite(w).all() or (w<=0).any():raise ValueError("Invalid wavelength array")
    if np.all(np.diff(w)<0):w=w[::-1];f=f[::-1]
    elif not np.all(np.diff(w)>0):
        ix=np.argsort(w,kind="stable");w=w[ix];f=f[ix]
        if np.any(np.diff(w)<=0):raise ValueError("Duplicate wavelengths")
    if not np.isfinite(f).all():raise ValueError("Nonfinite spectrum")
    mx=np.max(np.abs(f))
    if mx<=0:raise ValueError("All-zero spectrum")
    if np.min(f)<-1e-8*mx:raise ValueError("Negative spectral density")
    f=np.maximum(f,0)/mx
    if kind=="lambda":f=f*w*w
    elif kind!="nu":raise ValueError("Unknown flux density")
    return w,f
def integrate(w,f,filters,atten=None):
    """Integrate on union of native spectral and filter knots, not pivots.
    Inputs sorted microns and relative Fnu. Uncovered throughput <=0.1%
    allowed, explicitly reported; no extrapolation beyond the spectrum.
    """
    vals=[];covers=[]
    for b in BANDS:
        fw,ft,den=filters[b]
        lo=max(fw[0],w[0]);hi=min(fw[-1],w[-1])
        if hi<=lo:raise ValueError("No filter overlap "+b)
        native=w[np.searchsorted(w,lo,"right"):np.searchsorted(w,hi,"left")]
        filt=fw[np.searchsorted(fw,lo,"right"):np.searchsorted(fw,hi,"left")]
        x=np.unique(np.r_[lo,native,filt,hi])
        weight=np.interp(x,fw,ft)/x
        # Use filter-only knots for coverage: numerical estimate independent of
        # the native resolution. Integrated numerator/denominator use same knots.
        q=np.r_[lo,filt,hi]
        cov=min(1.,float(TRAP(np.interp(q,fw,ft)/q,q)/den))
        if cov<MIN_COVERAGE:raise ValueError(f"Insufficient {b} coverage {cov:.6f}")
        y=np.interp(x,w,f)
        if atten is not None:y=y*atten(x)
        val=TRAP(y*weight,x)/TRAP(weight,x)
        if not np.isfinite(val) or val<0:raise ValueError("Invalid synthetic flux "+b)
        vals.append(float(val));covers.append(cov)
    if max(vals)<=0:raise ValueError("No positive model band")
    # Unitless Fnu shape; independent fitted amplitude later in nJy.
    # Absolute surface flux is not retained in this first color grid.
    return np.asarray(vals)/max(vals),min(covers)
def self_test():
    w=np.geomspace(.5,6.,3000)
    fs={b:(np.linspace(i,i+.3,121),np.ones(121),float(TRAP(1/np.linspace(i,i+.3,121),np.linspace(i,i+.3,121)))) for b,i in zip(BANDS,[1.,1.4,2.6,4.2])}
    x,y=clean(w,w**-2,"lambda");v,c=integrate(x,y,fs)
    assert np.allclose(v,1,atol=1e-10) and c>.999
    x,y=clean(w[::-1],(w**2)[::-1],"nu");v,_=integrate(x,y,fs)
    assert np.all(np.diff(v)>0)
    try:integrate(w[w<4],np.ones(sum(w<4)),fs)
    except ValueError:pass
    else:raise AssertionError("Missing coverage accepted")
    # Narrow feature lying between filter knots must survive integration.
    f=np.ones_like(w);f[(w>1.103)&(w<1.106)]=100
    a,_=integrate(w,f,fs);assert a[0]>a[1]
    say("Synthetic photometry self-test passed: flat Fnu, ordering, coverage and narrow features")

def spec(family,p):
    meta={};kind="lambda"
    if family in ("Elf_Owl","Flame_Skimmer"):
        with h5py.File(p,"r") as h:
            key="flux" if family=="Elf_Owl" else "flux_emission"
            if fit_units(h["wavelength"].attrs["units"])!="micron" or fit_units(h[key].attrs["units"])!="erg/cm**2/s/cm":raise ValueError("Unexpected Sonora units")
            w=h["wavelength"][:];f=h[key][:]
            meta=json.loads(txt(h.attrs["planet_params"]))
        t=meta["teff"]["value"] if family=="Elf_Owl" else meta["effective_temp"]["value"]
        # Preserve original metadata including the gravity units; do not treat
        # m/s2 or cm/s2 values as logarithmic gravities.
        unit="erg/cm2/s/cm"
    elif family=="SAND":
        with fits.open(p,memmap=True) as h:
            d=h[1]
            if fit_units(d.columns["Wavelength"].unit)!="aa" or fit_units(d.columns["Flux density"].unit)!="erg/s/cm2/aa":raise ValueError("Unexpected SAND units")
            w=np.array(d.data["Wavelength"],float)/1e4;f=np.array(d.data["Flux density"],float)
            t=float(h[0].header["TEFF"]);meta={"logg":float(h[0].header["LOGG"])}
        unit="erg/s/cm2/AA"
    elif family=="ATMO2020_original":
        with fits.open(p,memmap=True) as h:
            d=h[1]
            if fit_units(d.columns["WAVELENGTH"].unit) not in ("angstrom","angstroms","aa") or fit_units(d.columns["FLUX"].unit)!="flam":raise ValueError("Unexpected ATMO FITS units")
            w=np.array(d.data["WAVELENGTH"],float)/1e4;f=np.array(d.data["FLUX"],float)
        t=float(re.search(r"spec_t(\d+(?:\.\d+)?)",p.name,re.I)[1]);unit="FLAM"
    elif family=="Bobcat":
        with gzip.open(p,"rt") as h:
            a=h.readline().split();head=h.readline().lower()
            if "microns" not in head or "erg/cm^2/s/hz" not in head:raise ValueError("Unexpected Bobcat units")
            t=float(a[0]);meta={"header": " ".join(a),"gravity_m_s2":float(a[1])}
            w,f=np.loadtxt(h,usecols=(0,1)).T
        kind="nu";unit="erg/cm2/s/Hz"
    else:
        with p.open() as h:
            header=" ".join([h.readline(),h.readline()]).lower()
        if "wavelength" not in header or "w/m2/" not in header:raise ValueError("Unexpected text spectrum header")
        w,f=np.loadtxt(p,usecols=(0,1)).T
        if family=="LOWZ":
            t=float(re.search(r"Teff_([0-9.]+)_",p.name)[1]);unit="W/m2/m"
            if "w/m2/m]" not in header:raise ValueError("Unexpected LOWZ units")
        else:
            t=float(re.search(r"(?:spec_t|_t)(\d+(?:\.\d+)?)",p.name,re.I)[1]);unit="W/m2/um"
            if "micron" not in header and "w/m2/um" not in header:raise ValueError("Unexpected ATMO units")
    if not np.isfinite(t) or t<=0:raise ValueError("Invalid Teff")
    return w,f,kind,float(t),unit,meta
def make_row(family,p,filters):
    w,f,kind,t,unit,meta=spec(family,p)
    w,f=clean(w,f,kind);v,c=integrate(w,f,filters)
    return dict(family=family,path=str(p),status="OK",teff_K=t,original_flux_unit=unit,
        metadata=json.dumps(meta,separators=(",",":"),default=str),coverage=c,
        **dict(zip(BANDS,v)))
def worker_init(filters):
    global F
    F=filters
def worker(task):
    family,path=task;p=Path(path)
    try:
        st=p.stat()
        return {**make_row(family,p,F),"bytes":st.st_size,"mtime_ns":st.st_mtime_ns}
    except Exception as e:return dict(family=family,path=path,status="ERROR",reason=type(e).__name__+": "+str(e)[:300])

def prepare_igm(root,ledger):
    # Fetch only the official Inoue14 implementation and coefficient tables.
    # Runtime revision is recorded and frozen for resume.
    pinfile=root/"revision.json"
    if pinfile.exists():rev=json.loads(pinfile.read_text())["commit"]
    else:
        rev=assets.pin("https://github.com/gbrammer/eazy-py.git","master");dump(pinfile,{"commit":rev})
    pkg=root/"sed03_eazy_igm";pkg.mkdir(parents=True,exist_ok=True)
    (pkg/"__init__.py").touch()
    for rel in ("igm.py","data/LAFcoeff.txt","data/DLAcoeff.txt"):
        assets.get("https://raw.githubusercontent.com/gbrammer/eazy-py/"+rev+"/eazy/"+rel,pkg/rel,ledger)
    sys.path.insert(0,str(root))
    m=importlib.import_module("sed03_eazy_igm.igm").Inoue14()
    t=m.full_IGM(8.,np.array([8000.,10000.,20000.]))
    if not np.isfinite(t).all() or not np.all((t>=0)&(t<=1.00001)) or abs(t[-1]-1)>1e-8:raise ValueError("IGM test failed")
    return m,rev
def galaxies(a,filters,ledger):
    model,rev=prepare_igm(a.assets/"igm_inoue14",ledger)
    out=[];fail=[]
    for filename,family in (("eazy_probes.json","EAZY_FSPS"),("cosmos_gal_probes.json","LePHARE_COSMOS"),("salvato_qso_probes.json","Salvato_QSO")):
        for r in json.loads((a.sed02/filename).read_text()):
            p=Path(r["path"])
            try:
                w,f=np.loadtxt(p,usecols=(0,1)).T;w,f=clean(w/1e4,f,"lambda")
            except Exception as e:
                fail.append(dict(family=family,path=str(p),reason=str(e),redshift=None));continue
            for z in ZGRID:
                def atten(x):
                    t=np.ones(len(x));m=x*1e4/(1+z)<1300
                    if m.any() and z>0:t[m]=model.full_IGM(float(z),x[m]*1e4)
                    if not np.isfinite(t).all() or (t<0).any() or (t>1.00001).any():raise ValueError("Invalid IGM")
                    return np.clip(t,0,1)
                try:
                    v,c=integrate(w*(1+z),f,filters,atten)
                    out.append(dict(family=family,path=str(p),redshift=float(z),extra_attenuation="none",igm="Inoue14",coverage=c,**dict(zip(BANDS,v))))
                except Exception as e:fail.append(dict(family=family,path=str(p),redshift=float(z),reason=str(e)[:200]))
            say("EXTRAGAL",family,p.name,len(out))
    csvwrite(a.out/"extragal_base_grid.csv.gz",pd.DataFrame(out))
    csvwrite(a.out/"extragal_failures.csv",pd.DataFrame(fail,columns=["family","path","redshift","reason"]))
    return dict(igm_commit=rev,n_redshifts=len(ZGRID),rows=len(out),failures=len(fail),
                per_family=pd.Series([r["family"] for r in out]).value_counts().to_dict())

def stars(a,filters,ledger):
    root=a.assets/"phoenix_stsci";cat=root/"catalog.fits";groups={}
    with fits.open(cat,memmap=True) as h:
        for r in h[1].data:
            t,m,g=map(float,txt(r["INDEX"]).split(","))
            if m not in STAR_MH or t not in STAR_T or not 0<=g<=5.5:continue
            n,col=txt(r["FILENAME"]).strip().split("[");col=col.rstrip("]")
            groups.setdefault(n,[]).append((t,m,g,col))
    if not groups:raise ValueError("No PHOENIX entries")
    out=[];fail=[]
    for n,rows in sorted(groups.items()):
        try:
            p=assets.get(assets.PH+n,assets.safe(root,n),ledger)
            with fits.open(p,memmap=True) as h:
                d=h[1];w=np.array(d.data["WAVELENGTH"],float)/1e4
                if fit_units(d.columns["WAVELENGTH"].unit) not in ("angstrom","angstroms","aa"):raise ValueError("Bad PHOENIX wavelength unit")
                for t,m,g,col in rows:
                    try:
                        if fit_units(d.columns[col].unit)!="flam":raise ValueError("Bad PHOENIX flux unit")
                        x,y=clean(w,np.asarray(d.data[col],float),"lambda")
                        v,c=integrate(x,y,filters)
                        out.append(dict(family="PHOENIX",path=str(p),column=col,teff_K=t,mh=m,logg=g,coverage=c,**dict(zip(BANDS,v))))
                    except Exception as e:fail.append(dict(path=n,column=col,reason=str(e)))
        except Exception as e:
            fail.extend(dict(path=n,column=col,reason=str(e)) for t,m,g,col in rows)
        say("PHOENIX",n,"valid",len(out),"failed",len(fail))
    csvwrite(a.out/"stellar_base_grid.csv.gz",pd.DataFrame(out))
    csvwrite(a.out/"stellar_failures.csv",pd.DataFrame(fail,columns=["path","column","reason"]))
    return dict(n_files=len(groups),n_selected=sum(map(len,groups.values())),rows=len(out),failures=len(fail),
                teff_values=sorted({r["teff_K"] for r in out}),mh_values=sorted({r["mh"] for r in out}))

def report(a,info):
    dump(a.out/"summary.json",info)
    dest=a.out/"review_sed03a_pm212.zip";tmp=dest.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
        for p in sorted(a.out.iterdir()):
            if p.is_file() and p.name not in (dest.name,tmp.name,"run.log") and p.suffix in (".json",".csv",".txt",".gz"):
                # Full compressed grids stay on server. Send diagnostics only.
                if p.name.endswith("_grid.csv.gz"):continue
                z.write(p,p.name)
    tmp.replace(dest)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("sed02","models","assets","out"):p.add_argument("--"+n,type=Path)
    p.add_argument("--jobs",type=int,default=2);p.add_argument("--self-test",action="store_true")
    a=p.parse_args();self_test()
    if a.self_test:return
    if not all((a.sed02,a.models,a.assets,a.out)) or not 1<=a.jobs<=8:p.error("paths and jobs 1..8 required")
    a.out.mkdir(parents=True,exist_ok=True)
    for n,h in (("summary.json",S02_SHA),("downloads.json",DOWNLOAD_SHA),("local_spectrum_probes.json",PROBE_SHA),("filters.json",FILTER_SHA)):verify(a.sed02/n,h)
    downloads=json.loads((a.sed02/"downloads.json").read_text())
    for r in downloads:verify(Path(r["path"]),r["sha256"])
    # The template probe list is tied to the verified asset ledger.
    verified={r["path"] for r in downloads}
    for n in ("eazy_probes.json","cosmos_gal_probes.json","salvato_qso_probes.json"):
        if not {r["path"] for r in json.loads((a.sed02/n).read_text())}.issubset(verified):raise ValueError("Unreviewed extragal template")
    filters=load_filters(json.loads((a.sed02/"filters.json").read_text()))
    specs=json.loads((a.sed02/"local_spectrum_probes.json").read_text())
    todo={}
    for r in specs:
        files=sorted(str(p.resolve()) for p in a.models.glob(r["pattern"]) if p.is_file())
        if len(files)!=r["n_files"] or len(set(files))!=len(files):raise ValueError("Local inventory changed: "+r["family"])
        todo[r["family"]]=files
    manifest=hashlib.sha256()
    for fam,files in todo.items():
        for file in files:
            st=Path(file).stat();manifest.update(f"{fam}\t{file}\t{st.st_size}\t{st.st_mtime_ns}\n".encode())
    import subprocess
    code=subprocess.check_output(["git","-C",str(Path(__file__).resolve().parent),"rev-parse","HEAD"],text=True).strip()
    prov=dict(code=code,sed02_sha=S02_SHA,inventory_sha=manifest.hexdigest(),n_local=sum(map(len,todo.values())),chunk=CHUNK,bands=BANDS,
              z_grid="log(1+z) step .005, 0..15",star_teff=STAR_T,star_mh=STAR_MH,minimum_coverage=MIN_COVERAGE)
    path=a.out/"provenance.json"
    if path.exists() and json.loads(path.read_text())!=json.loads(json.dumps(prov)):raise ValueError("Resume provenance mismatch")
    dump(path,prov)
    info=dict(status="RUNNING",stage="SED03a",fitting_performed=False,blocks={},errors={},
              note="Relative Fnu color grid only. Galaxy/QSO base templates include IGM but no added dust/emission-line variations; PHOENIX is a predetermined coarse subset. Additional libraries and full model-selection policy remain pending.")
    ledger=[]
    # Finish compact competitors first; failures remain explicit.
    for key,fn in (("extragal",galaxies),("stars",stars)):
        done=a.out/(key+"_done.json")
        try:
            if done.exists():
                d=json.loads(done.read_text())
                grid=a.out/d["grid_file"];verify(grid,d["grid_sha256"])
                for r in d["download_records"]:verify(Path(r["path"]),r["sha256"])
                info["blocks"][key]=d["summary"]
            else:
                start=len(ledger);r=fn(a,filters,ledger)
                if r["rows"]<=0:raise ValueError("No valid models")
                grid=a.out/("extragal_base_grid.csv.gz" if key=="extragal" else "stellar_base_grid.csv.gz")
                dump(done,dict(summary=r,grid_file=grid.name,grid_sha256=sha(grid),download_records=ledger[start:]))
                info["blocks"][key]=r
        except Exception as e:
            info["errors"][key]=type(e).__name__+": "+str(e)
            (a.out/(key+"_error.txt")).write_text(traceback.format_exc())
        report(a,info)
    dump(a.out/"new_downloads.json",ledger)
    counts=[];examples=[];errors=[]
    # Ordered per-family chunks; only finished, hash-checked shards reused.
    with cf.ProcessPoolExecutor(max_workers=a.jobs,initializer=worker_init,initargs=(filters,)) as pool:
        for fam,files in todo.items():
            d=a.out/"parts"/fam;d.mkdir(parents=True,exist_ok=True)
            n_ok=n_err=0
            for start in range(0,len(files),CHUNK):
                batch=files[start:start+CHUNK];part=d/f"{start:07d}.csv.gz";receipt=part.with_suffix(".json")
                if part.exists() and receipt.exists():
                    q=json.loads(receipt.read_text());verify(part,q["sha256"])
                    t=pd.read_csv(part,compression="gzip")
                    if list(t.path)!=batch:raise ValueError("Shard inventory mismatch")
                else:
                    t=pd.DataFrame(pool.map(worker,[(fam,x) for x in batch],chunksize=4))
                    csvwrite(part,t);dump(receipt,dict(sha256=sha(part),rows=len(t)))
                good=t[t.status.eq("OK")];bad=t[t.status.ne("OK")]
                n_ok+=len(good);n_err+=len(bad)
                if start==0 and len(good):examples.extend(good.head(5).to_dict("records"))
                if len(bad):errors.extend(bad[["family","path","reason"]].to_dict("records"))
                say("LOCAL",fam,start+len(batch),"/",len(files),"OK",n_ok,"ERROR",n_err)
                info["local_progress"]={"family":fam,"processed":start+len(batch),"total":len(files),"ok":n_ok,"errors":n_err}
                dump(a.out/"summary.json",info)
            counts.append(dict(family=fam,n_files=len(files),ok=n_ok,errors=n_err))
            csvwrite(a.out/"local_family_counts.csv",pd.DataFrame(counts))
            csvwrite(a.out/"local_examples.csv",pd.DataFrame(examples))
            csvwrite(a.out/"local_failures.csv.gz",pd.DataFrame(errors,columns=["family","path","reason"]))
            report(a,info)
    info["blocks"]["local_atmospheres"]=dict(n_files=prov["n_local"],ok=sum(x["ok"] for x in counts),errors=sum(x["errors"] for x in counts))
    info["status"]="COMPLETE_WITH_REVIEW_REQUIRED" if info["errors"] or any(x["errors"] for x in counts) or any(info["blocks"].get(k,{}).get("failures",0) for k in ("stars","extragal")) else "BASE_GRID_COMPLETE"
    info["gate"]="HOLD_COMPARATIVE_FIT"
    report(a,info);say("REVIEW",a.out/"review_sed03a_pm212.zip")

if __name__=="__main__":main()
