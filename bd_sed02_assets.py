#!/usr/bin/env python3
"""SED02: acquire exact external template lists and official NIRCam filters,
probe real local atmosphere spectra, and record immutable asset provenance.
No fitting or synthetic-grid claims. No edits to existing model libraries.
"""
import argparse, gzip, hashlib, json, os, re, subprocess, sys, time, traceback, urllib.request, zipfile
from pathlib import Path
import numpy as np
from astropy.io import fits

BANDS={"F115W":(1.154,"216457512/1/1762454198697"),
       "F150W":(1.501,"216457514/1/1762454200105"),
       "F277W":(2.776,"216457524/1/1762454209446"),
       "F444W":(4.402,"216457534/1/1762454220116")}
LP="https://github.com/lephare-photoz/lephare-data.git"
EZ="https://github.com/gbrammer/eazy-photoz.git"
PH="https://ssb.stsci.edu/trds/grid/phoenix/"
PHOT_SHA="7ba78480341a1b4ed281a47c6bc1e6ac0f765dd6e9c1d913a5e9bb1856ac89e0"
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1048576),b""):h.update(b)
    return h.hexdigest()
def dump(p,o):p.write_text(json.dumps(o,indent=2,default=str)+"\n")
def say(*v):print(*v,flush=True)
def get(url,p,ledger,limit=80*1024**2):
    p.parent.mkdir(parents=True,exist_ok=True)
    meta=p.with_name(p.name+".source.json")
    if p.is_file() and meta.is_file():
        m=json.loads(meta.read_text())
        if m["url"]==url and m["sha256"]==sha(p):
            ledger.append(m);say("REUSE",p.name);return p
    if p.exists() or meta.exists():raise ValueError("Unverified existing asset: "+str(p))
    tmp=p.with_name(p.name+".part")
    for i in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":"PM212-SED-research/1.0"}),timeout=60) as r, tmp.open("wb") as f:
                total=0
                while True:
                    b=r.read(1024**2)
                    if not b:break
                    total+=len(b)
                    if total>limit:raise ValueError("Asset exceeds individual download cap")
                    f.write(b)
            if total<16:raise ValueError("Empty asset")
            tmp.replace(p)
            m=dict(url=url,path=str(p),bytes=total,sha256=sha(p))
            dump(meta,m);ledger.append(m);say("FETCH",p.name,total);return p
        except Exception:
            tmp.unlink(missing_ok=True)
            if i==2:raise
            time.sleep(2**i)
def pin(url,branch):
    v=subprocess.check_output(["git","ls-remote",url,"refs/heads/"+branch],text=True,timeout=60).split()
    if len(v)!=2 or not re.fullmatch("[0-9a-f]{40}",v[0]):raise ValueError("Cannot pin "+url)
    return v[0]
def safe(root,s):
    p=(root/s).resolve()
    if not p.is_relative_to(root.resolve()):raise ValueError("Unsafe template path")
    return p
def list_rows(p):
    return [x.split() for l in p.read_text().splitlines() if (x:=l.split("#",1)[0].strip())]
def filter_info(p,pivot):
    a=np.loadtxt(p,skiprows=1);w,t=a.T
    if len(w)<50 or not np.isfinite(a).all() or np.any(np.diff(w)<=0) or np.any(t<0) or np.any(t>1.001):raise ValueError("Invalid throughput")
    q=float(np.sqrt(np.trapezoid(t*w,w)/np.trapezoid(t/w,w)))
    if abs(q-pivot)>.015:raise ValueError("Unexpected pivot "+str(q))
    # Constant Fnu must be recovered exactly by photon-counting integration.
    assert np.isclose(np.trapezoid(3*t/w,w)/np.trapezoid(t/w,w),3)
    return dict(path=str(p),pivot_um=q,min_um=float(w.min()),max_um=float(w.max()),max_throughput=float(t.max()),sha256=sha(p))
def probe(p):
    out=dict(path=str(p),bytes=p.stat().st_size)
    n=p.name.lower()
    if n.endswith((".fits",".fit")):
        with fits.open(p,memmap=True) as h:
            out["hdus"]=[dict(name=x.name,shape=str(x.shape) if hasattr(x,"shape") else None,
                header={k:str(v) for k,v in x.header.items() if k not in ("COMMENT","HISTORY") and (k.startswith(("TTYPE","TUNIT","TFORM","CUNIT","CTYPE","CRVAL","CDELT","BUNIT")) or k in ("TEFF","LOGG","MH","NAXIS","NAXIS1","NAXIS2"))},
                columns=[dict(name=c.name,unit=c.unit,format=c.format) for c in x.columns] if hasattr(x,"columns") else []) for x in h]
            for x in h:
                if hasattr(x,"columns") and x.data is not None and len(x.data):
                    out["table_preview"]={c.name:np.asarray(x.data[c.name][0]).ravel()[:8].tolist() for c in x.columns[:12]}
                    break
    elif n.endswith((".nc",".nc4",".h5",".hdf5")):
        try:
            import xarray as xr
            with xr.open_dataset(p,decode_cf=False) as d:
                out["variables"]={k:dict(shape=list(v.shape),dtype=str(v.dtype),attrs=dict(v.attrs),first=np.asarray(v.isel({dim:slice(0,3) for dim in v.dims})).ravel()[:8].tolist()) for k,v in d.variables.items()}
                out["attrs"]=dict(d.attrs)
        except Exception as exc:
            import h5py
            out["xarray_error"]=str(exc)
            with h5py.File(p,"r") as h:
                out["attrs"]=dict(h.attrs);out["variables"]={}
                def visit(k,v):
                    if isinstance(v,h5py.Dataset):
                        out["variables"][k]=dict(shape=v.shape,dtype=str(v.dtype),attrs=dict(v.attrs),first=np.asarray(v[tuple(slice(0,3) for _ in v.shape)] if v.shape else v[()]).ravel()[:8].tolist())
                h.visititems(visit)
    else:
        op=gzip.open if n.endswith(".gz") else open
        with op(p,"rt",errors="replace") as f:
            out["preview"]=[f.readline().rstrip()[:500] for _ in range(16)]
    return out
def first_last(it):
    # Streaming scan: record count plus deterministic first and last names.
    count=0;lo=hi=None
    for p in it:
        if not p.is_file():continue
        count+=1
        if lo is None or str(p)<str(lo):lo=p
        if hi is None or str(p)>str(hi):hi=p
    return count,list(dict.fromkeys(p for p in (lo,hi) if p is not None))
def local_probes(root):
    patterns={
      "ATMO2020_CEQ":"phillips2020/atmosphere_models/CEQ_spectra/spec*.txt",
      "ATMO2020_NEQ_weak":"phillips2020/atmosphere_models/NEQ_weak_spectra/spec*.txt",
      "ATMO2020_NEQ_strong":"phillips2020/atmosphere_models/NEQ_strong_spectra/spec*.txt",
      "ATMO2020pp_Meisner":"ATMO_models/ATMO2020pp_ERC/meisner2023/**/spec*.dat",
      "ATMO2020pp_Leggett":"ATMO_models/ATMO2020pp_ERC/leggett2024/**/spec*.dat",
      "ATMO2020_original":"ATMO_models/ATMO2020_STScI_original/*.fits",
      "LOWZ":"LOWZ/models/*_spec.txt",
      "Elf_Owl":"Sonora_ElfOwl_v2_Y/**/*.nc",
      "Flame_Skimmer":"Sonora_Flame_Skimmer/spectra/**/*.nc",
      "SAND":"sand_models/SAND and SANDee/SAND/recommended/*.fits",
      "Bobcat":"sonora_bobcat/spectra/sp*.gz"}
    rows=[]
    for k,patt in patterns.items():
        n,ps=first_last(root.glob(patt));r=dict(family=k,pattern=patt,n_files=n,probes=[])
        for p in ps:
            try:r["probes"].append(probe(p))
            except Exception as e:r["probes"].append(dict(path=str(p),error=type(e).__name__+": "+str(e)))
        rows.append(r);say("LOCAL",k,n)
    # Record exact nearby filenames if assumed spectrum glob did not match.
    for r in rows:
        if r["n_files"]==0:
            base=root/r["pattern"].split("*")[0]
            while not base.is_dir() and base!=root:base=base.parent
            r["directory_sample"]=[str(p) for p in sorted(base.iterdir())[:30]] if base.is_dir() else []
    return rows
def phoenix_probe(root,ledger):
    cat=get(PH+"catalog.fits",root/"catalog.fits",ledger)
    with fits.open(cat,memmap=True) as h:
        d=h[1].data;names={n.upper():n for n in d.names}
        out=dict(n_rows=len(d),columns=list(d.names),preview={n:str(d[n][0]) for n in d.names},representatives=[])
        idx=names.get("INDEX");file=names.get("FILENAME")
        if not idx or not file:raise ValueError("Unexpected PHOENIX catalog schema")
        def st(x):return x.decode().strip() if isinstance(x,bytes) else str(x).strip()
        vals=[]
        for i,v in enumerate(d[idx]):
            try:t,m,g=map(float,st(v).split(","))
            except ValueError:continue
            if 2500<=t<=50000 and -2<=m<=.5 and 0<=g<=5.5:
                vals.append((t,m,g,i))
        if not vals:raise ValueError("No ordinary-star PHOENIX entries")
        out["n_candidate_star_grid_entries"]=len(vals)
        # Only representative spectra here. Full grid is defined after format audit.
        for t0,m0,g0 in [(2800,0,5),(5800,0,4.5),(10000,-1,4),(20000,0,4)]:
            t,m,g,i=min(vals,key=lambda v:abs(np.log(v[0]/t0))*4+abs(v[1]-m0)+abs(v[2]-g0))
            name=st(d[file][i]).split("[")[0]
            p=get(PH+name,safe(root,name),ledger)
            out["representatives"].append(dict(teff=t,mh=m,logg=g,filename=st(d[file][i]),probe=probe(p)))
    return out
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("sed01","models","assets","out"):p.add_argument("--"+n,type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False);a.assets.mkdir(parents=True,exist_ok=True)
    ledger=[];summary=dict(stage="SED02",status="RUNNING",fitting_performed=False,blocks={},errors={})
    def block(name,fn):
        try:summary["blocks"][name]=fn();say("DONE",name)
        except Exception as e:
            summary["errors"][name]=type(e).__name__+": "+str(e)
            (a.out/(name+"_error.txt")).write_text(traceback.format_exc());say("ERROR",name,str(e))
        dump(a.out/"summary.json",summary);dump(a.out/"downloads.json",ledger)
    try:
        if sha(a.sed01/"photometry_long_212.csv")!=PHOT_SHA:raise ValueError("SED01 photometry hash mismatch")
        def filters():
            ret={}
            for b,(pv,path) in BANDS.items():
                u="https://jwst-docs.stsci.edu/files/216457506/"+path+"/"+b+"_mean_system_throughput.txt"
                ret[b]=filter_info(get(u,a.assets/"nircam_stsci_v7"/(b+".txt"),ledger),pv)
            dump(a.out/"filters.json",ret);return {"n":len(ret)}
        block("filters",filters)
        def local():
            t=local_probes(a.models);dump(a.out/"local_spectrum_probes.json",t)
            return {r["family"]:r["n_files"] for r in t}
        block("local_atmospheres",local)
        def sources():
            pinfile=a.assets/"template_revisions.json"
            if pinfile.exists():pins=json.loads(pinfile.read_text())
            else:pins=dict(eazy=pin(EZ,"master"),lephare=pin(LP,"main"));dump(pinfile,pins)
            dump(a.out/"template_revisions.json",pins)
            return pins
        block("revisions",sources)
        def library(key,owner,rev,listpath,base,idx,expected=None):
            root=a.assets/key/rev;url="https://raw.githubusercontent.com/"+owner+"/"+rev+"/"
            listing=get(url+listpath,safe(root,listpath),ledger)
            rows=list_rows(listing)
            if expected is not None and len(rows)!=expected:raise ValueError("Unexpected template list length")
            ret=[]
            for row in rows:
                rel=base+row[idx]
                q=get(url+rel,safe(root,rel),ledger)
                # Read header/first data rows; full unit/coverage review next.
                ret.append(probe(q))
            dump(a.out/(key+"_probes.json"),ret)
            return {"n_templates":len(ret),"commit":rev,"list":str(listing)}
        if "revisions" in summary["blocks"]:
            pins=summary["blocks"]["revisions"]
            block("eazy",lambda:library("eazy","gbrammer/eazy-photoz",pins["eazy"],"templates/fsps_full/tweak_fsps_QSF_12_v3.param","",1,12))
            block("cosmos_gal",lambda:library("cosmos_gal","lephare-photoz/lephare-data",pins["lephare"],"sed/GAL/COSMOS_SED/COSMOS_MOD.list","sed/GAL/",0,31))
            block("salvato_qso",lambda:library("salvato_qso","lephare-photoz/lephare-data",pins["lephare"],"sed/QSO/SALVATO09/AGN_MOD.list","sed/QSO/",0))
        def ph():
            r=phoenix_probe(a.assets/"phoenix_stsci",ledger);dump(a.out/"phoenix_probe.json",r)
            return dict(n_catalog_rows=r["n_rows"],n_star_entries=r["n_candidate_star_grid_entries"],n_representatives=len(r["representatives"]))
        block("phoenix",ph)
        summary["status"]="COMPLETE_WITH_ERRORS" if summary["errors"] else "ACQUISITION_AND_PROBES_COMPLETE"
    except Exception as e:
        summary["status"]="FAILED";summary["errors"]["fatal"]=str(e);(a.out/"error.txt").write_text(traceback.format_exc())
    finally:
        summary["gate"]="HOLD_SYNTHETIC_GRID";summary["note"]="PHOENIX representative files only; CIGALE, Larson high-z and Morley not acquired in this stage. Spectral units, atmospheric parameter coverage, redshift/IGM/dust policy and AIC accounting require review. Existing inputs not modified."
        dump(a.out/"summary.json",summary);dump(a.out/"downloads.json",ledger)
        with zipfile.ZipFile(a.out/"review_sed02_pm212.zip","w",zipfile.ZIP_DEFLATED) as z:
            for f in sorted(a.out.iterdir()):
                if f.suffix in (".json",".txt"):z.write(f,f.name)
        say(json.dumps(summary,indent=2));say("REVIEW_ZIP",a.out/"review_sed02_pm212.zip")
if __name__=="__main__":main()
