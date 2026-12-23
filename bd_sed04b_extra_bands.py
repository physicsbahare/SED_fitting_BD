#!/usr/bin/env python3
"""SED04b: independent catalog cross-calibration and extra NIRCam model bands.
No final likelihood, new selection, or changes to the reviewed four-band grid.
PRIMER catalogs are discovered by public release listing, never by source data upload.
"""
import argparse, gzip, hashlib, json, os, shutil, subprocess, tarfile, traceback
import urllib.parse, urllib.request, xml.etree.ElementTree as ET, zipfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from astropy.io import fits
import bd_sed02_assets as assets
import bd_sed03a_grid as base
import bd_sed03b_repair_screen as screen
import bd_sed03c_verified_curves as curves
import bd_sed04a_multiband_predictive as previous

OLD=tuple(base.BANDS)
NEW=("F090W","F200W","F356W","F410M")
URLS={
"F090W":("https://jwst-docs.stsci.edu/files/216457506/216457511/1/1762454197925/F090W_mean_system_throughput.txt",.902),
"F200W":("https://jwst-docs.stsci.edu/files/216457506/216457520/1/1762454205059/F200W_mean_system_throughput.txt",1.988),
"F356W":("https://jwst-docs.stsci.edu/files/216457506/216457529/1/1762454214750/F356W_mean_system_throughput.txt",3.565),
"F410M":("https://jwst-docs.stsci.edu/files/216457506/216457532/1/1762454217942/F410M_mean_system_throughput.txt",4.083)}
EXT={"EAZY_FSPS","LePHARE_COSMOS","Salvato_QSO","Larson_BPASS_Cloudy"}
DJA="https://s3.amazonaws.com/grizli-v2/"
PREFIX="JwstMosaics/v7/"

def say(*x):print(*x,flush=True)
def readj(p):return json.loads(p.read_text())
def dump(p,x):
    t=p.with_suffix(p.suffix+".tmp");t.write_text(json.dumps(x,indent=2,default=str)+"\n");t.replace(p)
def write(p,x):base.csvwrite(p,x)
def sha(p):return base.sha(p)
def unique_dir(root,pattern,name,digest):
    matches=[p for p in sorted(root.glob(pattern)) if (p/name).is_file() and sha(p/name)==digest]
    if len(matches)!=1:raise ValueError(f"Expected one verified {name}; found {len(matches)}")
    return matches[0]

def catalog_compare(phot, extra):
    cols=["candidate_id","band","flux_njy","corrected_error_catalog"]
    orig=phot[cols].rename(columns={"flux_njy":"original_flux_njy","corrected_error_catalog":"original_error_njy"})
    q=extra[~extra.extra_band & extra.status.eq("MEASURED_REVIEW")].merge(orig,on=["candidate_id","band"],validate="many_to_one")
    q["difference_njy"]=q.flux_njy-q.original_flux_njy
    q["comparison_sigma_njy"]=np.sqrt(q.error_njy**2+q.original_error_njy**2+(.05*q.flux_njy)**2+(.05*q.original_flux_njy)**2)
    q["comparison_pull"]=q.difference_njy/q.comparison_sigma_njy
    keys=["candidate_id","catalog","path","method"]
    g=q.groupby(keys,as_index=False).agg(n_common=("band","nunique"),max_abs_pull=("comparison_pull",lambda x:float(np.max(np.abs(x)))))
    g["crosscal_status"]=np.where(g.n_common<2,"INSUFFICIENT_COMMON_BANDS",np.where(g.max_abs_pull<=3,"CONSISTENT_REVIEW","DISCREPANT_REVIEW"))
    # A descriptive cross-survey diagnostic; errors may be correlated.
    # It does not reject candidates or approve extra bands for likelihood.
    e=extra[extra.extra_band].merge(g,on=keys,how="left",validate="many_to_one")
    e["crosscal_status"]=e.crosscal_status.fillna("NO_COMMON_MEASUREMENT")
    e["approved_for_fit"]=False
    return q,g,e

def list_release(prefix):
    key=PREFIX+prefix
    url=DJA+"?"+urllib.parse.urlencode({"list-type":"2","prefix":key,"max-keys":"1000"})
    with urllib.request.urlopen(url,timeout=60) as r:root=ET.fromstring(r.read(8*1024**2))
    ns={"s":"http://s3.amazonaws.com/doc/2006-03-01/"}
    if root.findtext("s:IsTruncated",namespaces=ns)=="true":raise ValueError("Unexpected truncated release listing")
    return [(x.findtext("s:Key",namespaces=ns),int(x.findtext("s:Size",namespaces=ns))) for x in root.findall("s:Contents",ns)]

def extract_catalog(p,dest):
    # Only one regular, explicitly named catalog member; no tar path extraction.
    with tarfile.open(p,"r:*") as f:
        ms=[m for m in f if m.isfile() and Path(m.name).name.endswith("_phot_apcorr.fits")]
        if len(ms)!=1 or ms[0].size>2*1024**3:raise ValueError("No unique bounded aperture-corrected catalog")
        dest=dest/Path(ms[0].name).name
        if dest.exists():
            h=hashlib.sha256()
            with f.extractfile(ms[0]) as src:
                for b in iter(lambda:src.read(1024**2),b""):h.update(b)
            if h.hexdigest()!=sha(dest):raise ValueError("Existing catalog differs from archive")
        else:
            tmp=dest.with_suffix(".part")
            with f.extractfile(ms[0]) as src,tmp.open("wb") as out:shutil.copyfileobj(src,out)
            tmp.replace(dest)
    return dest

def primer(a,targets,ledger):
    loc=a.jwst/"PRIMER"
    dest=a.assets/"sed04b_primer";dest.mkdir(parents=True,exist_ok=True)
    paths=sorted(set(p for root in (loc,dest) if root.is_dir() for p in root.rglob("*") if p.is_file() and "primer-cosmos" in p.name.lower() and p.name.endswith(("_phot.fits","_phot_apcorr.fits","_phot.fits.gz","_phot_apcorr.fits.gz"))))
    audit=[]
    if not any("_phot_apcorr" in p.name for p in paths):
        for prefix in ("primer-cosmos-grizli-v7.0","primer-cosmos-east-grizli-v7.0","primer-cosmos-west-grizli-v7.0"):
            try:
                entries=list_release(prefix)
                picks=[(k,n) for k,n in entries if k.endswith("_phot_apcorr.fits")]
                if not picks:picks=[(k,n) for k,n in entries if k.endswith("-fix.photoz.tar.gz")]
                if not picks:picks=[(k,n) for k,n in entries if k.endswith("_phot.fits")]
                if not picks:raise ValueError("No documented catalog product in release listing")
                if len(picks)!=1:raise ValueError("Ambiguous catalog products")
                k,n=picks[0]
                if n>512*1024**2:raise ValueError("Catalog/archive exceeds 512 MiB download cap")
                p=assets.get(DJA+urllib.parse.quote(k,safe="/"),dest/Path(k).name,ledger,limit=512*1024**2)
                if p.name.endswith(".tar.gz"):p=extract_catalog(p,dest)
                paths.append(p)
                if prefix=="primer-cosmos-grizli-v7.0" and "_phot_apcorr" in p.name:break
            except Exception as e:audit.append(dict(path=prefix,status="DOWNLOAD_REVIEW",reason=str(e)))
    mm=[];ff=[];ss=[]
    for p in sorted(set(paths)):
        try:
            if p.name.endswith(".gz"):
                # Decompress to a new disk-backed file rather than loading the full table in RAM.
                q=dest/(sha(p)[:16]+"_"+p.name[:-3])
                if not q.exists():
                    tmp=q.with_suffix(".part");size=0
                    with gzip.open(p,"rb") as src,tmp.open("wb") as out:
                        for chunk in iter(lambda:src.read(1024**2),b""):
                            size+=len(chunk)
                            if size>2*1024**3:raise ValueError("Uncompressed catalog exceeds 2 GiB cap")
                            out.write(chunk)
                    tmp.replace(q)
                p=q
            m,f,s=previous.phot_catalog(p,targets,"PRIMER")
            mm.append(m);ff.append(f);ss.append(s)
            audit.append(dict(path=str(p),sha256=sha(p),status="OK",n_matches=int(m.unique_match.sum()),n_rows=len(f)))
        except Exception as e:audit.append(dict(path=str(p),status="ERROR",reason=str(e)))
    write(a.out/"primer_audit.csv",pd.DataFrame(audit,columns=["path","sha256","status","reason","n_matches","n_rows"]))
    if mm:write(a.out/"primer_matches.csv",pd.concat(mm,ignore_index=True))
    if ss:write(a.out/"primer_schema.csv",pd.concat(ss,ignore_index=True))
    return pd.concat(ff,ignore_index=True) if ff else pd.DataFrame()

def load_filters(a,ledger):
    f=base.load_filters(readj(a.sed02/"filters.json"))
    meta={}
    for b,(url,pivot) in URLS.items():
        p=assets.get(url,a.assets/"sed04b_stsci_v7"/(b+".txt"),ledger)
        m=assets.filter_info(p,pivot);meta[b]=m
        w,t=np.loadtxt(p,skiprows=1).T
        f[b]=(w,t,float(base.TRAP(t/w,w)))
    dump(a.out/"extra_filters.json",meta)
    return f,meta

def raw_mean(w,f,fil,z=0.,av=None,slope=None,igm=None):
    fw,ft,den=fil
    lo=max(fw[0],w[0]);hi=min(fw[-1],w[-1])
    if hi<=lo:return None,0.
    native=w[np.searchsorted(w,lo,"right"):np.searchsorted(w,hi,"left")]
    filt=fw[np.searchsorted(fw,lo,"right"):np.searchsorted(fw,hi,"left")]
    x=np.unique(np.r_[lo,native,filt,hi]);q=np.r_[lo,filt,hi]
    cov=min(1.,float(base.TRAP(np.interp(q,fw,ft)/q,q)/den))
    if cov<base.MIN_COVERAGE:return None,cov
    wt=np.interp(x,fw,ft)/x;y=np.interp(x,w,f)*wt
    if av is not None:
        rest=x/(1+z);tr=np.ones(len(x));mask=rest*1e4<1300
        if z>0 and mask.any():tr[mask]=igm.full_IGM(float(z),x[mask]*1e4)
        if not np.isfinite(tr).all() or (tr<0).any() or (tr>1.00001).any():raise ValueError("Invalid IGM")
        atten=10**(-.4*av[:,None]*(rest[None,:]/.55)**slope[:,None])
        y=y[None,:]*np.clip(tr,0,1)[None,:]*atten
    v=base.TRAP(y,x,axis=-1)/base.TRAP(wt,x)
    if not np.isfinite(v).all() or (np.asarray(v)<0).any():raise ValueError("Invalid synthetic flux")
    return v,cov

def local_init(filters):
    global F
    F=filters
def local_one(r):
    o={"grid_row":r["grid_row"],"status":"OK"}
    try:
        p=Path(r["path"])
        # Existing spectral identity metadata is checked when present.
        st=p.stat()
        for k,v in (("bytes",st.st_size),("mtime_ns",st.st_mtime_ns)):
            old=r.get(k)
            if old is not None and pd.notna(old) and int(old)!=v:raise ValueError("Spectrum identity metadata changed: "+k)
        w,f=curves.load_local(r["family"],str(p),r.get("column"))
        ref=max(OLD,key=lambda b:r[b]);den,_=raw_mean(w,f,F[ref])
        if den is None or den<=0 or not np.isclose(r[ref],1):raise ValueError("Invalid original normalization anchor")
        # A second original band is used only as a numerical consistency check;
        # original saved photometry is never replaced.
        check=sorted(OLD,key=lambda b:r[b],reverse=True)[1]
        v,_=raw_mean(w,f,F[check])
        if v is None or not np.isclose(v/den,r[check],rtol=2e-5,atol=2e-8):raise ValueError("Original color reconstruction mismatch")
        for b in NEW:
            v,c=raw_mean(w,f,F[b]);o[b]=np.nan if v is None else float(v/den);o["coverage_"+b]=c
        if any(not np.isfinite(o[b]) for b in NEW):o["status"]="PARTIAL_BAND_COVERAGE"
    except Exception as e:o.update(status="ERROR",reason=type(e).__name__+": "+str(e)[:300])
    return o

def ext_one(g,filters,igm):
    p=Path(g.path.iloc[0]);w,f=np.loadtxt(p,usecols=(0,1)).T
    w,f,_=screen.repair(w,f)
    if w is None:raise ValueError("Unresolved duplicate knots")
    w,f=base.clean(w/1e4,f,"lambda")
    out=[]
    for z,q in g.groupby("redshift",sort=False):
        q=q.reset_index(drop=True);av=q.extra_av.fillna(0).to_numpy(float);slope=q.dust_slope.fillna(-.7).to_numpy(float)
        if not np.isfinite(av+slope).all():raise ValueError("Invalid dust metadata")
        raw={};cov={}
        anchors=q[list(OLD)].to_numpy(float);mx=np.argmax(anchors,axis=1)
        second=np.argsort(anchors,axis=1)[:,-2]
        for b in set(NEW)|{OLD[i] for i in np.r_[mx,second]}:
            v,c=raw_mean(w*(1+z),f,filters[b],float(z),av,slope,igm)
            raw[b]=np.full(len(q),np.nan) if v is None else np.asarray(v);cov[b]=c
        for i,r in q.iterrows():
            den=raw[OLD[mx[i]]][i];check=raw[OLD[second[i]]][i]
            o={"grid_row":int(r.grid_row),"status":"OK"}
            if not np.isfinite(den) or den<=0 or not np.isclose(anchors[i,mx[i]],1) or not np.isclose(check/den,anchors[i,second[i]],rtol=2e-5,atol=2e-8):
                o.update(status="ERROR",reason="Original color reconstruction mismatch")
            else:
                for b in NEW:o[b]=float(raw[b][i]/den);o["coverage_"+b]=cov[b]
                if any(not np.isfinite(o[b]) for b in NEW):o["status"]="PARTIAL_BAND_COVERAGE"
            out.append(o)
    return pd.DataFrame(out)

def checkpoint(a,key,rows,run):
    p=a.out/"parts"/(key+".csv.gz");j=p.with_suffix(".json")
    if p.exists() and j.exists():
        rec=readj(j)
        if rec["sha256"]!=sha(p) or rec["n"]!=len(rows):raise ValueError("Checkpoint mismatch "+key)
        t=pd.read_csv(p)
        if set(t.grid_row)!=set(rows.grid_row) or t.grid_row.duplicated().any():raise ValueError("Checkpoint row membership mismatch "+key)
        return t
    if p.exists() or j.exists():raise ValueError("Incomplete checkpoint "+key+"; inspect before removing")
    t=run()
    if len(t)!=len(rows) or t.grid_row.duplicated().any() or set(t.grid_row)!=set(rows.grid_row):raise ValueError("Invalid computed shard "+key)
    # Keep the exact original band values and stable model row keys.
    t=rows.merge(t,on="grid_row",validate="one_to_one")
    write(p,t);dump(j,{"sha256":sha(p),"n":len(t)})
    return t

def extend(a,filters,grid):
    part=a.out/"parts";part.mkdir(exist_ok=True)
    local=grid[~grid.family.isin(EXT)]
    extra=grid[grid.family.isin(EXT)]
    stats=[]
    with ProcessPoolExecutor(max_workers=a.jobs,initializer=local_init,initargs=(filters,)) as pool:
        for start in range(0,len(local),512):
            q=local.iloc[start:start+512]
            t=checkpoint(a,f"local_{start:07d}",q,lambda:pd.DataFrame(list(pool.map(local_one,q.to_dict("records"),chunksize=8))))
            stats.append(t.groupby(["family","status"]).size().rename("n").reset_index())
            say("LOCAL",min(start+512,len(local)),len(local),t.status.value_counts().to_dict())
    igm,rev=base.prepare_igm(a.assets/"igm_inoue14",[])
    if rev!="5c0792342ed556f0a3a2dcb5b90650261f94d5b3":raise ValueError("IGM revision mismatch")
    for i,(_,q) in enumerate(extra.groupby("path",sort=True)):
        def run():
            try:return ext_one(q,filters,igm)
            except Exception as e:return pd.DataFrame({"grid_row":q.grid_row,"status":"ERROR","reason":str(e)[:300]})
        t=checkpoint(a,f"extragal_{i:03d}",q,run)
        stats.append(t.groupby(["family","status"]).size().rename("n").reset_index())
        say("EXTRAGAL",i+1,extra.path.nunique(),t.status.value_counts().to_dict())
    counts=pd.concat(stats).groupby(["family","status"],as_index=False).n.sum()
    write(a.out/"model_extension_counts.csv",counts)
    if counts.n.sum()!=len(grid):raise ValueError("Incomplete model extension")
    return counts.to_dict("records")

def self_test():
    w=np.linspace(.5,5,10001);fw=np.linspace(1,2,101);ft=np.ones(101)
    fil=(fw,ft,float(base.TRAP(ft/fw,fw)))
    v,c=raw_mean(w,np.ones_like(w)*2,fil)
    assert abs(v-2)<1e-10 and c>.999
    v,c=raw_mean(w[w<1.5],np.ones(sum(w<1.5)),fil)
    assert v is None and c<.999
    ph=pd.DataFrame(dict(candidate_id=[1,1],band=["F115W","F444W"],flux_njy=[-1.,10.],corrected_error_catalog=[2.,1.]))
    x=pd.DataFrame(dict(candidate_id=[1,1,1],catalog="test",path="test",method="test",band=["F115W","F444W","F356W"],flux_njy=[-2.,10.,-3.],error_njy=[2.,1.,2.],status="MEASURED_REVIEW",extra_band=[False,False,True]))
    _,g,e=catalog_compare(ph,x);assert g.crosscal_status.iloc[0]=="CONSISTENT_REVIEW" and e.flux_njy.iloc[0]==-3 and not e.approved_for_fit.iloc[0]
    say("PASS: signed-flux comparison, full band integration, missing coverage")

def report(a,info):
    dump(a.out/"summary.json",info)
    z=a.out/"review_sed04b_pm212.zip";tmp=z.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as f:
        for p in sorted(a.out.iterdir()):
            if p.is_file() and p.suffix in (".csv",".json",".txt") and p.name!="run.log":f.write(p,p.name)
    tmp.replace(z)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bd",type=Path);p.add_argument("--jwst",type=Path);p.add_argument("--assets",type=Path);p.add_argument("--jobs",type=int,default=2);p.add_argument("--self-test",action="store_true")
    a=p.parse_args();self_test()
    if a.self_test:return
    if not all((a.bd,a.jwst,a.assets)) or not 1<=a.jobs<=4:p.error("Supply paths and 1-4 jobs")
    results=a.bd/"results";a.out=results/"sed04b_pm212_v1";a.out.mkdir(parents=True,exist_ok=True)
    ledger=[];info={"stage":"SED04b","status":"RUNNING","blocks":{},"errors":{},"note":"No new band enters likelihood. CAL flux extraction, CIGALE, Morley, F770W/optical synthetic grids remain pending."}
    try:
        a.sed01=unique_dir(results,"sed01_pm212_*","sed_selected_212.csv",previous.SEL_SHA)
        a.sed02=unique_dir(results,"sed02*","filters.json",base.FILTER_SHA)
        a.sed03a=results/"sed03a_pm212_v1";a.sed03b=results/"sed03b_pm212_v2";a.sed04a=results/"sed04a_pm212_v1"
        for n,h in screen.REVIEW.items():base.verify(a.sed03a/n,h)
        base.verify(a.sed01/"photometry_long_212.csv",screen.PHOT_SHA)
        base.verify(a.sed03b/"summary.json",previous.S03B_SHA)
        prior=readj(a.sed04a/"summary.json")
        if prior["status"]!="COMPLETE" or prior["blocks"]["larson"]["n_grid_rows"]!=50040:raise ValueError("Reviewed SED04a required")
        prov04=readj(a.sed04a/"provenance.json")
        if prov04["code"]!="4f02999c6e69e8909d80fe3bc9578a0a2d150163" or prov04["selected_sha"]!=previous.SEL_SHA:raise ValueError("Wrong SED04a provenance")
        targets=pd.read_csv(a.sed01/"sed_selected_212.csv");phot=pd.read_csv(a.sed01/"photometry_long_212.csv")
        if len(targets)!=212 or targets.candidate_id.nunique()!=212 or len(phot)!=848 or set(phot.candidate_id)!=set(targets.candidate_id):raise ValueError("Frozen sample mismatch")
        local,star,ext=previous.grids(a)
        for r in readj(a.sed04a/"larson_sources.json")["templates"]:base.verify(Path(r["path"]),r["sha256"])
        lp=a.sed04a/"larson_grid.csv.gz";larson=pd.read_csv(lp)
        if len(larson)!=50040 or larson.path.nunique()!=6:raise ValueError("Larson grid mismatch")
        cs=["family","source_class","path","column","teff_K","redshift","extra_av","dust_slope","bytes","mtime_ns",*OLD]
        grid=pd.concat([q.reindex(columns=cs) for q in (local,star,ext,larson)],ignore_index=True)
        if len(grid)!=817537:raise ValueError("Grid row count mismatch")
        grid.insert(0,"grid_row",np.arange(len(grid)))
        filters,meta=load_filters(a,ledger)
        prov={"code":subprocess.check_output(["git","-C",str(Path(__file__).resolve().parent),"rev-parse","HEAD"],text=True).strip(),"selected_sha":previous.SEL_SHA,"phot_sha":screen.PHOT_SHA,"sed04a_summary_sha":sha(a.sed04a/"summary.json"),"sed04a_review_sha":sha(a.sed04a/"additional_photometry_review.csv"),"larson_grid_sha":sha(lp),"old_filter_sha":base.FILTER_SHA,"extra_filter_hashes":{b:m["sha256"] for b,m in meta.items()},"grid_value_fingerprint":hashlib.sha256(pd.util.hash_pandas_object(grid,index=False).to_numpy().tobytes()).hexdigest()}
        pp=a.out/"provenance.json"
        if pp.exists() and readj(pp)!=prov:raise ValueError("Provenance changed; do not resume in same directory")
        dump(pp,prov)
        extra=pd.read_csv(a.sed04a/"additional_photometry_review.csv")
        if not set(extra.candidate_id).issubset(set(targets.candidate_id)):raise ValueError("Unexpected catalog IDs")
        try:
            pr=primer(a,targets,ledger)
            if len(pr):extra=pd.concat([extra,pr],ignore_index=True);write(a.out/"primer_photometry_review.csv",pr)
            q,g,e=catalog_compare(phot,extra)
            write(a.out/"common_band_comparisons.csv",q);write(a.out/"crosscal_by_source_method.csv",g);write(a.out/"additional_photometry_crosscal.csv",e)
            v=e[e.status.eq("MEASURED_REVIEW")]
            c=v.groupby(["catalog","method","band","crosscal_status"]).candidate_id.nunique().rename("n_candidates").reset_index()
            write(a.out/"crosscal_coverage.csv",c)
            n=v.candidate_id.nunique()
            info["blocks"]["catalogs"]={"n_sources_with_review_flux":int(n),"n_primer_rows":len(pr),"n_primer_sources":int(pr.candidate_id.nunique()) if len(pr) else 0,"n_consistent_catalog_method_pairs":int(g.crosscal_status.eq("CONSISTENT_REVIEW").sum())}
        except Exception as e:info["errors"]["catalogs"]=str(e);(a.out/"catalog_error.txt").write_text(traceback.format_exc())
        report(a,info)
        info["blocks"]["model_extension"]=extend(a,filters,grid)
        errors=sum(x["n"] for x in info["blocks"]["model_extension"] if x["status"]=="ERROR")
        info["status"]="COMPLETE_WITH_REVIEW" if errors or info["errors"] or not info["blocks"].get("catalogs",{}).get("n_primer_rows") else "COMPLETE"
    except Exception as e:
        info["status"]="FAILED";info["errors"]["fatal"]=type(e).__name__+": "+str(e);(a.out/"error.txt").write_text(traceback.format_exc())
    finally:
        dump(a.out/"downloads.json",ledger);report(a,info);say(json.dumps(info,indent=2));say("REVIEW",a.out/"review_sed04b_pm212.zip")
    if info["status"]=="FAILED":raise SystemExit(1)
if __name__=="__main__":main()
