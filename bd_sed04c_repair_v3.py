#!/usr/bin/env python3
"""SED04c: new physical galaxy and Morley grids, and cached CAL aperture photometry.
Separate modes, immutable prior results, checkpointed outputs; no final classification.
"""
import argparse, hashlib, importlib, itertools, json, os, re, subprocess, sys, traceback, zipfile, tempfile, ast, inspect
from pathlib import Path
import numpy as np
import pandas as pd

OLD=("F115W","F150W","F277W","F444W")
EXTRA=("F090W","F200W","F356W","F410M")
SVO="https://svo2.cab.inta-csic.es/theory/newov2/ssap.php?model=morley12&REQUEST=queryData"
SEL_SHA="6afbbfdc09b0fbca5f2113a2af8e9cda9fc224d87df7d395d18fb1c25975415f"
CAL_SHA="1b7f2709b3a3ab91ceb058a69d05f46a6e1c0bd38572ade29e2c49a13ff08053"
def say(*x): print(*x,flush=True)
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1048576),b""):h.update(b)
    return h.hexdigest()
def readj(p):return json.loads(p.read_text())
def dump(p,x):
    t=p.with_name(p.name+".tmp");t.write_text(json.dumps(x,indent=2,default=str)+"\n");t.replace(p)
def csv(p,t):
    tmp=p.with_name(p.name+".tmp");t.to_csv(tmp,index=False,compression="gzip" if p.name.endswith(".gz") else None);tmp.replace(p)
def npz(p,**x):
    t=p.with_name(p.stem+".tmp.npz");np.savez_compressed(t,**x);t.replace(p)
def verify(p,h):
    if sha(p)!=h:raise ValueError("Input hash mismatch: "+str(p))
def checkpoint(p,signature,fn):
    j=p.with_name(p.name+".json")
    signature=json.loads(json.dumps(signature,default=str))
    if p.exists() and j.exists():
        r=readj(j)
        if r["signature"]!=signature or r["sha256"]!=sha(p):raise ValueError("Checkpoint mismatch "+str(p))
        return pd.read_csv(p)
    if p.exists() or j.exists():raise ValueError("Incomplete checkpoint "+str(p))
    t=fn();csv(p,t);dump(j,{"signature":signature,"sha256":sha(p)});return t
def report(a,info):
    dump(a.out/"summary.json",info)
    dest=a.out/f"review_sed04c_{a.mode}.zip";tmp=dest.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
        for p in sorted(a.out.iterdir()):
            if p.is_file() and p.suffix in (".csv",".json",".txt",".png") and p.name!="run.log":z.write(p,p.name)
    tmp.replace(dest)
def provenance(a,x):
    p=a.out/"provenance.json"
    x={"mode":a.mode,"code":sha(Path(__file__)),**x}
    if p.exists() and readj(p)!=x:raise ValueError("Provenance changed; use a new output directory")
    dump(p,x);return x
def selected(a):
    d=[p for p in a.results.glob("sed01_pm212_*") if (p/"sed_selected_212.csv").is_file() and sha(p/"sed_selected_212.csv")==SEL_SHA]
    if len(d)!=1:raise ValueError("Expected unique verified SED01")
    t=pd.read_csv(d[0]/"sed_selected_212.csv")
    if len(t)!=212 or t.candidate_id.nunique()!=212:raise ValueError("Frozen sample mismatch")
    return t
def filters(a):
    import bd_sed03a_grid as base
    import bd_sed04b_extra_bands as ext
    a.sed02=ext.unique_dir(a.results,"sed02*","filters.json",base.FILTER_SHA)
    # Use the same assets and downloader as SED04b. No need for its grid output.
    f=base.load_filters(readj(a.sed02/"filters.json"));meta=readj(a.sed02/"filters.json")
    ledger=[]
    for b,(url,pivot) in ext.URLS.items():
        import bd_sed02_assets as assets
        existing=a.assets/"sed04b_stsci_v7"/(b+".txt")
        receipt=existing.with_name(existing.name+".source.json")
        if existing.is_file() and receipt.is_file() and readj(receipt).get("url")==url and readj(receipt).get("sha256")==sha(existing):p=existing
        else:p=assets.get(url,a.assets/("sed04c_stsci_v7_"+a.mode)/(b+".txt"),ledger)
        m=assets.filter_info(p,pivot);meta[b]=m
        w,t=np.loadtxt(p,skiprows=1).T
        f[b]=(w,t,float(base.TRAP(t/w,w)))
    dump(a.out/"filters.json",meta);return f,meta
def bands(w,f,fil,z=0.,igm=None):
    import bd_sed04b_extra_bands as ext
    w=w*(1+z);v={};c={}
    for b,x in fil.items():
        if igm is None or z==0:q,cover=ext.raw_mean(w,f,x)
        else:q,cover=ext.raw_mean(w,f,x,z,np.array([0.]),np.array([-.7]),igm)
        v[b]=float(np.asarray(q).ravel()[0]) if q is not None else np.nan;c["coverage_"+b]=cover
    original=np.array([v[b] for b in OLD])
    if not np.isfinite(original).all() or max(original)<=0:raise ValueError("Incomplete original filter support")
    return {**{k:x/max(original) for k,x in v.items()},**c}
def cigar_plan():
    # Delayed SFH, optional recent burst. Ages and timescales in Myr.
    # Separate populations without labeling an unmeasured equivalent width.
    rows=[]
    groups=[
      ("star_forming",(100,300,700,1500,3000,6000),(300,1000,3000,10000),(0.,),(.0004,.004,.02),(-3.,-2.),(.01,.15,.4)),
      ("dusty",(300,700,1500,3000,6000),(300,1000,3000),(0.,.1),(.004,.02),(-3.,-2.),(.6,1.2,2.0)),
      ("quiescent",(700,1500,3000,6000,10000),(50,100,300),(0.,),(.004,.02),(-3.,),(.01,.15)),
      ("young_emission_line",(10,30,100,300),(100,1000),(0.,.1),(.0004,.004,.02),(-3.,-2.,-1.5),(.001,.1,.3))]
    for label,ages,taus,bursts,zs,logs,ebvs in groups:
        for age,tau,burst,zmet,logu,ebv in itertools.product(ages,taus,bursts,zs,logs,ebvs):
            if label=="quiescent" and age/tau<5:continue
            if burst and age<=10:continue
            if label=="dusty" and not burst and age/tau>5:continue
            rows.append(dict(population=label,age=age,tau=tau,burst=burst,metallicity=zmet,logU=logu,EBV=ebv,alpha=2.0))
    return rows
MODULE_DEFAULTS={}
def configuration_defaults(a):
    from configobj import ConfigObj
    names=["sfhdelayed","bc03","nebular","dustatt_modified_starburst","dale2014","redshifting"]
    exe=Path(sys.executable).parent/"pcigale"
    with tempfile.TemporaryDirectory(prefix="cigale_config_",dir=a.out) as d:
        d=Path(d)
        def cli(command):
            say("CIGALE configuration:",command)
            p=subprocess.run([str(exe),command],cwd=d,capture_output=True,text=True,encoding="utf-8",timeout=180,env={**os.environ,"PYTHONUTF8":"1","PYTHONIOENCODING":"utf-8"})
            with (a.out/"cigale_configuration.log").open("a",encoding="utf-8") as log:log.write(p.stdout+"\n"+p.stderr+"\n")
            if p.returncode:raise RuntimeError("pcigale "+command+" failed; see cigale_configuration.log")
        cli("init")
        cfg=ConfigObj(str(d/"pcigale.ini"),encoding="utf-8",default_encoding="utf-8")
        cfg["sed_modules"]=names
        cfg["analysis_method"]="savefluxes"
        cfg["cores"]="1"
        cfg.write()
        say("CIGALE configuration saved as UTF-8")
        cli("genconf")
        conf=ConfigObj(str(d/"pcigale.ini"),encoding="utf-8",default_encoding="utf-8")
        (a.out/"cigale_generated.ini.txt").write_text((d/"pcigale.ini").read_text(encoding="utf-8"),encoding="utf-8")
        def typed(x):
            if isinstance(x,list):
                if len(x)!=1:raise ValueError("Non-scalar default must be explicitly reviewed: "+repr(x))
                x=x[0]
            if not isinstance(x,str):return x
            if x.lower() in ("true","false"):return x.lower()=="true"
            try:return ast.literal_eval(x)
            except (ValueError,SyntaxError):return x
        for name in names[:-1]:
            MODULE_DEFAULTS[name]={k:typed(v) for k,v in conf["sed_modules_params"][name].items()}
        dump(a.out/"cigale_defaults.json",MODULE_DEFAULTS)
def module(name,overrides):
    from pcigale import sed_modules
    pars=dict(MODULE_DEFAULTS[name])
    unknown=set(overrides)-set(pars)
    if unknown:raise ValueError(name+" unsupported parameter(s): "+str(unknown))
    pars.update(overrides)
    if any(v is None for v in pars.values()):raise ValueError(name+" missing explicit parameter")
    return sed_modules.get_module(name,**pars),pars
def galaxy_sed(r):
    from pcigale.sed import SED
    from astropy import units as u
    # Do not apply CIGALE's redshifting or any additional dust screen:
    # rest-frame spectra use the same Inoue IGM prescription as the existing grid.
    mods=[
      ("sfhdelayed",dict(tau_main=float(r["tau"]),age_main=int(r["age"]),tau_burst=20.,age_burst=10,f_burst=float(r["burst"]),normalise=True)),
      ("bc03",dict(imf=1,metallicity=float(r["metallicity"]),separation_age=10)),
      ("nebular",dict(logU=float(r["logU"]),zgas=float(r["metallicity"]),f_esc=0.,f_dust=0.,lines_width=200.,emission=True)),
      ("dustatt_modified_starburst",dict(E_BV_lines=float(r["EBV"]),E_BV_factor=.44,uv_bump_amplitude=0.,powerlaw_slope=0.)),
      ("dale2014",dict(fracAGN=0.,alpha=float(r["alpha"])))]
    sed=SED();params={}
    for name,overrides in mods:
        m,p=module(name,overrides);m.process(sed);params[name]=p
    # CIGALE SED convention: wavelength in nm, luminosity in W/nm.
    w=np.asarray(sed.wavelength_grid,float);L=np.asarray(sed.luminosity,float)
    if w.ndim!=1 or L.shape!=w.shape or not np.isfinite(w+L).all() or np.any(np.diff(w)<=0):raise ValueError("Invalid CIGALE spectrum")
    if L.min() < -1e-8*np.max(abs(L)):raise ValueError("Negative total luminosity")
    L=np.maximum(L,0.)
    fnu=(L*u.W/u.nm).to_value(u.W/u.Hz,equivalencies=u.spectral_density(w*u.nm))
    info={k:float(v) for k,v in sed.info.items() if np.isscalar(v) and isinstance(v,(int,float,np.number)) and np.isfinite(v)}
    if not any(k.startswith("nebular") for k in getattr(sed,"contribution_names",[])):
        # Do not silently produce a continuum-only contaminant grid.
        if not any(k.startswith("nebular") for k in info):raise ValueError("No nebular component identified")
    return w/1000.,L,fnu,params,info
def cigale(a,fil,meta):
    import bd_sed03a_grid as base
    import pcigale
    from astropy.cosmology import Planck18
    configuration_defaults(a)
    say("CIGALE generated defaults loaded")
    plan=cigar_plan();zgrid=np.asarray(base.ZGRID,float)
    root=a.out/"spectra";root.mkdir(exist_ok=True)
    parts=a.out/"parts";parts.mkdir(exist_ok=True)
    # A smoke model must succeed before the main loop. Write actual module defaults.
    say("CIGALE smoke test: first physical spectrum")
    w,L,f,params,info=galaxy_sed(plan[0])
    if not np.isfinite(f).all() or max(f)<=0:raise ValueError("CIGALE smoke model invalid")
    dump(a.out/"cigale_smoke.json",{"module_parameters":params,"info":info,"wavelength_um":[float(w.min()),float(w.max())],"n_points":len(w),"package":str(pcigale.__file__)})
    csv(a.out/"planned_rest_models.csv",pd.DataFrame(plan))
    provenance(a,{"filter_sha":{k:v["sha256"] for k,v in meta.items()},"plan_sha":sha(a.out/"planned_rest_models.csv"),"cigale_source":str(pcigale.__file__),"defaults":MODULE_DEFAULTS,"zgrid":zgrid.tolist()})
    igm,rev=base.prepare_igm(a.assets/"igm_inoue14",[])
    if rev!="5c0792342ed556f0a3a2dcb5b90650261f94d5b3":raise ValueError("IGM revision mismatch")
    ages=Planck18.age(zgrid).to_value("Myr")
    counts=[]
    for label in sorted({r["population"] for r in plan}):
        say("CIGALE smoke test:",label)
        probe=next(r for r in plan if r["population"]==label)
        ww,LL,ff,pp,ii=galaxy_sed(probe)
        if not np.isfinite(ff).all() or max(ff)<=0:raise ValueError("Invalid smoke spectrum "+label)
        dump(a.out/("smoke_"+label+".json"),{"parameters":pp,"info":ii,"n_points":len(ww)})
    for i,r in enumerate(plan):
        tag=f"cigale_{i:05d}";p=root/(tag+".npz");j=p.with_suffix(".json")
        eligible=zgrid[ages>=r["age"]]
        def run():
            try:
                if p.exists() and j.exists():
                    m=readj(j)
                    if m["sha256"]!=sha(p) or m["model"]!=r:raise ValueError("Rest spectrum checkpoint mismatch")
                    with np.load(p,allow_pickle=False) as s:w,f=s["wavelength_um"],s["fnu_W_Hz"]
                else:
                    if p.exists() or j.exists():raise ValueError("Incomplete rest spectrum")
                    w,L,f,params,info=galaxy_sed(r)
                    npz(p,wavelength_um=w,luminosity_W_nm=L,fnu_W_Hz=f)
                    dump(j,{"sha256":sha(p),"model":r,"parameters":params,"info":info})
                m=readj(j);f=f/max(f);rows=[]
                for z in eligible:
                    q=dict(model_id=tag,family="CIGALE_BC03",source_class="Galaxy",path=str(p),redshift=float(z),**r)
                    try:q.update(bands(w,f,fil,float(z),igm),status="OK")
                    except Exception as e:q.update(status="ERROR",reason=str(e)[:200])
                    rows.append(q)
                return pd.DataFrame(rows)
            except Exception as e:
                return pd.DataFrame([dict(model_id=tag,status="MODEL_ERROR",reason=type(e).__name__+": "+str(e)[:300],**r)])
        if len(eligible):
            t=checkpoint(parts/(tag+".csv.gz"),r,run)
            counts.append(dict(model_id=tag,population=r["population"],planned_redshifts=len(eligible),valid=int(t.status.eq("OK").sum()),failed=int(t.status.ne("OK").sum()),reason="; ".join(t.loc[t.status.ne("OK"),"reason"].dropna().astype(str).unique()[:3]) if "reason" in t else ""))
        if i%10==0 or i+1==len(plan):
            csv(a.out/"cigale_model_counts.csv",pd.DataFrame(counts));say("CIGALE",i+1,len(plan))
            report(a,{"stage":"SED04c","mode":a.mode,"status":"RUNNING","processed_rest_models":len(counts),"planned_rest_models":len(plan)})
    t=pd.DataFrame(counts);csv(a.out/"cigale_model_counts.csv",t)
    return {"planned_rest_models":len(plan),"processed_rest_models":len(t),"valid_grid_rows":int(t.valid.sum()),"failed_rows":int(t.failed.sum()),"planned_grid_rows":int(t.planned_redshifts.sum()),"complete":bool(t.valid.sum()==t.planned_redshifts.sum() and not t.failed.sum())}
def votable(p):
    from astropy.io.votable import parse
    v=parse(p,verify="warn");t=v.get_first_table()
    return t.to_table(use_names_over_ids=True),list(t.fields)
def find_field(fields,kind):
    def desc(f):return " ".join(str(getattr(f,k,"") or "") for k in ("name","ID","ucd","utype")).lower()
    if kind=="url":match=[i for i,f in enumerate(fields) if "access.reference" in desc(f) or "meta.ref.url" in desc(f) or str(f.name).lower() in ("access_url","accessreference","url")]
    elif kind=="wave":match=[i for i,f in enumerate(fields) if "em.wl" in desc(f) or "spectralaxis" in desc(f) or str(f.name).lower() in ("wavelength","wave","lambda")]
    else:match=[i for i,f in enumerate(fields) if "phot.flux" in desc(f) or "fluxaxis" in desc(f) or str(f.name).lower() in ("flux","flux_density")]
    if len(match)!=1:raise ValueError("Ambiguous "+kind+" field: "+str([desc(f) for f in fields]))
    return match[0]
def morley(a,fil,meta):
    import bd_sed02_assets as assets
    from astropy import units as u
    from urllib.parse import urlsplit
    root=a.assets/"Morley2012_SVO";root.mkdir(exist_ok=True)
    ledger=[];p=root/"grid_index.xml"
    receipt=readj(p.with_name(p.name+".source.json"))
    if receipt.get("url")!=SVO or receipt.get("sha256")!=sha(p):raise ValueError("Cached SVO index provenance mismatch")
    t,fields=votable(p);j=find_field(fields,"url")
    if not 20<=len(t)<=500:raise ValueError("Unexpected SVO grid size "+str(len(t)))
    rows=[];seen=set()
    for i,r in enumerate(t):
        url=str(r[j]);host=urlsplit(url).hostname or ""
        if not host.endswith("cab.inta-csic.es"):raise ValueError("Unexpected spectrum URL host "+host)
        if url in seen:raise ValueError("Duplicate spectrum URL")
        seen.add(url)
        row={"model_id":f"morley12_{i:04d}","url":url,**{str(t.colnames[k]):str(r[k]) for k in range(len(fields)) if k!=j}}
        rows.append(row)
    csv(a.out/"morley_index.csv",pd.DataFrame(rows))
    provenance(a,{"index_sha":sha(p),"filter_sha":{k:v["sha256"] for k,v in meta.items()}})
    parts=a.out/"parts";parts.mkdir(exist_ok=True)
    spectra=a.out/"spectra";spectra.mkdir(exist_ok=True);results=[]
    for r in rows:
        tag=r["model_id"]
        def run():
            try:
                p=root/(tag+".xml")
                receipt=p.with_name(p.name+".source.json")
                if not p.is_file() or not receipt.is_file():raise ValueError("Cached SVO asset or receipt missing; no redownload")
                m=readj(receipt)
                if m.get("url")!=r["url"] or m.get("sha256")!=sha(p):raise ValueError("Cached SVO asset provenance mismatch")
                tab,f=votable(p);iw=find_field(f,"wave");iy=find_field(f,"flux")
                wu,fu=f[iw].unit,f[iy].unit
                # SVO legacy uppercase labels are not valid VOUnit grammar.
                # Map only the explicitly reported wavelength and flux units.
                def declared(field,kind):
                    raw=str(field.unit or "").strip()
                    key=raw.upper().replace(" ","")
                    aliases={"ANGSTROM":u.AA,"ERG/CM2/S/A":u.erg/u.cm**2/u.s/u.AA}
                    if key in aliases:return aliases[key],raw
                    if not raw:raise ValueError("Spectrum lacks declared "+kind+" unit")
                    return u.Unit(raw),raw
                W,wu=declared(f[iw],"wavelength");Funit,fu=declared(f[iy],"flux")
                w=(np.asarray(tab[tab.colnames[iw]],float)*W).to_value(u.um)
                F=np.asarray(tab[tab.colnames[iy]],float)*Funit
                y=F.to_value(u.erg/u.s/u.cm**2/u.Hz,equivalencies=u.spectral_density(w*u.um))
                order=np.argsort(w);w,y=w[order],y[order]
                if not np.isfinite(w+y).all() or (w<=0).any() or (np.diff(w)<=0).any() or (y<0).any() or max(y)<=0:raise ValueError("Invalid spectrum")
                q=spectra/(tag+".npz");npz(q,wavelength_um=w,flux_nu_cgs=y)
                return pd.DataFrame([dict(**r,family="Morley2012",source_class="BD_atmosphere",path=str(q),spectrum_sha=sha(q),original_wavelength_unit=str(wu),original_flux_unit=str(fu),status="OK",**bands(w,y/max(y),fil))])
            except Exception as e:return pd.DataFrame([dict(**r,status="ERROR",reason=type(e).__name__+": "+str(e)[:300])])
        q=checkpoint(parts/(tag+".csv"),r,run);results.append(q)
        if len(results)==1 and not q.status.eq("OK").all():
            csv(a.out/"morley_grid.csv",q);raise ValueError("First cached spectrum failed: "+str(q.reason.iloc[0]))
        if len(results)%10==0:
            say("MORLEY",len(results),len(rows));csv(a.out/"morley_grid.csv",pd.concat(results,ignore_index=True));report(a,{"stage":"SED04c","mode":a.mode,"status":"RUNNING","processed":len(results),"planned":len(rows)})
    g=pd.concat(results,ignore_index=True);csv(a.out/"morley_grid.csv",g)
    return {"indexed":len(rows),"valid":int(g.status.eq("OK").sum()),"failed":int(g.status.ne("OK").sum()),"complete":bool(g.status.eq("OK").all())}

# Native CAL aperture photometry. No recentering on noise in the measured image.
def aperture(im,err,dq,x,y,r,scale):
    # exact-ish fractional pixel area with 5x5 subpixels
    n=int(np.ceil(1.05/scale))+2;ix=int(round(x));iy=int(round(y))
    if ix-n<0 or iy-n<0 or ix+n>=im.shape[1] or iy+n>=im.shape[0]:raise ValueError("EDGE")
    sl=np.s_[iy-n:iy+n+1,ix-n:ix+n+1];s=im[sl];e=err[sl];d=dq[sl]
    Y,X=np.indices(s.shape,dtype=float);X+=ix-n-x;Y+=iy-n-y
    rad=np.hypot(X,Y)*scale;w=np.zeros_like(s,dtype=float)
    for dx in (-.4,-.2,0.,.2,.4):
        for dy in (-.4,-.2,0.,.2,.4):w+=((X+dx)**2+(Y+dy)**2<=(r/scale)**2)/25.
    good=np.isfinite(s)&np.isfinite(e)&(e>0)&(d==0)
    if not good[w>0].all():raise ValueError("DQ_OR_INVALID_APERTURE")
    sky=good&(rad>=.70)&(rad<=1.0)
    vals=s[sky]
    if len(vals)<30:raise ValueError("INSUFFICIENT_BACKGROUND")
    for _ in range(3):
        med=np.median(vals);sig=1.4826*np.median(abs(vals-med))
        if sig<=0:break
        vals=vals[abs(vals-med)<=3*sig]
    if len(vals)<30:raise ValueError("INSUFFICIENT_CLIPPED_BACKGROUND")
    b=np.median(vals);mask=w>0
    flux=float(np.sum(w[mask]*(s[mask]-b)))
    er=float(np.sqrt(np.sum((w[mask]*e[mask])**2)+w.sum()**2*(1.253*np.std(vals)/np.sqrt(len(vals)))**2))
    return flux,er,float(b),float(w.sum())
def position(scale,x,y,others,current,mjd,band,motion,wcs,ox,oy):
    # Inputs are independent high-S/N raw WCS centroids in other exposures.
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    ref=SkyCoord(float(current[0])*u.deg,float(current[1])*u.deg)
    pool=[]
    for name,b,t,ra,dec in others:
        dt=(mjd-t)/365.25
        if abs(mjd-t)<=1:offset=dt if motion is not None else 0.;method="independent_same_visit"
        elif motion is not None and abs(dt)<=3 and b==band:offset=dt;method="same_filter_PM_prediction"
        else:continue
        c=SkyCoord(ra*u.deg,dec*u.deg)
        if offset:c=c.spherical_offsets_by(motion[0]*offset*u.mas,motion[1]*offset*u.mas)
        e,n=ref.spherical_offsets_to(c)
        pool.append((e.arcsec,n.arcsec,b==band,method))
    if pool:
        same=[p for p in pool if p[2]]
        q=same or pool
        pos=np.array([p[:2] for p in q]);med=np.median(pos,axis=0)
        scatter=float(np.max(np.linalg.norm(pos-med,axis=1)))
        c=ref.spherical_offsets_by(med[0]*u.arcsec,med[1]*u.arcsec)
        xx,yy=wcs.invert(c.ra.deg,c.dec.deg)
        return float(xx)-ox,float(yy)-oy,len(q),scatter,"+".join(sorted({p[3] for p in q})),bool(same)
    return x,y,0,np.nan,"catalog_seed_only",False
def read_header(row,a):
    from astropy.io import fits
    from pm86.archive import _open_remote_cal
    p=a.out/"headers"/(row["filename"]+".json")
    if p.exists():return readj(p)
    source=str(row["source"]);local=Path(source)
    if local.is_file():ctx=fits.open(local,memmap=True,lazy_load_hdus=True)
    elif source.startswith("mast:JWST/product/"):ctx=_open_remote_cal(source)
    else:raise ValueError("Missing original CAL source")
    with ctx as h:
        s=h["SCI"].header;primary=h[0].header
        area=float(s.get("PIXAR_SR",primary.get("PIXAR_SR",np.nan)))
        unit=str(s.get("BUNIT","")).strip().lower().replace(" ","")
        if not np.isfinite(area) or area<=0 or unit!="mjy/sr":raise ValueError("Invalid CAL photometric calibration")
        rec=dict(pixar_sr=area,unit=unit,source=source,filter=str(primary.get("FILTER","")),detector=str(primary.get("DETECTOR","")),pupil=str(primary.get("PUPIL","")),expstart=float(primary.get("EXPSTART",np.nan)),expend=float(primary.get("EXPEND",np.nan)))
    dump(p,rec);return rec
def cal(a):
    import asdf
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    from scipy.ndimage import gaussian_filter
    sys.path.insert(0,str(a.bd/"pm86_upstream/src"))
    roots=[a.results/"pm212_measurements_v1",a.results/"pm212_followup_v1"]
    verify(roots[1]/"acquisition_audit.csv",CAL_SHA)
    targets=selected(a);target=targets.set_index("candidate_id")
    audit=pd.read_csv(roots[1]/"acquisition_audit.csv")
    q=audit[audit.status.eq("CACHED") & ~audit["filter"].isin(OLD)].copy()
    if q.candidate_id.nunique()!=140:raise ValueError("Reviewed extra CAL inventory changed")
    # Include cached original-band images for aperture cross-calibration.
    receipts={}
    for root in roots:
        for rpath in sorted((root/"patches").glob("*/receipt.json")):
            for r in readj(rpath):
                if r["status"]!="CACHED":continue
                key=(int(r["candidate_id"]),r["filename"])
                if key[0] not in target.index:continue
                p=rpath.parent/(str(key[0])+".npz")
                if p.is_file() and (rpath.parent/"gwcs.asdf").is_file():receipts[key]=(r,p)
    expected={(int(r.candidate_id),r.filename) for r in q.itertuples()}
    plan=[k for k in sorted(receipts) if k in expected or receipts[k][0]["filter"] in OLD]
    missing=sorted(expected-set(receipts))
    csv(a.out/"missing_cached_receipts.csv",pd.DataFrame(missing,columns=["candidate_id","filename"]))
    pmfile=a.results/"pm212_joint_all_v1/PM212_joint_all.csv";pm=pd.read_csv(pmfile).set_index("candidate_id")
    if len(pm)!=212 or set(pm.index)!=set(target.index):raise ValueError("PM membership mismatch")
    prov=provenance(a,{"selected_sha":SEL_SHA,"acquisition_sha":CAL_SHA,"pm_sha":sha(pmfile),"receipt_keys_sha":hashlib.sha256(repr(plan).encode()).hexdigest(),"apertures_arcsec":[.25,.40],"background_annulus_arcsec":[.70,1.0]})
    for n in ("headers","parts"):(a.out/n).mkdir(exist_ok=True)
    rows=[]
    # Read previously measured native-pixel centroids; no new PM fit.
    for cid,keys0 in itertools.groupby(plan,key=lambda k:k[0]):
        keys=list(keys0);mrows=[]
        for root in roots:
            for d in (root/"candidates"/str(cid),root/"candidates"/f"candidate_{cid}"):
                p=d/"exposure_measurements.csv"
                if p.is_file():mrows.append(pd.read_csv(p))
        independent=[]
        if mrows:
            m=pd.concat(mrows,ignore_index=True).drop_duplicates("filename",keep="last")
            for r in m.to_dict("records"):
                try:
                    name=r["filename"];key=(cid,name)
                    if key not in receipts:continue
                    s=float(r.get("astrometric_snr",np.nan))
                    if not np.isfinite(s):s=float(r.get("clean_snr_err",np.nan))
                    x,y=float(r["x_2dg"]),float(r["y_2dg"])
                    if not np.isfinite([s,x,y]).all() or s<5 or int(r["dq_center"])&23:continue
                    rec,p=receipts[key]
                    with np.load(p,allow_pickle=False) as z:
                        ox,oy=float(z["x0"]),float(z["y0"])
                        if not (0<=x<z["sci"].shape[1] and 0<=y<z["sci"].shape[0]):continue
                        tt=float(z["mjd"])
                    with asdf.open(p.parent/"gwcs.asdf",lazy_load=False) as af:ra,dec=af.tree["wcs"](x+ox,y+oy)
                    if np.isfinite([ra,dec]).all():independent.append((name,rec["filter"],tt,float(ra),float(dec)))
                except (KeyError,ValueError,TypeError,OSError):continue
        pr=pm.loc[cid];motion=None
        if str(pr.get("grade"))=="strict" and str(pr.get("fit_type","")).startswith("same_filter:") and float(pr.get("z20",0))>=3:
            motion=(float(pr.mu_e20),float(pr.mu_n20))
            if not np.isfinite(motion).all():motion=None
        for key in keys:
            rec,p=receipts[key];name=key[1]
            ident={"candidate_id":cid,"filename":name,"band":rec["filter"],"mjd":float(rec["mjd"])}
            def run():
                try:
                    hdr=read_header(rec,a)
                    with np.load(p,allow_pickle=False) as z:
                        im=np.asarray(z["sci"],float);err=np.asarray(z["err"],float);dq=np.asarray(z["dq"],np.uint32)
                        ox,oy=float(z["x0"]),float(z["y0"]);x=float(z["x_full"])-ox;y=float(z["y_full"])-oy
                        if str(z["bunit"]).strip().lower().replace(" ","")!=hdr["unit"] or str(z["filter"])!=rec["filter"] or hdr["filter"]!=rec["filter"]:raise ValueError("Header/stamp unit or filter mismatch")
                        if not hdr["expstart"]<=float(z["mjd"])<=hdr["expend"]:raise ValueError("Header/stamp epoch mismatch")
                    if im.shape!=err.shape or im.shape!=dq.shape:raise ValueError("Invalid stamp shape")
                    with asdf.open(p.parent/"gwcs.asdf",lazy_load=False) as af:
                        wcs=af.tree["wcs"];r0,d0=wcs(x+ox,y+oy);r1,d1=wcs(x+ox+1,y+oy)
                        scale=SkyCoord(r0*u.deg,d0*u.deg).separation(SkyCoord(r1*u.deg,d1*u.deg)).arcsec
                        x,y,n,scatter,method,same=position(scale,x,y,[v for v in independent if v[0]!=name],(float(target.loc[cid,"RA"]),float(target.loc[cid,"Dec"])),ident["mjd"],ident["band"],motion,wcs,ox,oy)
                    if not .02<scale<.08:raise ValueError("Unexpected local pixel scale")
                    factor=hdr["pixar_sr"]*1e15
                    out=[]
                    for radius in (.25,.40):
                        val,formal,bkg,area=aperture(im,err,dq,x,y,radius,scale)
                        # Local blank-aperture scatter: no target measurement used for placement.
                        rng=np.random.default_rng(int(hashlib.sha256((name+str(cid)+str(radius)).encode()).hexdigest()[:8],16))
                        blank=[];smooth=gaussian_filter(np.where(np.isfinite(im),im,0.),1.0)
                        center=float(np.median(smooth));noise=1.4826*float(np.median(abs(smooth-center)))
                        bright=smooth>center+5*max(noise,1e-20)
                        margin=int(np.ceil(1.05/scale))+3
                        for _ in range(300):
                            if min(im.shape)<=2*margin:break
                            xx=rng.uniform(margin,im.shape[1]-margin);yy=rng.uniform(margin,im.shape[0]-margin)
                            if np.hypot(xx-x,yy-y)*scale<1.4:continue
                            rr=int(np.ceil(radius/scale))+1;ix,iy=round(xx),round(yy)
                            if bright[iy-rr:iy+rr+1,ix-rr:ix+rr+1].any():continue
                            try:bb=aperture(im,err,dq,xx,yy,radius,scale)[0]
                            except ValueError:continue
                            blank.append(bb)
                            if len(blank)>=50:break
                        bs=1.4826*np.median(abs(np.array(blank)-np.median(blank))) if len(blank)>=20 else np.nan
                        sig=max(formal,bs) if np.isfinite(bs) else formal
                        status="APERTURE_QC_REVIEW" if n>=2 and scatter<=.10 and len(blank)>=20 else "POSITION_OR_NOISE_REVIEW"
                        # Not total flux: no resampled-image aperture correction is
                        # transferred to native CAL. Keep signed fluxes, no S/N cut.
                        out.append(dict(**ident,aperture_arcsec=radius,aperture_flux_njy=val*factor,aperture_error_njy=sig*factor,formal_error_njy=formal*factor,blank_sigma_njy=bs*factor,n_blank=len(blank),pixel_area_sr=hdr["pixar_sr"],local_scale_arcsec=scale,x=x,y=y,n_independent_positions=n,position_scatter_arcsec=scatter,position_method=method,same_filter_position=same,status=status,approved_for_fit=False,background_MJy_sr=bkg,aperture_area_pixels=area))
                    return pd.DataFrame(out)
                except Exception as e:return pd.DataFrame([dict(**ident,status="ERROR",reason=type(e).__name__+": "+str(e)[:300],approved_for_fit=False)])
            tag=f"{cid}_{name.removesuffix('_cal.fits')}"
            t=checkpoint(a.out/"parts"/(tag+".csv"),{"stamp_sha":sha(p),"wcs_sha":sha(p.parent/"gwcs.asdf"),"input":ident,"positions":independent,"motion":list(motion) if motion else None},run)
            rows.append(t)
        say("CAL candidate",cid,"exposures",len(keys))
        # Private review checkpoint; never written to the public repository.
        if len(rows)%25==0:csv(a.out/"cal_aperture_measurements.csv",pd.concat(rows,ignore_index=True))
    if not rows:raise ValueError("No readable cached exposures")
    t=pd.concat(rows,ignore_index=True);csv(a.out/"cal_aperture_measurements.csv",t)
    e=t[~t.band.isin(OLD)]
    ok=e[e.status.eq("APERTURE_QC_REVIEW")]
    csv(a.out/"cal_band_coverage.csv",e.groupby(["band","status"],as_index=False).candidate_id.nunique().rename(columns={"candidate_id":"n_candidates"}))
    # Separate coverage/missing from low SNR and preserve all 212.
    counts=ok.groupby("candidate_id").band.nunique().reindex(target.index,fill_value=0)
    csv(a.out/"cal_candidate_coverage_212.csv",counts.rename("n_extra_bands_aperture_qc").reset_index())
    return {"cached_extra_links":len(expected),"missing_extra_links":len(missing),"measured_rows":len(t),"extra_sources_with_aperture_qc":int(ok.candidate_id.nunique()),"extra_source_band_pairs_with_aperture_qc":int(len(ok[["candidate_id","band"]].drop_duplicates())),"total_fluxes_approved":0,"complete":False,"note":"Native aperture fluxes only. PSF/EE calibration, blending and cross-visit combination remain before likelihood approval."}
def cal_audit(a):
    prior=a.results/"sed04c_cal_v1"/"cal_aperture_measurements.csv"
    t=pd.read_csv(prior)
    e=t[~t.band.isin(OLD)].copy()
    e["reason"]=e.get("reason",pd.Series("",index=e.index)).fillna("")
    e["reason_type"]=e.reason.str.split(":").str[0].str.slice(0,100)
    csv(a.out/"cal_status_by_band.csv",e.groupby(["band","status"],dropna=False).agg(rows=("candidate_id","size"),sources=("candidate_id","nunique")).reset_index())
    csv(a.out/"cal_error_reasons.csv",e[e.status.eq("ERROR")].groupby(["band","reason_type","reason"],dropna=False).size().rename("rows").reset_index())
    measured=e[e.status.ne("ERROR")].copy()
    stats=[]
    for b,g in measured.groupby("band"):
        for col in ("n_independent_positions","position_scatter_arcsec","n_blank","same_filter_position","aperture_flux_njy","aperture_error_njy"):
            if col not in g:continue
            v=pd.to_numeric(g[col],errors="coerce").dropna().astype("float64")
            if len(v):stats.append({"band":b,"quantity":col,"n":len(v),"p10":v.quantile(.1),"median":v.median(),"p90":v.quantile(.9)})
    csv(a.out/"cal_measured_diagnostics.csv",pd.DataFrame(stats))
    # Report individual QC gates and their overlap, without changing thresholds.
    gates=[]
    for b,g in measured.groupby("band"):
        npos=pd.to_numeric(g["n_independent_positions"],errors="coerce")
        scatter=pd.to_numeric(g["position_scatter_arcsec"],errors="coerce")
        nblank=pd.to_numeric(g["n_blank"],errors="coerce")
        p=npos.ge(2);s=scatter.le(.10);q=nblank.ge(20)
        gates.append(dict(band=b,rows=len(g),pass_position_count=int(p.sum()),pass_position_scatter=int(s.sum()),pass_blank_count=int(q.sum()),pass_all=int((p&s&q).sum()),reported_qc_rows=int(g.status.eq("APERTURE_QC_REVIEW").sum())))
    csv(a.out/"cal_qc_gate_counts.csv",pd.DataFrame(gates))
    reasons=e[e.status.eq("ERROR")].reason.value_counts()
    say("EXTRA CAL STATUS",e.status.value_counts().to_dict())
    say("ERROR REASONS",reasons.head(20).to_dict())
    if len(measured):
        for col in ("n_independent_positions","n_blank","position_method"):
            if col in measured:say(col,measured[col].value_counts(dropna=False).head(20).to_dict())
    provenance(a,{"prior_cal_sha":sha(prior)})
    return {"extra_rows":len(e),"nonerror_rows":len(measured),"status_counts":e.status.value_counts().to_dict(),"complete":True,"note":"Read-only diagnosis; no new or approved CAL fluxes."}
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--bd",type=Path,required=True);p.add_argument("--assets",type=Path,required=True);p.add_argument("--mode",choices=["cigale","cal_audit"],required=True)
    a=p.parse_args();a.results=a.bd/"results";a.out=a.results/("sed04c_"+a.mode+"_v3");a.out.mkdir(parents=True,exist_ok=True)
    info={"stage":"SED04c_repair_v3","mode":a.mode,"status":"RUNNING"}
    report(a,info)
    say("START",a.mode)
    try:
        if a.mode=="cal_audit":r=cal_audit(a)
        else:
            f,m=filters(a);r=cigale(a,f,m) if a.mode=="cigale" else morley(a,f,m)
        info.update(result=r,status="COMPLETE" if r["complete"] else "COMPLETE_WITH_REVIEW")
    except Exception as e:
        info.update(status="FAILED",error=type(e).__name__+": "+str(e));(a.out/"error.txt").write_text(traceback.format_exc(),encoding="utf-8");traceback.print_exc()
    finally:report(a,info);say(json.dumps(info,indent=2))
    if info["status"]=="FAILED":raise SystemExit(1)
if __name__=="__main__":main()
