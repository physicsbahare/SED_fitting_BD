#!/usr/bin/env python3
"""SED06e: bounded streaming HST image cutouts; absolute-flux scale pilot.
No new classification, no modification of original data, no survey completeness.
"""
import argparse,gzip,json,math,traceback,zipfile,tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales
from astropy.constants import R_jup,pc,c,sigma_sb
import bd_sed04c_repair_v3 as u
import bd_sed06c_validation_v2 as v
import bd_sed03a_grid as base
import bd_sed06a_evidence as ev
H={
"image_inventory.csv":"262171587b81e9135cf03630e60aa3383987f02502eaf2b1b03f77c8cba80287",
"priority_image_review.csv":"e3ebafedd60fda1eaad5e20e777e0fc417867387b2e0d75ab2a39e0258e0994c",
"teff_all_scenarios.csv":"198b800b25c26bed4f1cbf2d1cc19a2c002bf8a44194520cef531e9af52ea0c6",
"atmosphere_best_by_family.csv":"041614d878fd5169b3e966f67f2fdc4be7f55991ca93b9e4f7ea1e10d59fe4ea",
"candidate_physical_review_212.csv":"ace504589e16fe922be699a0aa79f2f503d32e22f773529b3d8e4bd9d93411de",
"photometric_residuals.csv":"59dd57dd6a20247db017ab418483e8dde0ddbb9721482929bbb9fc32b5d20451",
"scenario_aliases.csv":"7824ccfea3c92193a2b3568138da82bcf9d90d09ef1e92ead0a0f141dceb1555"}
def say(*x):print(*x,flush=True)
def read(p):
    u.verify(p,H[p.name]);return pd.read_csv(p)
def report(a,info):
    u.dump(a.out/"summary.json",info)
    dest=a.out/f"review_sed06e_{a.mode}.zip";tmp=dest.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
        for p in sorted(a.out.iterdir()):
            if p.is_file() and p.suffix in (".csv",".json",".txt",".pdf") and p.name!="run.log":
                z.write(p,p.name)
    tmp.replace(dest)
def image_header(f):
    # Standard uncompressed FITS image HDU inside a gzip stream. No full
    # image arrays or temporary decompressed mosaics are ever created.
    for i in range(6):
        h=fits.Header.fromfile(f,sep="",endcard=True,padding=True)
        na=int(h.get("NAXIS",0));bp=int(h["BITPIX"])
        if h.get("ZIMAGE",False):raise ValueError("Tile-compressed HDU unsupported")
        dims=[int(h[f"NAXIS{j+1}"]) for j in range(na)]
        if any(d<0 for d in dims) or bp not in (8,16,32,64,-32,-64):raise ValueError("Invalid FITS structure")
        n=(math.prod(dims) if na else 0)
        pcount=int(h.get("PCOUNT",0));gcount=int(h.get("GCOUNT",1))
        if na==2 and n>0 and pcount==0 and gcount==1 and (i==0 or h.get("XTENSION","").strip()=="IMAGE"):
            w=WCS(h).celestial
            if w.has_celestial:return h,f.tell(),w
        size=(n+pcount)*gcount*abs(bp)//8
        if size>0:raise ValueError("Nonempty preceding HDU; streaming layout not supported")
    raise ValueError("No supported science image HDU")
def stream_windows(f,h,offset,windows):
    nx=int(h["NAXIS1"]);ny=int(h["NAXIS2"]);bp=int(h["BITPIX"])
    dt=np.dtype({8:"u1",16:">i2",32:">i4",64:">i8",-32:">f4",-64:">f8"}[bp])
    if nx>1000000:raise ValueError("Unexpectedly wide image")
    out={};requests={}
    for key,x0,x1,y0,y1 in windows:
        if not (0<=x0<x1<=nx and 0<=y0<y1<=ny):raise ValueError("Window out of bounds")
        out[key]=np.empty((y1-y0,x1-x0),float)
        for y in range(y0,y1):requests.setdefault(y,[]).append((key,x0,x1,y-y0))
    for j,y in enumerate(sorted(requests)):
        pos=offset+y*nx*dt.itemsize
        if pos<f.tell():raise ValueError("Unexpected backward seek")
        f.seek(pos)
        raw=f.read(nx*dt.itemsize)
        if len(raw)!=nx*dt.itemsize:raise EOFError("Truncated image row")
        row=np.frombuffer(raw,dtype=dt)
        for key,x0,x1,yy in requests[y]:
            r=row[x0:x1];v=r.astype(float)
            if bp>0 and "BLANK" in h:v[r==h["BLANK"]]=np.nan
            out[key][yy]=v*float(h.get("BSCALE",1))+float(h.get("BZERO",0))
    return out
def selftest():
    with tempfile.TemporaryDirectory() as root:
        p=Path(root)/"test.fits";gz=Path(root)/"test.fits.gz"
        x=np.arange(120,dtype=np.int16).reshape(10,12)
        w=WCS(naxis=2);w.wcs.crpix=[6.,5.];w.wcs.cdelt=[-.001,.001];w.wcs.crval=[150.,2.];w.wcs.ctype=["RA---TAN","DEC--TAN"]
        fits.PrimaryHDU(x,header=w.to_header()).writeto(p)
        with gzip.open(gz,"wb") as f:f.write(p.read_bytes())
        with gzip.open(gz,"rb") as f:
            h,offset,_=image_header(f)
            out=stream_windows(f,h,offset,[("a",1,4,2,5),("b",3,8,3,7)])
            assert np.array_equal(out["a"],x[2:5,1:4]) and np.array_equal(out["b"],x[3:7,3:8])
    assert np.isclose(surface_njy(np.array([1.]),np.array([1.]))[0],1e29/c.value)
    say("PASS: streamed FITS windows and surface-flux unit conversion")
def images(a):
    from matplotlib.backends.backend_pdf import PdfPages
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    r=a.results
    inv=read(r/"sed06d_flag_sensitivity_v1/image_inventory.csv")
    t=read(r/"sed06c_validation_v2/priority_image_review.csv")
    if len(t)!=26 or t.candidate_id.nunique()!=26:raise ValueError("Unexpected priority sample")
    # Prefer the actual local COSMOS full-depth 60mas tiles. Do not touch
    # alltiles or 30mas copies; no disk duplication and no outside downloads.
    sel=inv[inv.path.str.contains("/HST_F814W_v0.5.2026jul/tiles/",regex=False)&inv.path.str.contains("_60mas_",regex=False)&inv.path.str.endswith(".fits.gz")].sort_values("path")
    if sel.empty:raise ValueError("No 60mas tile paths from previous inventory")
    records=[];tiles=[];found=set()
    cache=a.out/"cutouts";cache.mkdir(exist_ok=True)
    for i,rr in enumerate(sel.itertuples(index=False),1):
        p=Path(rr.path);receipt=cache/(p.name+".json")
        try:
            st=p.stat()
            if st.st_size!=int(rr.bytes):raise ValueError("Input size changed")
            ident={"path":str(p),"size":st.st_size,"mtime_ns":st.st_mtime_ns,"targets_sha":H["priority_image_review.csv"],"code_sha":u.sha(Path(__file__))}
            if receipt.exists():
                rec=u.readj(receipt)
                if rec["identity"]!=ident:raise ValueError("Checkpoint provenance changed")
                for row in rec["rows"]:u.verify(Path(row["cutout_path"]),row["cutout_sha"])
                rows=rec["rows"]
            else:
                rows=[]
                with gzip.open(p,"rb") as f:
                    h,offset,w=image_header(f)
                    sc=float(np.sqrt(np.prod(proj_plane_pixel_scales(w)))*3600)
                    if not .045<sc<.075:raise ValueError("Expected 60mas science tile")
                    xx,yy=w.world_to_pixel_values(t.RA.to_numpy(float),t.Dec.to_numpy(float))
                    n=int(np.ceil(4/sc));windows=[];centers={}
                    for cid,x,y in zip(t.candidate_id,xx,yy):
                        if not np.isfinite(x+y):continue
                        ix=int(round(x));iy=int(round(y))
                        if ix-n<0 or iy-n<0 or ix+n>=h["NAXIS1"] or iy+n>=h["NAXIS2"]:continue
                        key=int(cid);windows.append((key,ix-n,ix+n+1,iy-n,iy+n+1));centers[key]=(x-ix+n,y-iy+n)
                    say("HST TILE",i,len(sel),"matching targets",len(windows),p.name)
                    if windows:
                        out=stream_windows(f,h,offset,windows)
                        for cid,im in out.items():
                            dest=cache/f"{cid}_{p.name}.npz"
                            tmp=dest.with_suffix(".tmp.npz")
                            np.savez_compressed(tmp,image=im);tmp.replace(dest)
                            finite=np.isfinite(im);usable=bool(finite.sum()>=10 and np.count_nonzero(im[finite])>0)
                            rows.append(dict(candidate_id=cid,path=str(p),cutout_path=str(dest),cutout_sha=u.sha(dest),scale_arcsec=sc,
                               x=float(centers[cid][0]),y=float(centers[cid][1]),finite_pixels=int(finite.sum()),has_nonzero_image=usable,
                               bunit=str(h.get("BUNIT","")),filter=str(h.get("FILTER","")),date_obs=str(h.get("DATE-OBS","")),status="CUTOUT_REVIEW" if usable else "EMPTY_OR_INVALID"))
                u.dump(receipt,{"identity":ident,"rows":rows})
            records.extend(rows)
            tiles.append(dict(path=str(p),status="READ",n_cutouts=len(rows)))
        except Exception as e:tiles.append(dict(path=str(p),status="ERROR",reason=type(e).__name__+": "+str(e)))
        u.csv(a.out/"hst_tile_status.csv",pd.DataFrame(tiles))
        u.dump(a.out/"progress.json",{"tiles_done":i,"tiles_total":len(sel)})
    cols=["candidate_id","path","cutout_path","cutout_sha","scale_arcsec","x","y","finite_pixels","has_nonzero_image","bunit","filter","date_obs","status"]
    q=pd.DataFrame(records,columns=cols);u.csv(a.out/"hst_cutout_manifest.csv",q)
    if len(q):
        with PdfPages(a.out/"HST_priority_cutouts.pdf") as pdf:
            for cid,g in q[q.status.eq("CUTOUT_REVIEW")].groupby("candidate_id"):
                rows=list(g.itertuples(index=False));fig,axs=plt.subplots(1,len(rows),figsize=(4.2*len(rows),4.7),squeeze=False)
                for ax,row in zip(axs.flat,rows):
                    u.verify(Path(row.cutout_path),row.cutout_sha)
                    with np.load(row.cutout_path,allow_pickle=False) as f:im=f["image"]
                    ok=im[np.isfinite(im)];med=float(np.median(ok));sig=max(1e-30,1.4826*float(np.median(abs(ok-med))))
                    if sig==1e-30:sig=max(1e-30,float(np.std(ok)))
                    ax.imshow(np.arcsinh((im-med)/sig),origin="lower",cmap="gray",vmin=-2,vmax=4)
                    for rad,col in [(.5,"cyan"),(1.5,"orange")]:ax.add_patch(Circle((row.x,row.y),rad/row.scale_arcsec,fill=False,color=col,lw=.8))
                    ax.set_title(Path(row.path).name.split("_tile_")[-1].split("_v")[0]);ax.set_xticks([]);ax.set_yticks([])
                fig.suptitle(f"ID {cid} | HST F814W, JWST position; circles 0.5 / 1.5 arcsec")
                pdf.savefig(fig,dpi=140);plt.close(fig)
    found=set(q.loc[q.status.eq("CUTOUT_REVIEW"),"candidate_id"])
    u.csv(a.out/"priority_coverage.csv",pd.DataFrame({"candidate_id":t.candidate_id,"HST_status":["CUTOUT_REVIEW" if cid in found else "NO_RENDERED_PRODUCT" for cid in t.candidate_id],"UltraVISTA_status":"NO_LOCAL_PRODUCT_IDENTIFIED_IN_SED06d"}))
    return {"priority_sources":26,"tiles_attempted":len(sel),"tiles_errors":sum(r["status"]=="ERROR" for r in tiles),"HST_sources_with_cutouts":len(found),"UltraVISTA_sources_with_cutouts":0,"note":"Visual review only; no confirmed coverage or source match; no downloads, no full decompression to disk."}
def surface_njy(w,fl):
    # Input F_lambda in W m^-2 micron^-1; lambda in microns.
    return fl*w*w*1e29/c.value
def physical_curve(row):
    fam=row.best_family
    if fam not in ("Flame_Skimmer","Elf_Owl","ATMO2020_CEQ","ATMO2020_NEQ_weak","ATMO2020_NEQ_strong"):
        raise NotImplementedError("Absolute convention not adopted for this family in pilot")
    w,f,kind,T,unit,meta=base.spec(fam,Path(row.path))
    w=np.asarray(w,float);f=np.asarray(f,float)
    if kind!="lambda" or not np.isclose(T,row.teff_K,rtol=0,atol=1e-6):raise ValueError("Unexpected spectrum metadata")
    if unit=="erg/cm2/s/cm":f=f*1e-7
    elif unit!="W/m2/um":raise ValueError("Unexpected surface flux units "+unit)
    order=np.argsort(w);w=w[order];f=f[order]
    if not np.isfinite(w+f).all() or np.any(np.diff(w)<=0) or np.any(w<=0) or f.max()<=0 or f.min() < -1e-8*f.max():raise ValueError("Invalid physical spectrum")
    f=np.maximum(f,0)
    frac=float(base.TRAP(f,w)/(sigma_sb.value*T**4))
    if not 0<frac<=1.2:raise ValueError("Unexpected integrated surface flux / sigma T^4: "+str(frac))
    return w,surface_njy(w,f),frac,unit
def means(w,f,F,bands):
    vals=[]
    for b in bands:
        fw,ft,den=F[b];lo=max(fw[0],w[0]);hi=min(fw[-1],w[-1])
        if hi<=lo:raise ValueError("No filter overlap "+b)
        filter_knots=fw[(fw>lo)&(fw<hi)]
        q=np.r_[lo,filter_knots,hi]
        if base.TRAP(np.interp(q,fw,ft)/q,q)/den<base.MIN_COVERAGE:raise ValueError("Incomplete coverage "+b)
        x=np.unique(np.r_[lo,w[(w>lo)&(w<hi)],filter_knots,hi])
        wt=np.interp(x,fw,ft)/x
        vals.append(float(base.TRAP(np.interp(x,w,f)*wt,x)/base.TRAP(wt,x)))
    return np.array(vals)
def scale(a):
    r=a.results;root=r/"sed06b_profiles_v2"
    t=read(root/"candidate_physical_review_212.csv")
    best=read(root/"teff_all_scenarios.csv")
    family=read(root/"atmosphere_best_by_family.csv")
    res=read(root/"photometric_residuals.csv")
    alias=read(root/"scenario_aliases.csv")
    ids=set(a.candidate_ids)
    if not ids or len(ids)!=6 or not ids.issubset(t.candidate_id):raise ValueError("Supply six distinct priority IDs")
    F,piv=v.load_filters(a)
    old=ev.jwst.read(r/"sed04d_fit_v1/input_grid_manifest.csv")
    # Only the baseline NIRCam fits and original four-band fits; if identical
    # use their existing alias. Retain every best-per-family row within 4.
    x=alias[alias.candidate_id.isin(ids)&alias.scenario.isin(["original_four",ev.BASE])]
    contexts=set(zip(x.candidate_id,x.computed_scenario))
    f=family[family.delta_chi2_global.le(4+1e-9)].copy()
    f=f[[ (cid,sc) in contexts for cid,sc in zip(f.candidate_id,f.scenario)]]
    if not len(f) or set(f.candidate_id)!=ids:raise ValueError("Missing family fits")
    cache={};raw={};records=[]
    for i,row in enumerate(f.itertuples(index=False),1):
        rec=dict(candidate_id=row.candidate_id,scenario=row.scenario,family=row.family,subfamily=row.subfamily,best_family=row.best_family,
            path=row.path,grid_row=int(row.grid_row),teff_K=row.teff_K,chi2=row.chi2,delta_chi2_global=row.delta_chi2_global,
            amplitude_njy=row.amplitude_njy,is_global_best=row.family=="ALL")
        try:
            if row.best_family not in ("Flame_Skimmer","Elf_Owl","ATMO2020_CEQ","ATMO2020_NEQ_weak","ATMO2020_NEQ_strong"):
                raise NotImplementedError("Pilot convention not adopted")
            key=(row.library,row.input_file)
            if key not in cache:
                m=old[(old.library==row.library)&(old.file==row.input_file)]
                if len(m)!=1:raise ValueError("Missing input manifest record")
                p=r/"sed04b_pm212_v1/parts"/row.input_file
                u.verify(p,m.sha256.iloc[0])
                cache[key]=pd.read_csv(p).set_index("grid_row",verify_integrity=True)
            gr=cache[key].loc[int(row.grid_row)]
            if gr.path!=row.path:raise ValueError("Original model path mismatch")
            st=Path(row.path).stat()
            if int(gr["bytes"])!=st.st_size or int(gr["mtime_ns"])!=st.st_mtime_ns:raise ValueError("Spectrum identity changed")
            if row.path not in raw:raw[row.path]=physical_curve(row)
            w,fn,frac,unit=raw[row.path]
            obs=res[(res.candidate_id==row.candidate_id)&(res.scenario==row.scenario)&res.source_class.eq("BD_atmosphere")]
            bands=obs.band.tolist()
            if len(bands)!=row.n_bands or len(set(bands))!=len(bands):raise ValueError("Observed bands mismatch")
            orig=means(w,fn,F,list(ev.OLD));norm=float(max(orig))
            if norm<=0:raise ValueError("No positive original band")
            if not np.allclose(orig/norm,gr[list(ev.OLD)].to_numpy(float),rtol=3e-5,atol=1e-9):raise ValueError("Original cached shape mismatch")
            m=means(w,fn,F,bands)/norm
            y=obs.observed_njy.to_numpy(float);s=obs.error_njy.to_numpy(float)
            den=float(np.sum((m/s)**2));amp=max(0.,float(np.sum(m*y/s**2))/den)
            chi=float(np.sum(((y-amp*m)/s)**2))
            if not np.isclose(amp,row.amplitude_njy,rtol=3e-5,atol=1e-6) or not np.isclose(chi,row.chi2,rtol=3e-5,atol=1e-5):raise ValueError("Physical shape/fit reconstruction mismatch")
            alpha=amp/norm
            if alpha<=0:raise ValueError("No finite positive scale")
            dist=R_jup.value/pc.value/np.sqrt(alpha)
            tr=t[t.candidate_id.eq(row.candidate_id)].iloc[0]
            grade=str(tr.get("pm_audit_class",""))
            mu=float(tr.get("pm_mu_total",np.nan))
            # Only robust relative movers receive a velocity-scale value.
            # Tentative/unconfirmed motions are not interpreted as velocities.
            vel=4.74047*mu/1000*dist if grade=="ROBUST_RELATIVE_MOTION" and np.isfinite(mu) else np.nan
            rec.update(status="SCALE_VERIFIED",surface_unit=unit,bolometric_fraction_on_native_grid=frac,
              surface_norm_njy=norm,R_over_d_squared=alpha,amplitude_formal_sigma_njy=1/np.sqrt(den),
              distance_pc_per_Rjup=dist,vtan_relative_kms_per_Rjup=vel,pm_audit_class=grade,
              pm_mu_total_masyr=mu,pm_mu_total20_masyr=float(tr.get("pm_mu_total20",np.nan)),
              source_bytes=st.st_size,source_mtime_ns=st.st_mtime_ns)
        except NotImplementedError as e:rec.update(status="FAMILY_CONVENTION_REVIEW",reason=str(e))
        except Exception as e:rec.update(status="ERROR_REVIEW",reason=type(e).__name__+": "+str(e))
        records.append(rec)
        say("ABSOLUTE SCALE",i,len(f),rec["status"])
        u.dump(a.out/"progress.json",{"completed":i,"planned":len(f)})
    q=pd.DataFrame(records);u.csv(a.out/"absolute_scale_family_pilot.csv",q)
    globalbest=q[q.is_global_best].copy()
    u.csv(a.out/"absolute_scale_global_best.csv",globalbest)
    if set(globalbest.candidate_id)!=ids:raise ValueError("Missing global best rows")
    return {"priority_candidates":len(ids),"unique_contexts":len(contexts),"family_rows":len(q),"scale_verified_rows":int(q.status.eq("SCALE_VERIFIED").sum()),"global_best_verified_rows":int(globalbest.status.eq("SCALE_VERIFIED").sum()),"global_best_rows":len(globalbest),"note":"Distance per Jupiter radius, not adopted radius or confidence interval. Family-best alternatives only, not exhaustive joint parameter region. Relative tangential velocity scale only for robust motion. No MIRI or legacy bands."}
def main():
    p=argparse.ArgumentParser();p.add_argument("--bd",type=Path);p.add_argument("--assets",type=Path);p.add_argument("--mode",choices=["images","scale"]);p.add_argument("--candidate-ids",nargs="+",type=int,default=[]);p.add_argument("--self-test",action="store_true");a=p.parse_args()
    selftest()
    if a.self_test:return
    if not a.bd or not a.assets or not a.mode:p.error("--bd --assets --mode required")
    a.results=a.bd/"results";a.out=a.results/("sed06e_"+a.mode+"_v1");a.out.mkdir(parents=True,exist_ok=True)
    info={"stage":"SED06e","mode":a.mode,"status":"RUNNING"};report(a,info)
    try:
        prov={"code_sha":u.sha(Path(__file__)),"inputs":H,"mode":a.mode,"candidate_ids":a.candidate_ids,"policy":"review only; no changes to original data"}
        pp=a.out/"provenance.json"
        if pp.exists() and u.readj(pp)!=prov:raise ValueError("Provenance changed")
        u.dump(pp,prov)
        result=images(a) if a.mode=="images" else scale(a)
        info.update(status="COMPLETE_WITH_REVIEW",result=result)
    except Exception as exc:
        info.update(status="FAILED",error=type(exc).__name__+": "+str(exc));(a.out/"error.txt").write_text(traceback.format_exc(),encoding="utf-8");traceback.print_exc()
    finally:report(a,info);say(json.dumps(info,indent=2))
    if info["status"]=="FAILED":raise SystemExit(1)
if __name__=="__main__":main()
