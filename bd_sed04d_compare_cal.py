#!/usr/bin/env python3
"""SED04d: compare complete model grids on the frozen four-band data and
recover CAL aperture measurements with a conservative DQ-bit policy.
No new photometric bands are approved and no final AIC classification.
"""
import argparse,hashlib,itertools,json,os,sys,traceback,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import bd_sed04c_repair_v3 as oldcode
from bd_sed04c_repair_v3 import OLD,SEL_SHA,CAL_SHA,sha,readj,dump,csv,say,verify,selected,checkpoint
def provenance(a,x):
    p=a.out/"provenance.json"
    x={"mode":a.mode,"code_sha":sha(Path(__file__)),"helper_sha":sha(Path(oldcode.__file__)),**x}
    if p.exists() and readj(p)!=x:raise ValueError("Provenance changed; use a new directory")
    dump(p,x);return x
def report(a,info):
    dump(a.out/"summary.json",info)
    z=a.out/f"review_sed04d_{a.mode}.zip";tmp=z.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as f:
        for p in sorted(a.out.iterdir()):
            if p.is_file() and p.suffix in (".csv",".json",".txt") and p.name!="run.log":f.write(p,p.name)
    tmp.replace(z)
def cal_selftest():
    im=np.ones((151,151));err=np.ones_like(im);dq=np.zeros(im.shape,np.uint32)
    im[75,75]=5
    v=aperture(im,err,dq,75.,75.,.25,.031)[0]
    dq[75,75]=4
    x=aperture(im,err,dq,75.,75.,.25,.031)
    assert np.isclose(v,x[0]) and x[-1]>0
    dq[75,75]=5
    try:aperture(im,err,dq,75.,75.,.25,.031)
    except ValueError:pass
    else:raise AssertionError("DO_NOT_USE accepted")
    say("PASS: JUMP_DET-only and fatal combined DQ synthetic tests")
def aperture(im,err,dq,x,y,r,scale):
    # exact-ish fractional pixel area with 5x5 subpixels
    n=int(np.ceil(1.05/scale))+2;ix=int(round(x));iy=int(round(y))
    if ix-n<0 or iy-n<0 or ix+n>=im.shape[1] or iy+n>=im.shape[0]:raise ValueError("EDGE")
    sl=np.s_[iy-n:iy+n+1,ix-n:ix+n+1];s=im[sl];e=err[sl];d=dq[sl]
    Y,X=np.indices(s.shape,dtype=float);X+=ix-n-x;Y+=iy-n-y
    rad=np.hypot(X,Y)*scale;w=np.zeros_like(s,dtype=float)
    for dx in (-.4,-.2,0.,.2,.4):
        for dy in (-.4,-.2,0.,.2,.4):w+=((X+dx)**2+(Y+dy)**2<=(r/scale)**2)/25.
    # Conservative alternate mask: only JUMP_DET may be present in
    # a finite calibrated ramp result. All other bits remain excluded.
    finite=np.isfinite(s)&np.isfinite(e)&(e>0)
    good=finite&((d&np.uint32(0xfffffffb))==0)
    mask=w>0
    if not good[mask].all():
        vals,cnt=np.unique(d[mask&~good],return_counts=True)
        raise ValueError("DQ_OR_INVALID_APERTURE: codes="+str(dict(zip(map(int,vals),map(int,cnt))))+" nonfinite_or_bad_error="+str(int((mask&~finite).sum())))
    jump_fraction=float(w[(d&4)!=0].sum()/w.sum())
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
    return flux,er,float(b),float(w.sum()),jump_fraction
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
    # All header receipts remain in the earlier output. No archive calls.
    p=a.results/"sed04c_cal_v1"/"headers"/(row["filename"]+".json")
    if not p.is_file():raise ValueError("Missing cached original header; no download")
    rec=readj(p)
    if rec["source"]!=str(row["source"]):raise ValueError("Header source mismatch")
    if not np.isfinite(rec["pixar_sr"]) or rec["pixar_sr"]<=0 or rec["unit"]!="mjy/sr":raise ValueError("Invalid cached calibration")
    return rec
def cal(a):
    import asdf
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    from scipy.ndimage import gaussian_filter
    try:from stdatamodels.jwst.datamodels import dqflags
    except ImportError:from jwst.datamodels import dqflags
    if dqflags.pixel["JUMP_DET"]!=4 or dqflags.pixel["DO_NOT_USE"]!=1:raise ValueError("Unexpected DQ definitions")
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
    prov=provenance(a,{"selected_sha":SEL_SHA,"acquisition_sha":CAL_SHA,"pm_sha":sha(pmfile),"receipt_keys_sha":hashlib.sha256(repr(plan).encode()).hexdigest(),"apertures_arcsec":[.25,.40],"background_annulus_arcsec":[.70,1.0],"allowed_dq_bits":["JUMP_DET"],"prior_cal_sha":sha(a.results/"sed04c_cal_v1"/"cal_aperture_measurements.csv")})
    for n in ("headers","parts"):(a.out/n).mkdir(exist_ok=True)
    rows=[]
    old=pd.read_csv(a.results/"sed04c_cal_v1"/"cal_aperture_measurements.csv")
    old_groups={k:g for k,g in old.groupby(["candidate_id","filename"])}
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
            previous=old_groups.get(key)
            if previous is not None and len(previous)==2 and previous.status.ne("ERROR").all():
                t=previous.copy();t["recovery_source"]="retained_v1_strict";t["jump_weight_fraction"]=0.;rows.append(t);continue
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
                    if not np.isfinite([x,y,scale]).all() or not .02<scale<.08:raise ValueError("Invalid position or local pixel scale")
                    factor=hdr["pixar_sr"]*1e15
                    out=[]
                    for radius in (.25,.40):
                        try:val,formal,bkg,area,jump_fraction=aperture(im,err,dq,x,y,radius,scale)
                        except ValueError as exc:
                            out.append(dict(**ident,aperture_arcsec=radius,status="ERROR",reason=str(exc),approved_for_fit=False,recovery_source="bitmask_recovery"));continue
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
                        out.append(dict(**ident,aperture_arcsec=radius,aperture_flux_njy=val*factor,aperture_error_njy=sig*factor,formal_error_njy=formal*factor,blank_sigma_njy=bs*factor,n_blank=len(blank),pixel_area_sr=hdr["pixar_sr"],local_scale_arcsec=scale,x=x,y=y,n_independent_positions=n,position_scatter_arcsec=scatter,position_method=method,same_filter_position=same,status=status,approved_for_fit=False,background_MJy_sr=bkg,aperture_area_pixels=area,jump_weight_fraction=jump_fraction,recovery_source="bitmask_recovery"))
                    return pd.DataFrame(out)
                except Exception as e:return pd.DataFrame([dict(**ident,status="ERROR",reason=type(e).__name__+": "+str(e)[:300],approved_for_fit=False)])
            tag=f"{cid}_{name.removesuffix('_cal.fits')}"
            t=checkpoint(a.out/"parts"/(tag+".csv"),{"stamp_sha":sha(p),"wcs_sha":sha(p.parent/"gwcs.asdf"),"input":ident,"positions":independent,"motion":list(motion) if motion else None},run)
            rows.append(t)
        say("CAL candidate",cid,"exposures",len(keys))
        # Private review checkpoint; never written to the public repository.
        if len(rows)%25==0:csv(a.out/"cal_aperture_measurements.csv",pd.concat(rows,ignore_index=True))
        dump(a.out/"progress.json",{"processed_exposures":len(rows),"planned_exposures":len(plan)})
    if not rows:raise ValueError("No readable cached exposures")
    t=pd.concat(rows,ignore_index=True);csv(a.out/"cal_aperture_measurements.csv",t)
    e=t[~t.band.isin(OLD)]
    ok=e[e.status.eq("APERTURE_QC_REVIEW")]
    if "reason" in e:
        csv(a.out/"cal_recovery_errors.csv",e[e.status.eq("ERROR")].groupby(["band","reason"],dropna=False).size().rename("rows").reset_index())
    csv(a.out/"cal_band_coverage.csv",e.groupby(["band","status"],as_index=False).candidate_id.nunique().rename(columns={"candidate_id":"n_candidates"}))
    # Separate coverage/missing from low SNR and preserve all 212.
    counts=ok.groupby("candidate_id").band.nunique().reindex(target.index,fill_value=0)
    csv(a.out/"cal_candidate_coverage_212.csv",counts.rename("n_extra_bands_aperture_qc").reset_index())
    return {"cached_extra_links":len(expected),"missing_extra_links":len(missing),"measured_rows":len(t),"extra_sources_with_aperture_qc":int(ok.candidate_id.nunique()),"extra_source_band_pairs_with_aperture_qc":int(len(ok[["candidate_id","band"]].drop_duplicates())),"total_fluxes_approved":0,"complete":False,"note":"Native aperture fluxes only. PSF/EE calibration, blending and cross-visit combination remain before likelihood approval. Only JUMP_DET is allowed; all other DQ bits excluded."}

def grid_inputs(a):
    import bd_sed04a_multiband_predictive as prev
    import bd_sed03b_repair_screen as screen
    from bd_sed04b_extra_bands import unique_dir
    b=a.results/"sed04b_pm212_v1";c=a.results/"sed04c_cigale_v3";m=a.results/"sed04c_morley_v2"
    for root,n in [(b,817537),(c,494036),(m,182)]:
        s=readj(root/"summary.json")
        if s["status"] not in ("COMPLETE","COMPLETE_WITH_REVIEW"):raise ValueError("Incomplete "+str(root))
    if readj(c/"summary.json")["result"]["valid_grid_rows"]!=494036:raise ValueError("CIGALE count mismatch")
    if readj(m/"summary.json")["result"]["valid"]!=182:raise ValueError("Morley count mismatch")
    filters0=readj(b/"extra_filters.json")
    for root in (c,m):
        f=readj(root/"filters.json")
        for k,v in filters0.items():
            if f[k]["sha256"]!=v["sha256"]:raise ValueError("Throughput mismatch "+k)
    a.sed01=unique_dir(a.results,"sed01_pm212_*","sed_selected_212.csv",prev.SEL_SHA)
    ph=a.sed01/"photometry_long_212.csv";verify(ph,screen.PHOT_SHA)
    phot=pd.read_csv(ph);ids=np.sort(phot.candidate_id.unique())
    if len(ids)!=212 or len(phot)!=848 or phot.duplicated(["candidate_id","band"]).any():raise ValueError("Frozen photometry mismatch")
    if set(ids)!=set(selected(a).candidate_id):raise ValueError("Frozen ID mismatch")
    manifests=[];frames=[]
    cols=["family","source_class","path","column","teff_K","redshift","extra_av","dust_slope","population","model_id","age","tau","burst","metallicity","logU","EBV","alpha","teff","logg","fsed","meta","grid_row",*OLD]
    for root,n,kind in [(b,817537,"existing"),(c,494036,"cigale")]:
        total=0;parts=[]
        for p in sorted((root/"parts").glob("*.csv.gz")):
            receipt=p.with_suffix(".json") if kind=="existing" else p.with_name(p.name+".json")
            rec=readj(receipt);verify(p,rec["sha256"])
            t=pd.read_csv(p)
            if not t.status.eq("OK").all():raise ValueError("Invalid model shard "+str(p))
            if kind=="existing" and len(t)!=rec["n"]:raise ValueError("Shard count mismatch")
            total+=len(t)
            manifests.append(dict(library=kind,file=p.name,sha256=rec["sha256"],rows=len(t)))
            parts.append(t.reindex(columns=cols))
        if total!=n:raise ValueError("Model grid count mismatch "+kind)
        d=pd.concat(parts,ignore_index=True)
        if kind=="existing" and (d.grid_row.nunique()!=n or d.grid_row.min()!=0 or d.grid_row.max()!=n-1):raise ValueError("Grid identity mismatch")
        if kind=="cigale" and (d.model_id.nunique()!=1190 or d.duplicated(["model_id","redshift"]).any()):raise ValueError("CIGALE grid identity mismatch")
        d["library"]=kind;frames.append(d);say("LOADED",kind,total)
    p=m/"morley_grid.csv";t=pd.read_csv(p)
    if len(t)!=182 or not t.status.eq("OK").all() or t.model_id.nunique()!=182:raise ValueError("Morley grid mismatch")
    if t[list(OLD)].isna().any().any():raise ValueError("Missing Morley flux")
    t["teff_K"]=t.teff
    manifests.append(dict(library="morley",file=p.name,sha256=sha(p),rows=len(t)))
    t=t.reindex(columns=cols);t["library"]="morley";frames.append(t)
    grid=pd.concat(frames,ignore_index=True)
    if len(grid)!=1311755:raise ValueError("Combined row count mismatch")
    f=grid[list(OLD)].to_numpy(float)
    if not np.isfinite(f).all() or (f<0).any() or not np.allclose(f.max(axis=1),1,rtol=1e-6,atol=1e-8):raise ValueError("Invalid normalized model flux")
    csv(a.out/"input_grid_manifest.csv",pd.DataFrame(manifests))
    provenance(a,{"grid_manifest_sha":sha(a.out/"input_grid_manifest.csv"),"phot_sha":sha(ph),"selection_sha":SEL_SHA,"error_floor":.05,"bands":list(OLD),"variants":["base","dust_sensitivity"]})
    return grid,phot,ids
def fitting(a):
    import bd_sed04a_multiband_predictive as prev
    grid,phot,ids=grid_inputs(a)
    Y=phot.pivot(index="candidate_id",columns="band",values="flux_njy").loc[ids,list(OLD)].to_numpy(float)
    E=phot.pivot(index="candidate_id",columns="band",values="corrected_error_catalog").loc[ids,list(OLD)].to_numpy(float)
    E=np.hypot(E,.05*abs(Y))
    if not np.isfinite(Y+E).all() or (E<=0).any():raise ValueError("Bad observed photometry")
    # CIGALE internal physical attenuation is part of its native model, not
    # the phenomenological extra screen used for the legacy library.
    grid["subfamily"]=np.where(grid.family.eq("CIGALE_BC03"),grid.population,grid.family)
    out=[];parts=a.out/"parts";parts.mkdir(exist_ok=True)
    for variant in ("base","dust_sensitivity"):
        q=grid if variant=="dust_sensitivity" else grid[grid.extra_av.fillna(0).eq(0)]
        for idx,((library,cl,family,sub),g) in enumerate(q.groupby(["library","source_class","family","subfamily"],sort=True)):
            g=g.reset_index(drop=True)
            def run():
                x=g[list(OLD)].to_numpy(float)
                j,amp,chi=prev.select_predictions(x,Y,E,np.arange(4))
                t=g.iloc[j].reset_index(drop=True).copy()
                t["candidate_id"]=ids;t["variant"]=variant;t["chi2"]=chi
                t["conditional_AIC"]=chi+2;t["amplitude_njy"]=amp;t["n_grid_rows"]=len(g)
                return t
            t=checkpoint(parts/f"{variant}_{idx:03d}.csv",{"variant":variant,"library":library,"class":cl,"family":family,"subfamily":sub,"n":len(g)},run)
            if len(t)!=212 or set(t.candidate_id)!=set(ids):raise ValueError("Incomplete fit shard")
            out.append(t);say("FIT",variant,library,cl,sub,len(g))
            dump(a.out/"progress.json",{"variant":variant,"last_family":str(sub),"completed_fit_groups":len(out)})
    t=pd.concat(out,ignore_index=True)
    csv(a.out/"best_by_family_212.csv",t)
    keys=["candidate_id","variant","source_class"]
    b=t.sort_values(["chi2","library","family","subfamily"],kind="stable").drop_duplicates(keys)
    if len(b)!=212*2*5:raise ValueError("Missing competing hypothesis")
    csv(a.out/"best_by_class_212.csv",b)
    winners=b.sort_values(["chi2","source_class"],kind="stable").drop_duplicates(["candidate_id","variant"]).copy()
    bd=b[b.source_class.eq("BD_atmosphere")].set_index(["candidate_id","variant"])
    other=b[~b.source_class.eq("BD_atmosphere")].groupby(["candidate_id","variant"]).chi2.min()
    winners=winners.merge((other-bd.chi2).rename("delta_conditional_AIC_BD").reset_index(),on=["candidate_id","variant"],validate="one_to_one")
    csv(a.out/"winners_212.csv",winners)
    counts=winners.groupby(["variant","source_class"]).size().rename("n").reset_index()
    csv(a.out/"class_counts.csv",counts)
    c=t[t.library.eq("cigale")].sort_values("chi2",kind="stable").drop_duplicates(["candidate_id","variant"])
    csv(a.out/"cigale_best_212.csv",c)
    # Audit actual active axes for the two new grids only; nominal counts,
    # not a final model-search penalty or a claim of identifiable dimension.
    rows=[]
    for (fam,sub),g in grid[grid.library.isin(["cigale","morley"])].groupby(["family","subfamily"]):
        axes=["age","tau","burst","metallicity","logU","EBV","redshift"] if fam=="CIGALE_BC03" else ["teff","logg","fsed","meta"]
        varied=[x for x in axes if g[x].nunique(dropna=True)>1]
        rows.append(dict(family=fam,subfamily=sub,varied_axes=";".join(varied),nominal_k=1+len(varied),n_grid_rows=len(g),note="Nominal axis count plus scale; not adopted final AIC penalty"))
    csv(a.out/"new_library_nominal_k.csv",pd.DataFrame(rows))
    return {"n_candidates":212,"n_models":len(grid),"counts":counts.to_dict("records"),"complete":True,"note":"Four original bands only. Conditional AIC=chi2+2; no final classification or physical confirmation."}
def main():
    p=argparse.ArgumentParser();p.add_argument("--bd",type=Path,required=True);p.add_argument("--mode",choices=["fit","cal"],required=True)
    a=p.parse_args();a.results=a.bd/"results";a.out=a.results/("sed04d_"+a.mode+"_v1");a.out.mkdir(parents=True,exist_ok=True)
    info={"stage":"SED04d","mode":a.mode,"status":"RUNNING"};report(a,info)
    try:
        if a.mode=="cal":cal_selftest();r=cal(a)
        else:r=fitting(a)
        info.update(result=r,status="COMPLETE" if r["complete"] else "COMPLETE_WITH_REVIEW")
    except Exception as e:
        info.update(status="FAILED",error=type(e).__name__+": "+str(e));(a.out/"error.txt").write_text(traceback.format_exc(),encoding="utf-8");traceback.print_exc()
    finally:report(a,info);say(json.dumps(info,indent=2))
    if info["status"]=="FAILED":raise SystemExit(1)
if __name__=="__main__":main()
