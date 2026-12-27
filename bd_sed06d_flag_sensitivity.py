#!/usr/bin/env python3
"""SED06d: hypothesis-independent photometry flag sensitivity and local image audit.
No final rejection, approval, image download or replacement of photometry.
"""
import argparse,json,os,re,traceback,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import bd_sed04c_repair_v3 as u
import bd_sed06a_evidence as ev
import bd_sed05e_search_calibration as stat
BD=ev.BD; BANDS=ev.BANDS; CLASSES=ev.CLASSES
HASH={"legacy_photometry_audit.csv":"4bc110e7e4103f934bc8f6fdab9c9e4dd4ab2b99a311bebe02d284a080c40a7b",
"priority_image_review.csv":"e3ebafedd60fda1eaad5e20e777e0fc417867387b2e0d75ab2a39e0258e0994c",
"all_scenario_evidence_212.csv":"83615431376801e5f254d113aa03326c33ba274e961bffc2377f2d0381049030"}
def say(*x):print(*x,flush=True)
def read(p):
    u.verify(p,HASH[p.name]);return pd.read_csv(p)
def report(a,info):
    u.dump(a.out/"summary.json",info)
    z=a.out/"review_sed06d.zip";tmp=z.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as f:
        for p in sorted(a.out.iterdir()):
            if p.is_file() and p.suffix in (".csv",".json",".txt",".pdf") and p.name!="run.log":
                f.write(p,p.name)
    tmp.replace(z)
def flags(q):
    # Both flags are determined from measurements, not from the preferred SED.
    w=q.pivot(index="candidate_id",columns="band",values="raw_flux")
    same=w["UVISTA-Y"].eq(w["UVISTA-J"])&w["UVISTA-J"].eq(w["UVISTA-H"])
    neg=q.flux_njy/q.error_njy < -3
    repeated=q.candidate_id.isin(w.index[same])&q.band.str.startswith("UVISTA-")
    return neg|repeated
def sensitivity(a,q):
    best,old,nom,leg,pm,tasks,ids=ev.inputs(a)
    bad=q[flags(q)].copy()
    if len(bad)!=31 or bad.candidate_id.nunique()!=15 or not flags(q).eq(q.independent_quality_review).all():
        raise ValueError("Independent audit flag mismatch")
    u.csv(a.out/"flagged_measurements_sensitivity.csv",bad)
    orig=read(a.results/"sed06a_evidence_v1/all_scenario_evidence_212.csv")
    rich=orig[orig.scenario.eq("legacy_all_review")].set_index("candidate_id",verify_integrity=True)
    if len(rich)!=212 or set(rich.index)!=set(ids):raise ValueError("Sample mismatch")
    lookup={cid:set(h.band) for cid,h in bad.groupby("candidate_id")}
    todo=[t for t in tasks if t[0] in lookup]
    if len(todo)!=15:raise ValueError("Unexpected affected contexts")
    mat=ev.grid(a);parts=a.out/"parts";parts.mkdir(exist_ok=True)
    prior=best[best.scenario.eq(ev.NEW)].set_index(["candidate_id","source_class"])
    rows=[]
    for i,(cid,bands,y,s) in enumerate(todo,1):
        keep=np.array([b not in lookup[cid] for b in bands]);ret=[b for b,k in zip(bands,keep) if k]
        if not set(ev.OLD).issubset(ret) or set(bands)-set(ret)!=lookup[cid]:raise ValueError("Unexpected band removal")
        idx0=[BANDS.index(b) for b in bands];idx=[BANDS.index(b) for b in ret]
        def compute():
            yy=y[keep]/s[keep];ss=s[keep]
            rng=np.random.default_rng(np.random.SeedSequence([606041,cid]))
            eps=rng.normal(size=(a.reps,len(ret)));rr=[];pens={}
            for cl in CLASSES:
                U,_=stat.prepare(mat[cl][:,idx0],s)
                _,_,c,_=stat.search(U,(y/s)[None,:])
                if not np.isclose(c[0],prior.loc[(cid,cl),"chi2"],atol=5e-6,rtol=1e-7):raise ValueError("Prior reconstruction mismatch")
                del U
                U,_=stat.prepare(mat[cl][:,idx],ss)
                _,_,c,fit=stat.search(U,yy[None,:]);mu=fit[0]
                _,_,train,f=stat.search(U,mu+eps)
                pen=2*np.sum(eps*(f-mu),axis=1);pens[cl]=pen
                rr.append(dict(candidate_id=cid,source_class=cl,n_bands=len(ret),bands=";".join(ret),
                  omitted_bands=";".join(sorted(lookup[cid])),chi2=float(c[0]),conditional_AIC=float(c[0]+2),
                  optimism=float(pen.mean()),risk_score_plugin=float(c[0]+pen.mean()),
                  optimism_mcse=float(pen.std(ddof=1)/np.sqrt(a.reps)),
                  plugin_gof_tail=float((1+np.sum(train>=c[0]))/(a.reps+1)),replicates=a.reps))
                del U
            for r in rr:r["paired_margin_mcse_vs_BD"]=float((pens[r["source_class"]]-pens[BD]).std(ddof=1)/np.sqrt(a.reps))
            return pd.DataFrame(rr)
        t=u.checkpoint(parts/f"{cid}.csv",{"cid":cid,"bands":bands,"ret":ret,"y":y.tolist(),"s":s.tolist(),"reps":a.reps},compute)
        if len(t)!=5 or set(t.source_class)!=set(CLASSES):raise ValueError("Incomplete class scores")
        rows.append(t);say("SENSITIVITY",i,len(todo));u.dump(a.out/"progress.json",{"phase":"sensitivity","completed":i,"planned":len(todo)})
    del mat
    t=pd.concat(rows,ignore_index=True);u.csv(a.out/"flag_sensitivity_by_class.csv",t)
    out=[]
    for cid,h in t.groupby("candidate_id"):
        h=h.set_index("source_class");bd=h.loc[BD];o=h.drop(index=BD)
        x=o.risk_score_plugin.idxmin();c=o.chi2.idxmin()
        d=float(o.loc[x,"risk_score_plugin"]-bd.risk_score_plugin)
        dc=float(o.loc[c,"chi2"]-bd.chi2)
        out.append(dict(candidate_id=cid,n_bands=int(bd.n_bands),bands=bd.bands,omitted_bands=bd.omitted_bands,
         conditional_winner=BD if dc>1e-8 else c if dc< -1e-8 else "TIE",conditional_delta_BD=dc,
         risk_winner=BD if d>1e-8 else x if d< -1e-8 else "TIE",risk_delta_BD=d,
         risk_margin_mcse=float(o.loc[x,"paired_margin_mcse_vs_BD"]),BD_plugin_gof_tail=float(bd.plugin_gof_tail),
         BD_chi2=float(bd.chi2)))
    v=pd.DataFrame(out);u.csv(a.out/"flag_sensitivity_15.csv",v.merge(rich.reset_index()[["candidate_id","n_bands","risk_winner","risk_delta_BD","BD_plugin_gof_tail"]],on="candidate_id",suffixes=("_masked","_all"),validate="one_to_one"))
    cols=["candidate_id","n_bands","conditional_winner","conditional_delta_BD","risk_winner","risk_delta_BD","risk_margin_mcse","BD_plugin_gof_tail","BD_chi2"]
    full=pd.concat([rich.reset_index().loc[lambda x:~x.candidate_id.isin(lookup),cols],v[cols]],ignore_index=True)
    full["sensitivity_flag_mask_applied"]=full.candidate_id.isin(lookup)
    if len(full)!=212 or full.candidate_id.nunique()!=212:raise ValueError("Full sample mismatch")
    u.csv(a.out/"flag_sensitivity_212.csv",full)
    return {"affected_sources":15,"flagged_measurements":31,"all_candidates":212,"risk_winners":full.risk_winner.value_counts().to_dict(),
      "changed_risk_winner":int(v.set_index("candidate_id").risk_winner.ne(rich.loc[v.candidate_id,"risk_winner"]).sum())}
def band_name(p):
    s=str(p).lower();n=p.name.lower()
    if re.search(r"f814w",n):b="HST-F814W"
    elif re.search(r"ultra.?vista|uvista|(?:^|[/_-])vista(?:[/_-]|$)",s):
        m=re.findall(r"(?:^|[_.-])(ks|k_s|y|j|h)(?=[_.-]|$)",n)
        if len(set(m))!=1:return None
        b="UVISTA-"+m[0].replace("_","").upper()
    else:return None
    if re.search(r"(?:^|[_.-])(wht|weight|rms|err|var|mask|dq|psf|seg|model|resid|cat|catalog|exp|flag)(?:[_.-]|$)",n):
        return None
    return b
def images(a,targets):
    from astropy.io import fits
    from astropy.wcs import WCS
    from astropy.wcs.utils import proj_plane_pixel_scales
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.patches import Circle
    inventory=[];seen=set();cover=[];plots=[];nfiles=0
    for root in a.image_root:
        if not root.is_dir():continue
        for d,ds,fs in os.walk(root,followlinks=False):
            ds[:]=[x for x in ds if not x.startswith(".") and x.lower() not in ("brown_dwarf_models","sed_comparison_assets","patches","results","spectra","__pycache__")]
            for f in fs:
                if not f.lower().endswith((".fits",".fits.gz",".fit",".fz")):continue
                p=Path(d)/f;b=band_name(p)
                if b is None:continue
                key=str(p.resolve())
                if key in seen:continue
                seen.add(key);nfiles+=1
                rec={"path":str(p),"band":b,"bytes":p.stat().st_size,"status":"REVIEW"}
                try:
                    if p.name.lower().endswith((".gz",".fz")) and p.stat().st_size>128*1024**2:
                        raise ValueError("Large compressed product: no automatic decompression")
                    with fits.open(p,memmap=True,lazy_load_hdus=True) as hd:
                        for k,h in enumerate(hd):
                            if h.header.get("NAXIS")!=2 or h.header.get("NAXIS1",0)<16 or h.header.get("NAXIS2",0)<16:continue
                            w=WCS(h.header).celestial
                            if not w.has_celestial:continue
                            xx,yy=w.world_to_pixel_values(targets.RA.to_numpy(float),targets.Dec.to_numpy(float))
                            scale=float(np.sqrt(np.prod(proj_plane_pixel_scales(w)))*3600)
                            if not np.isfinite(scale) or not .005<scale<2:continue
                            n=int(np.ceil(4/scale))
                            for row,x,y in zip(targets.itertuples(index=False),xx,yy):
                                if not np.isfinite(x+y) or not n<=x<h.header["NAXIS1"]-n or not n<=y<h.header["NAXIS2"]-n:continue
                                cover.append({"candidate_id":int(row.candidate_id),"band":b,"path":str(p),"hdu":k,"x":float(x),"y":float(y),"scale_arcsec":scale,"unit":h.header.get("BUNIT",""),"filter_header":str(h.header.get("FILTER",""))})
                            rec["status"]="WCS_READ"
                except Exception as e:rec.update(status="REVIEW_ERROR_OR_SKIPPED",reason=type(e).__name__+": "+str(e)[:250])
                inventory.append(rec)
                say("IMAGE INVENTORY",nfiles,b,rec["status"])
    cols=["candidate_id","band","path","hdu","x","y","scale_arcsec","unit","filter_header"]
    c=pd.DataFrame(cover,columns=cols);u.csv(a.out/"image_coverage.csv",c)
    u.csv(a.out/"image_inventory.csv",pd.DataFrame(inventory,columns=["path","band","bytes","status","reason"]))
    # Display up to two distinct products per candidate/filter in deterministic
    # order; products are not ranked by flux. No forced photometry from these
    # thumbnails, because PSF, epochs, zero-points and weights need validation.
    if len(c):
        picks=c.sort_values(["candidate_id","band","path","hdu"]).groupby(["candidate_id","band"]).head(2)
        with PdfPages(a.out/"legacy_image_review.pdf") as pdf:
            for cid,g in picks.groupby("candidate_id"):
                items=list(g.itertuples(index=False))
                fig,axs=plt.subplots(int(np.ceil(len(items)/3)),3,figsize=(12,3.7*int(np.ceil(len(items)/3))),squeeze=False)
                for ax in axs.flat:ax.axis("off")
                for ax,r in zip(axs.flat,items):
                    try:
                        n=int(np.ceil(4/r.scale_arcsec));ix=int(round(r.x));iy=int(round(r.y))
                        with fits.open(r.path,memmap=True) as hd:
                            im=np.asarray(hd[r.hdu].section[iy-n:iy+n+1,ix-n:ix+n+1],float)
                        ok=im[np.isfinite(im)]
                        if len(ok)<10:raise ValueError("Insufficient valid pixels")
                        med=float(np.median(ok));sig=max(1e-30,1.4826*float(np.median(abs(ok-med))))
                        if sig==1e-30:sig=max(1e-30,float(np.std(ok)))
                        ax.imshow(np.arcsinh((im-med)/sig),origin="lower",cmap="gray",vmin=-2,vmax=4,interpolation="nearest")
                        ax.add_patch(Circle((r.x-ix+n,r.y-iy+n),.5/r.scale_arcsec,color="cyan",fill=False,lw=.8))
                        ax.add_patch(Circle((r.x-ix+n,r.y-iy+n),1.5/r.scale_arcsec,color="orange",fill=False,lw=.8))
                        ax.set_title(r.band+" | "+Path(r.path).name[:55],fontsize=8)
                        plots.append(dict(candidate_id=cid,band=r.band,path=r.path,status="RENDERED"))
                    except Exception as e:
                        ax.set_title(r.band+" | unavailable");plots.append(dict(candidate_id=cid,band=r.band,path=r.path,status="ERROR",reason=str(e)[:200]))
                fig.suptitle(f"ID {cid} | JWST position; cyan 0.5 arcsec, orange 1.5 arcsec")
                fig.tight_layout();pdf.savefig(fig,dpi=130);plt.close(fig)
    pp=pd.DataFrame(plots,columns=["candidate_id","band","path","status","reason"])
    u.csv(a.out/"image_render_status.csv",pp)
    good=set(zip(pp.loc[pp.status.eq("RENDERED"),"candidate_id"],pp.loc[pp.status.eq("RENDERED"),"band"]))
    need=pd.DataFrame([{"candidate_id":int(cid),"band":b,"status":"CUTOUT_REVIEW" if (cid,b) in good else "NO_RENDERED_LOCAL_PRODUCT"} for cid in targets.candidate_id for b in ev.LEGACY])
    u.csv(a.out/"image_review_completeness.csv",need)
    return {"priority_sources":len(targets),"candidate_image_files":len(inventory),"rendered_source_band_pairs":len(good),"unrendered_source_band_pairs":len(need)-len(good),"note":"Local filename-based discovery only; no coverage absence inferred. Cutouts are not photometric approval."}
def main():
    p=argparse.ArgumentParser();p.add_argument("--bd",required=True,type=Path);p.add_argument("--image-root",action="append",type=Path,default=[]);p.add_argument("--reps",type=int,default=128);a=p.parse_args()
    if not 32<=a.reps<=256:p.error("32-256 reps")
    a.results=a.bd/"results";a.out=a.results/"sed06d_flag_sensitivity_v1";a.out.mkdir(parents=True,exist_ok=True)
    info={"stage":"SED06d","status":"RUNNING"};report(a,info)
    try:
        root=a.results/"sed06c_validation_v2"
        q=read(root/"legacy_photometry_audit.csv");targets=read(root/"priority_image_review.csv")
        if len(q)!=723 or len(targets)!=26 or targets.candidate_id.nunique()!=26:raise ValueError("Audit membership mismatch")
        prov={"code_sha":u.sha(Path(__file__)),"inputs":HASH,"previous_inputs":ev.HASH,"grid_inputs":ev.jwst.HASH,"reps":a.reps,"image_roots":[str(x) for x in a.image_root],"policy":"negative < -3 sigma or exact YJH repeat; sensitivity only"}
        p=a.out/"provenance.json"
        if p.exists() and u.readj(p)!=prov:raise ValueError("Provenance changed")
        u.dump(p,prov)
        s=sensitivity(a,q);u.dump(a.out/"sensitivity_summary.json",s);report(a,{"stage":"SED06d","status":"RUNNING","phase":"images","sensitivity":s})
        im=images(a,targets)
        info.update(status="COMPLETE_WITH_REVIEW",result={"sensitivity":s,"images":im})
    except Exception as exc:
        info.update(status="FAILED",error=type(exc).__name__+": "+str(exc));(a.out/"error.txt").write_text(traceback.format_exc(),encoding="utf-8");traceback.print_exc()
    finally:report(a,info);say(json.dumps(info,indent=2))
    if info["status"]=="FAILED":raise SystemExit(1)
if __name__=="__main__":main()
