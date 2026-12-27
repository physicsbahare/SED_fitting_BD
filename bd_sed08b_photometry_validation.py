#!/usr/bin/env python3
"""SED08b: independent extraction-method review, no new SED fit or approval.
Query only coarse public COSMOS tiles; all candidate matching stays local.
No non-detection inference from absent catalog counterpart.
"""
import argparse,hashlib,json,traceback,zipfile,time,io
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import requests
from astropy.io.votable import parse
from scipy.spatial import cKDTree
import bd_sed04c_repair_v3 as u
URL="https://irsa.ipac.caltech.edu/TAP/sync"
TILE=.25
RADIUS=3.
MAXREC=100000
BANDS={"UVISTA-Y":"uvista_y","UVISTA-J":"uvista_j","UVISTA-H":"uvista_h","UVISTA-KS":"uvista_ks"}
SOURCES={
"legacy":("sed06c_validation_v2/legacy_photometry_audit.csv","4bc110e7e4103f934bc8f6fdab9c9e4dd4ab2b99a311bebe02d284a080c40a7b"),
"crosscal":("sed05a_cal_v1/original_band_crosscal.csv","a31335167419d04c7b979cd64d1b86815d1f75cd0b1f7891c64ef1dc21fca77e"),
"combined":("sed05a_cal_v1/combined_photometry_review.csv","6c637849dd8eaded55cdd31aa305e6522823a6622303f30bc0e35946d7b9c38c"),
"hst":("sed05f_legacy_v1/hst_method_comparison.csv","85b4aa0bbcbd69f76f2c3a4dae91ad57edd2098a790c697b0ad89ec23df3a01e"),
"images":("sed06e_images_v1/priority_coverage.csv","0acd13d29b5c298ad7c714d8a3829b0f24bad544117e4e12953379b2ec7aa3f3"),
"evidence":("sed06a_evidence_v1/candidate_evidence_212.csv","f907b053dcd3bed37d9ba2d5153453598323fdcda5e8895d3a0fe2196b9b3d9a"),
"jwst":("sed05d_full_jwst_v1/review_photometry_185.csv","e17054bd78d7ab80c4509a320ac01f8e1f233fe4e7366d19bbbd170165e1098d")}
def say(*a):print(*a,flush=True)
def sha(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def dump(p,x):
    t=p.with_name(p.name+".tmp");t.write_text(json.dumps(x,indent=2,default=str)+"\n");t.replace(p)
def csv(p,x):
    t=p.with_name(p.name+".tmp");x.to_csv(t,index=False);t.replace(p)
def read(a,k):
    path,h=SOURCES[k];p=a.results/path
    if sha(p)!=h:raise ValueError("Frozen input changed: "+path)
    return pd.read_csv(p)
def xyz(ra,dec):
    r=np.deg2rad(np.asarray(ra,float));d=np.deg2rad(np.asarray(dec,float))
    return np.column_stack((np.cos(d)*np.cos(r),np.cos(d)*np.sin(r),np.sin(d)))
def chord(arcsec):return 2*np.sin(np.deg2rad(arcsec/3600)/2)
def arc(x):return np.rad2deg(2*np.arcsin(np.clip(np.asarray(x)/2,0,1)))*3600
def required(kind):
    cols=["id","ra","dec","flag_uvista"]
    if kind=="farmer":cols+=["model_flag","n_group"]
    for b in BANDS.values():
        if kind=="farmer":cols += [b+"_flux",b+"_fluxerr",b+"_valid"]
        else:cols += [b+"_flux_auto",b+"_fluxerr_auto",b+"_flux_aper2",b+"_fluxerr_aper2",b+"_flags",b+"_imaflags_iso"]
    return cols
def query(a,tag,sql,cols=None):
    root=a.cache;root.mkdir(parents=True,exist_ok=True)
    p=root/(tag+".xml");j=root/(tag+".json")
    identity={"url":URL,"query":sql,"maxrec":MAXREC,"format":"votable"}
    def decode(data):
        # Check final QUERY_STATUS, including OVERFLOW after table data.
        infos=[(el.attrib.get("name","").upper(),el.attrib.get("value","").upper(),el.text or "") for _,el in ET.iterparse(io.BytesIO(data),events=("end",)) if el.tag.split("}")[-1]=="INFO"]
        status=[(v,t) for k,v,t in infos if k=="QUERY_STATUS"]
        if not status or any(v!="OK" for v,_ in status):raise ValueError("TAP query not complete: "+str(status)[:400])
        tab=parse(io.BytesIO(data)).get_first_table().to_table(use_names_over_ids=True)
        df=tab.to_pandas();df.columns=[str(c).lower() for c in df]
        if df.columns.duplicated().any():raise ValueError("Duplicate TAP columns")
        if cols is not None and set(cols)-set(df):raise ValueError("Missing TAP columns: "+str(set(cols)-set(df)))
        return df
    if p.exists() and j.exists():
        receipt=json.loads(j.read_text())
        if receipt["identity"]!=identity or receipt["sha256"]!=sha(p):raise ValueError("Cache provenance mismatch: "+tag)
        return decode(p.read_bytes())
    if p.exists() or j.exists():raise ValueError("Incomplete cache receipt: "+tag)
    if not a.allow_remote:raise RuntimeError("Missing cached public tile; use --allow-remote to retrieve")
    last=None
    for attempt in range(3):
        try:
            response=requests.get(URL,params={"REQUEST":"doQuery","LANG":"ADQL","QUERY":sql,"FORMAT":"votable","MAXREC":MAXREC},timeout=(20,180),stream=True)
            with response:
                response.raise_for_status();parts=[];size=0
                for b in response.iter_content(65536):
                    size+=len(b)
                    if size>160*1024**2:raise ValueError("TAP result exceeds safety bound")
                    parts.append(b)
            data=b"".join(parts);df=decode(data)
            tmp=p.with_name(p.name+".tmp");tmp.write_bytes(data);tmp.replace(p)
            dump(j,{"identity":identity,"sha256":sha(p),"rows":len(df)})
            return df
        except (requests.RequestException,ValueError,ET.ParseError) as e:
            last=e;say("TAP retry",tag,attempt+1,type(e).__name__,str(e)[:180]);time.sleep(2*(attempt+1))
    raise RuntimeError("TAP failed: "+tag+": "+str(last))
def schema(a,kind,table):
    q=query(a,"schema_"+kind,"SELECT column_name,unit FROM TAP_SCHEMA.columns WHERE table_name = '"+table+"'")
    if not {"column_name","unit"}.issubset(q):raise ValueError("Unexpected TAP schema")
    q["column_name"]=q.column_name.astype(str).str.lower()
    missing=set(required(kind))-set(q.column_name)
    if missing:raise ValueError("Public schema missing required columns: "+str(sorted(missing)))
    lookup=q.set_index("column_name")
    for c in required(kind):
        if "_flux" in c:
            unit=str(lookup.loc[c,"unit"]).strip().lower().replace("µ","u").replace("μ","u")
            if unit not in ("ujy","microjy","microjansky","microjanskys"):raise ValueError("Unexpected public flux unit "+c+": "+unit)
    csv(a.out/("schema_"+kind+".csv"),q)
def get_catalog(a,kind,table,tiles):
    schema(a,kind,table)
    cols=required(kind);results=[]
    for i,(x,y) in enumerate(tiles,1):
        lo=x*TILE;hi=(x+1)*TILE;bottom=y*TILE;top=(y+1)*TILE
        # Fixed public sky cells, padded for edges; no target coordinates in query.
        pad=.002
        sql="SELECT "+",".join(cols)+" FROM "+table+f" WHERE ra >= {lo-pad:.6f} AND ra < {hi+pad:.6f} AND dec >= {bottom-pad:.6f} AND dec < {top+pad:.6f}"
        df=query(a,f"{kind}_{x}_{y}",sql,cols)
        if len(df)>=MAXREC:raise ValueError("Possible TAP truncation")
        results.append(df);say("CATALOG",kind,i,len(tiles),"rows",len(df))
        dump(a.out/"progress.json",{"phase":kind,"tiles_done":i,"tiles_total":len(tiles)})
    raw=pd.concat(results,ignore_index=True)
    if raw.id.isna().any():raise ValueError("Null catalog ID")
    # Overlap duplicates must carry identical values.
    c=raw.drop_duplicates()
    if c.id.duplicated().any():raise ValueError("Conflicting public catalog rows")
    c=c.copy()
    for col in cols:
        c[col]=pd.to_numeric(c[col],errors="coerce")
    if not np.isfinite(c[["id","ra","dec"]].to_numpy(float)).all():raise ValueError("Invalid public position/ID")
    return c.reset_index(drop=True)
def match(t,c,kind):
    v=xyz(t.RA,t.Dec);q=xyz(c.ra,c.dec);tree=cKDTree(q);back=cKDTree(v)
    rows=[];near=[]
    for i,target in enumerate(t.itertuples(index=False)):
        idx=tree.query_ball_point(v[i],chord(RADIUS))
        ranks=sorted([(float(arc(np.linalg.norm(v[i]-q[j]))),j) for j in idx])
        nearest=ranks[0][0] if ranks else np.nan
        second=ranks[1][0] if len(ranks)>1 else np.nan
        rec={"candidate_id":int(target.candidate_id),"catalog":kind,"n_within_3arcsec":len(ranks),"nearest_sep_arcsec":nearest,"second_sep_arcsec":second,"counterpart_id":np.nan,"association_status":"NO_CATALOG_COUNTERPART_IN_3ARCSEC"}
        if ranks:
            dist,j=ranks[0];entry=c.iloc[j];rec["counterpart_id"]=int(entry.id)
            reverse=int(back.query(q[j],k=1)[1])==i
            rec["reciprocal_nearest"]=reverse
            rec["association_status"]="POSITIONAL_REVIEW_MATCH" if dist<=.3 and (not np.isfinite(second) or second>1.5) and reverse else "AMBIGUOUS_OR_OFFSET"
            for n,(sep,k) in enumerate(ranks,1):
                rr=c.iloc[k];near.append(dict(candidate_id=int(target.candidate_id),catalog=kind,catalog_id=int(rr.id),rank=n,sep_arcsec=sep,ra=rr.ra,dec=rr.dec))
        rows.append(rec)
    out=pd.DataFrame(rows)
    accepted=out.association_status.eq("POSITIONAL_REVIEW_MATCH")
    if out.loc[accepted,"counterpart_id"].duplicated().any():raise ValueError("Duplicate accepted counterpart")
    return out,pd.DataFrame(near,columns=["candidate_id","catalog","catalog_id","rank","sep_arcsec","ra","dec"])
def pair_rows(matches,c,legacy,kind):
    lookup=c.set_index("id",verify_integrity=True);result=[]
    uv=legacy[legacy.band.isin(BANDS)].copy()
    for m in matches.itertuples(index=False):
        h=uv[uv.candidate_id.eq(m.candidate_id)]
        for old in h.itertuples(index=False):
            b=BANDS[old.band]
            methods=["model"] if kind=="farmer" else ["auto","aper2"]
            for method in methods:
                r=dict(candidate_id=m.candidate_id,catalog=kind,band=old.band,method=method,association_status=m.association_status,
                       legacy_epoch_status=old.legacy_epoch_status,legacy_flux_njy=old.flux_njy,legacy_error_njy=old.catalog_error_njy,
                       independent_quality_review=bool(old.independent_quality_review),approved_for_fit=False)
                if m.association_status!="POSITIONAL_REVIEW_MATCH":
                    r["comparison_status"]="NO_SECURE_POSITIONAL_COMPARISON";result.append(r);continue
                q=lookup.loc[int(m.counterpart_id)]
                suf="" if method=="model" else "_"+method
                f=float(q[b+"_flux"+suf]);e=float(q[b+"_fluxerr"+suf])
                clean=q.flag_uvista==0
                if kind=="farmer":clean=clean and q.model_flag==0 and q[b+"_valid"]==1
                else:clean=clean and q[b+"_flags"]==0 and q[b+"_imaflags_iso"]==0
                r.update(counterpart_id=int(m.counterpart_id),catalog_flux_njy=1000*f,catalog_error_njy=1000*e,public_flags_clean=bool(clean),catalog_group_size=q.n_group if kind=="farmer" else np.nan)
                # -99/-999 are common missing-value sentinels, not signed measurements.
                # Use explicit flags and positive finite errors; retain negative flux.
                valid=np.isfinite(f+e) and e>0 and f not in (-99.,-999.,-9999.)
                if not valid or not clean:r["comparison_status"]="PUBLIC_PHOTOMETRY_QC_REVIEW"
                elif old.legacy_epoch_status!="NO_SIGNIFICANT_MEASURED_MOTION":r["comparison_status"]="EPOCH_UNCONSTRAINED_REVIEW"
                elif method=="aper2":r["comparison_status"]="APERTURE_DIAGNOSTIC_ONLY"
                else:
                    sig=np.hypot(1000*e,float(old.catalog_error_njy))
                    r["difference_njy"]=1000*f-old.flux_njy
                    r["diagnostic_pull"]=r["difference_njy"]/sig
                    r["comparison_status"]="METHOD_DISAGREEMENT_REVIEW" if abs(r["diagnostic_pull"])>3 else "METHOD_CONSISTENT_REVIEW"
                result.append(r)
    return pd.DataFrame(result)
def selftest():
    t=pd.DataFrame({"candidate_id":[1,2,3],"RA":[150.,150.01,150.02],"Dec":[2.,2.,2.]})
    c=pd.DataFrame({"id":[10,11,12],"ra":[150.+.1/3600,150.01+.1/3600,150.01+.6/3600],"dec":[2.]*3})
    m,n=match(t,c,"test")
    assert m.association_status.tolist()==["POSITIONAL_REVIEW_MATCH","AMBIGUOUS_OR_OFFSET","NO_CATALOG_COUNTERPART_IN_3ARCSEC"]
    assert len(n)==3 and np.isclose(arc(chord(1.)),1.)
    say("PASS local positional association, ambiguous neighbor and absent counterpart")
def run(a):
    a.results=a.bd/"results";t=u.selected(a)
    if len(t)!=212 or t.candidate_id.nunique()!=212 or not np.isfinite(t[["RA","Dec"]].to_numpy(float)).all():raise ValueError("Frozen sample identity")
    if not t.RA.between(149.,151.).all() or not t.Dec.between(1.,3.).all():raise ValueError("Unexpected COSMOS field")
    data={k:read(a,k) for k in SOURCES}
    legacy=data["legacy"];evidence=data["evidence"]
    if len(legacy)!=723 or len(data["crosscal"])!=199 or len(data["combined"])!=319 or len(evidence)!=212 or len(data["jwst"])!=185:raise ValueError("Frozen audit counts")
    if set(evidence.candidate_id)!=set(t.candidate_id):raise ValueError("Evidence IDs")
    tiles=sorted(set(zip(np.floor(t.RA/TILE).astype(int),np.floor(t.Dec/TILE).astype(int))))
    dump(a.out/"provenance.json",{"code_sha":sha(Path(__file__)),"inputs":SOURCES,"public_endpoint":URL,"tile_deg":TILE,"tiles":tiles,"association_radius_arcsec":.3,"neighbor_radius_arcsec":1.5,"search_radius_arcsec":RADIUS,"policy":"review only, never replacement or automatic approval; public extraction methods share input imaging"})
    # Existing imaging and method checks are also retained if archive is blocked.
    cross=data["crosscal"].copy();cross["disagreement_review"]=cross.comparison_pull.abs()>3
    csv(a.out/"nircam_original_crosscal.csv",cross)
    csv(a.out/"nircam_miri_extra_review.csv",data["jwst"])
    csv(a.out/"hst_method_review.csv",data["hst"])
    csv(a.out/"hst_cutout_coverage.csv",data["images"])
    csv(a.out/"legacy_original_quality_review.csv",legacy)
    statuses=[];pairs=[];allmatches=[]
    for kind,table in [("classic","cosmos2020c"),("farmer","cosmos2020f")]:
        try:
            c=get_catalog(a,kind,table,tiles)
            m,n=match(t,c,kind)
            csv(a.out/(kind+"_positional_matches.csv"),m);csv(a.out/(kind+"_neighbors.csv"),n)
            pair=pair_rows(m,c,legacy,kind);csv(a.out/(kind+"_flux_comparison.csv"),pair)
            pairs.append(pair);allmatches.append(m)
            statuses.append(dict(catalog=kind,status="COMPLETE_REVIEW",rows=len(c),positional_matches=int(m.association_status.eq("POSITIONAL_REVIEW_MATCH").sum())))
        except Exception as exc:
            statuses.append(dict(catalog=kind,status="BLOCKED_OR_FAILED",reason=type(exc).__name__+": "+str(exc)))
            say("CATALOG BLOCKER",kind,statuses[-1]["reason"])
        csv(a.out/"catalog_status.csv",pd.DataFrame(statuses))
    q=evidence[["candidate_id","pm_audit_class","legacy_epoch_status"]].copy()
    for key,h,col in [("legacy",legacy,"independent_quality_review"),("nircam",cross,"disagreement_review")]:
        n=h.groupby("candidate_id")[col].sum().rename(key+"_flagged_rows")
        q=q.merge(n,on="candidate_id",how="left");q[n.name]=q[n.name].fillna(0).astype(int)
    if pairs:
        pp=pd.concat(pairs,ignore_index=True);csv(a.out/"public_flux_comparison.csv",pp)
        for kind in ("classic","farmer"):
            mm=[v for v in allmatches if v.catalog.iloc[0]==kind]
            if mm:q=q.merge(mm[0][["candidate_id","association_status"]].rename(columns={"association_status":kind+"_association_status"}),on="candidate_id",validate="one_to_one")
            z=pp[pp.catalog.eq(kind)]
            for s in ["METHOD_CONSISTENT_REVIEW","METHOD_DISAGREEMENT_REVIEW"]:
                n=z[z.comparison_status.eq(s)].groupby("candidate_id").size().rename(kind+"_"+s.lower())
                q=q.merge(n,on="candidate_id",how="left");q[n.name]=q[n.name].fillna(0).astype(int)
    if len(q)!=212 or q.candidate_id.nunique()!=212:raise ValueError("Sample membership changed")
    q["new_photometry_approved"]=False
    csv(a.out/"photometry_validation_212.csv",q)
    return {"candidates":212,"public_tiles":len(tiles),"catalogs":statuses,"legacy_rows":len(legacy),"crosscal_discrepancies":int(cross.disagreement_review.sum()),"new_photometry_approved":0,"note":"No counterpart is not a non-detection. No old measurement replaced. Pulls are descriptive; shared images mean correlated errors. No automatic classification."}
def report(a,info):
    dump(a.out/"summary.json",info)
    p=a.out/"review_sed08b_photometry.zip";tmp=p.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
        for f in sorted(a.out.iterdir()):
            if f.is_file() and f.suffix in (".csv",".json",".txt") and f.name!="exit_code.txt":z.write(f,f.name)
    tmp.replace(p)
def main():
    p=argparse.ArgumentParser();p.add_argument("--bd",type=Path);p.add_argument("--assets",type=Path);p.add_argument("--allow-remote",action="store_true");p.add_argument("--self-test",action="store_true");a=p.parse_args()
    if a.self_test:selftest();return
    if not a.bd or not a.assets:p.error("--bd --assets required")
    a.out=a.bd/"results/sed08b_photometry_v1";a.out.mkdir(parents=True,exist_ok=True)
    a.cache=a.assets/"COSMOS2020_public_tap_v1"
    info={"stage":"SED08b","status":"RUNNING"};report(a,info)
    try:
        selftest();result=run(a)
        info.update(status="COMPLETE_WITH_REVIEW" if all(x["status"]=="COMPLETE_REVIEW" for x in result["catalogs"]) else "PARTIAL_ARCHIVE_REVIEW",result=result)
    except Exception as e:
        info.update(status="FAILED",error=type(e).__name__+": "+str(e));(a.out/"error.txt").write_text(traceback.format_exc());traceback.print_exc()
    finally:report(a,info);say(json.dumps(info,indent=2))
    if info["status"]!="COMPLETE_WITH_REVIEW":raise SystemExit(1)
if __name__=="__main__":main()
