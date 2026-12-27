#!/usr/bin/env python3
"""Extend SED07c to matched Bobcat, SANDee, and original CEQ ATMO tracks.
Produce all-candidate support diagnostics, not mass or age posteriors.
Previous spectra, fits, samples and results remain unchanged.
"""
import argparse,hashlib,json,traceback,zipfile,tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from astropy.constants import G,M_jup,R_jup,M_sun,R_sun,L_sun,sigma_sb
import bd_sed06f_evolution_review_v2 as ev

KEY=["library","input_file","grid_row"]
REV="c1bc1d2dea7a1ce25d8621725ca3f1b909bf82a6"
HASH={
"evolution_model_support.csv.gz":"0fd6fcbfcec5633625a2572f465d234dcdb0d274ba65e4bb7e498958dd9c4d08",
"posterior_draw_track_support.csv.gz":"384b3f1a46201d831fce42510b09774464a19e084b6d3b0549ba916f82e58e2f",
"evolution_support_all_scenarios.csv":"f7acff59176af6543bf9fef04b9158788c745b1a1601adfe6ae1a961daa5db8f",
"table_receipts.json":"231568829776f8ad387aede490a77c656f5beb44a88347d8e5d328cfc6848b43",
"candidate_evidence_212.csv":"f907b053dcd3bed37d9ba2d5153453598323fdcda5e8895d3a0fe2196b9b3d9a",
"teff_posterior_all_scenarios_212.csv":"2c75f966c303aeac7542ec3d7e7161207532036f5fb7f7d7f410ff3e3f6656b3"}
COLS=["mass","age","logL","Teff","logg","radius"]
FAMS={"Bobcat","SAND","ATMO2020_original"}
WINDOWS=[("narrow",25.,.125),("wide",50.,.25)]
def sha(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def dump(p,x):
    p=Path(p);tmp=p.with_name(p.name+".tmp");tmp.write_text(json.dumps(x,indent=2,default=str)+"\n");tmp.replace(p)
def csv(p,x):
    p=Path(p);tmp=p.with_name(p.name+".tmp");x.to_csv(tmp,index=False,compression="gzip" if p.suffix==".gz" else None);tmp.replace(p)
def read(p):
    if sha(p)!=HASH[p.name]:raise ValueError("Input hash mismatch: "+str(p))
    return pd.read_csv(p)
def say(*x):print(*x,flush=True)
def identities(t):
    if t.empty or not np.isfinite(t.to_numpy(float)).all() or (t[["mass","age","Teff","radius"]]<=0).to_numpy().any():raise ValueError("Invalid track table")
    dg=t.logg-np.log10(100*G.value*M_jup.value*t.mass/(R_jup.value*t.radius)**2)
    dl=t.logL-np.log10(4*np.pi*(R_jup.value*t.radius)**2*sigma_sb.value*t.Teff**4/L_sun.value)
    ok=dg.abs().le(.05)&dl.abs().le(.10)
    if ok.mean()<.95:raise ValueError("Track physical identities fail")
    return t[ok&t.age.le(13.8)].copy()
def table(p,key):
    if key.startswith("SANDee/"):
        with p.open() as f:header=f.readline().strip()
        if header!="# mass_Mjup age_Gyr logL_Lsun Teff_K logg_cgs radius_Rjup":raise ValueError("Unexpected SANDee header")
        t=pd.DataFrame(np.loadtxt(p,comments="#",ndmin=2),columns=COLS)
        if t.age.lt(1.-1e-6).any():raise ValueError("Unexpected SANDee age range")
        return identities(t)
    if key.startswith("Sonora_Bobcat/"):
        lines=p.read_text().splitlines()
        if not lines or lines[0].split()!=["M/Msun","age(Gyr)","log","L/Lsun","Teff(K)","log","g","R/Rsun","log","I"]:raise ValueError("Unexpected Bobcat header")
        rows=[];left=0
        for line in lines[1:]:
            v=line.split()
            if not v:continue
            if len(v)==1:
                if left!=0:raise ValueError("Incomplete Bobcat block")
                left=int(v[0])
                if left<=0:raise ValueError("Invalid Bobcat block count")
            elif len(v)==7 and left>0:
                rows.append([float(x) for x in v[:6]]);left-=1
            else:raise ValueError("Unexpected Bobcat row")
        if left!=0:raise ValueError("Incomplete final Bobcat block")
        t=pd.DataFrame(rows,columns=COLS);t["mass"]*=M_sun.value/M_jup.value;t["radius"]*=R_sun.value/R_jup.value
        return identities(t)
    if key=="ATMO2020/ATMO_CEQ_mass.txt":
        t=ev.table(p,key);return t[t.identity_ok&t.age.le(13.8)][COLS].copy()
    raise ValueError("Unsupported track key")
def mapping(r):
    f=r.family;p=Path(r.path).name
    if f=="SAND":
        z=float(r.metallicity_native);a=float(r.alpha_fe);g=float(r.logg)
        key=f"SANDee/SAND_z{z}_a{a}_mass.txt"
        if not p.startswith(f"SAND_z{z}_a{a}_"):raise ValueError("SAND filename/composition mismatch")
        return key,g,"SAND_SANDEE_AGE_GE_1GYR"
    if f=="Bobcat":
        # The frozen sample has solar metallicity and solar C/O only.
        # Check both local filename and native atmospheric metadata.
        if float(r.metallicity_native)!=0. or not p.endswith("nc_m0.0.gz"):raise ValueError("Bobcat composition not verified")
        return "Sonora_Bobcat/nc+0.0_co1.0_mass",float(np.log10(100*r.gravity_native)),"BOBCAT_MATCHED_SOLAR"
    if f=="ATMO2020_original":
        if not p.endswith("_ceq.fits"):raise ValueError("Original ATMO chemistry not verified")
        return "ATMO2020/ATMO_CEQ_mass.txt",float(r.logg),"ATMO_ORIGINAL_CEQ_MATCHED"
    raise ValueError("Not an added family")
def support(t,T,g):
    out={}
    for label,dt,dg in WINDOWS:
        h=t[(t.Teff-T).abs().le(dt)&(t.logg-g).abs().le(dg)]
        for suffix,v in [("",h),("_age_ge_0p1Gyr",h[h.age.ge(.1)])]:
            k=label+suffix
            out[k+"_n"]=len(v)
            for p in ("mass","age","radius"):
                out[k+"_"+p+"_min"]=float(v[p].min()) if len(v) else np.nan
                out[k+"_"+p+"_max"]=float(v[p].max()) if len(v) else np.nan
    return out
def selftest():
    mass=70.;radius=.9;T=1200.
    g=np.log10(100*G.value*M_jup.value*mass/(R_jup.value*radius)**2)
    lum=np.log10(4*np.pi*(R_jup.value*radius)**2*sigma_sb.value*T**4/L_sun.value)
    with tempfile.TemporaryDirectory() as root:
        p=Path(root)/"s.txt"
        p.write_text("# mass_Mjup age_Gyr logL_Lsun Teff_K logg_cgs radius_Rjup\n"+f"{mass} 2 {lum} {T} {g} {radius}\n")
        t=table(p,"SANDee/test.txt")
        assert support(t,T,g)["narrow_n"]==1
        b=Path(root)/"b.txt"
        b.write_text(" M/Msun age(Gyr) log L/Lsun Teff(K) log g R/Rsun log I\n 1\n"+f"{mass*M_jup.value/M_sun.value} 2 {lum} {T} {g} {radius*R_jup.value/R_sun.value} 49\n")
        t=table(b,"Sonora_Bobcat/test")
        assert np.isclose(t.mass.iloc[0],mass) and np.isclose(t.radius.iloc[0],radius)
        assert support(t,T,g)["wide_n"]==1 and support(t,T+500,g)["wide_n"]==0
        b.write_text(b.read_text().replace("\n 1\n","\n 2\n"))
        try:table(b,"Sonora_Bobcat/test")
        except ValueError:pass
        else:raise AssertionError("Incomplete track block accepted")
    say("PASS: single-row SANDee and Bobcat units, block counts and support windows")
def run(a):
    r=a.bd/"results";root=r/"sed07c_tracks_v1"
    m=read(root/"evolution_model_support.csv.gz");d=read(root/"posterior_draw_track_support.csv.gz")
    aliases=read(root/"evolution_support_all_scenarios.csv")[["candidate_id","scenario","computed_scenario"]]
    evidence=read(r/"sed06a_evidence_v1/candidate_evidence_212.csv")
    temp=read(r/"sed07a_posterior_v1/teff_posterior_all_scenarios_212.csv")
    if sha(root/"table_receipts.json")!=HASH["table_receipts.json"]:raise ValueError("Previous table receipts changed")
    if len(m)!=18011 or m.duplicated(KEY).any() or len(d)!=104960 or d.duplicated(["candidate_id","scenario","draw"]).any() or d.candidate_id.nunique()!=212 or not d.groupby(["candidate_id","scenario"]).size().eq(256).all():raise ValueError("Frozen membership mismatch")
    if len(aliases)!=651 or aliases.duplicated(["candidate_id","scenario"]).any() or len(evidence)!=212 or evidence.candidate_id.nunique()!=212:raise ValueError("Alias/evidence membership")
    prov={"code_sha":sha(Path(__file__)),"input_hashes":HASH,"source_commit":REV,"policy":"add composition-matched tracks; SANDee restricted to published ages >=1 Gyr; discrete windows only"}
    dump(a.out/"provenance.json",prov)
    meta=d[KEY+["family","path","teff_K","metallicity_native","alpha_fe","logg","gravity_native"]].drop_duplicates()
    if len(meta)!=len(m) or meta.duplicated(KEY).any():raise ValueError("Metadata inconsistency")
    todo=meta[meta.family.isin(FAMS)]
    tables={};receipts={};rows=[]
    for i,row in enumerate(todo.itertuples(index=False),1):
        rec={k:getattr(row,k) for k in KEY}
        rec.update(track_status="TABLE_REVIEW",track_role="",table="")
        try:
            key,g,role=mapping(row);rec.update(table=key,track_role=role,logg_cgs=g)
            if key not in tables:
                try:
                    p=ev.get(a,REV,key);t=table(p,key)
                    if t.empty:raise ValueError("No physically valid track rows")
                    tables[key]=(t,None);receipts[key]={"sha256":sha(p),"validated_rows":len(t)}
                except Exception as ex:tables[key]=(None,type(ex).__name__+": "+str(ex))
                say("TABLE",key,"OK" if tables[key][1] is None else tables[key][1])
            t,err=tables[key]
            if err:raise ValueError(err)
            rec.update(support(t,row.teff_K,g))
            rec["track_status"]="NEARBY_TRACK_SAMPLES" if rec["wide_n"]>0 else "NO_NEARBY_TRACK_SAMPLE"
        except Exception as ex:rec.update(reason=type(ex).__name__+": "+str(ex))
        rows.append(rec)
        if i%100==0 or i==len(todo):
            say("MODELS",i,len(todo));dump(a.out/"progress.json",{"phase":"added_tracks","done":i,"total":len(todo)})
    new=pd.DataFrame(rows)
    if len(new)!=len(todo) or new.duplicated(KEY).any():raise ValueError("Added model membership")
    csv(a.out/"added_tracks_audit.csv",new);dump(a.out/"table_receipts.json",receipts)
    if not receipts:raise RuntimeError("No added tables validated")
    # Preserve all older rows, replace track diagnostics only for new families.
    keep=m[~m.family.isin(FAMS)]
    add=todo[KEY+["family","teff_K"]].merge(new,on=KEY,validate="one_to_one")
    m2=pd.concat([keep,add],ignore_index=True)
    if len(m2)!=len(m) or m2.duplicated(KEY).any():raise ValueError("Updated model membership")
    csv(a.out/"extended_model_support.csv.gz",m2)
    basecols=[c for c in d if c not in set(m.columns)-set(KEY+["family","teff_K"]) and not c.startswith(("direct_narrow_","direct_wide_","extended_narrow_","extended_wide_"))]
    x=d[basecols].merge(m2.drop(columns=["family","teff_K"]),on=KEY,validate="many_to_one")
    if len(x)!=len(d) or x.track_status.isna().any():raise ValueError("Missing track status")
    for p in ("direct","extended"):
        for k in ("narrow","wide","wide_age_ge_0p1Gyr"):
            for b in ("min","max"):x[f"{p}_{k}_distance_pc_{b}"]=x[p+"_distance_pc_per_Rjup"]*x[k+"_radius_"+b]
    csv(a.out/"extended_draw_track_support.csv.gz",x)
    rows=[]
    same={"SAME_GRID","BOBCAT_MATCHED_SOLAR","ATMO_ORIGINAL_CEQ_MATCHED","SAND_SANDEE_AGE_GE_1GYR"}
    for (cid,sc),h in x.groupby(["candidate_id","scenario"]):
        wide=h.wide_n.gt(0);direct=h.direct_distance_pc_per_Rjup.notna()
        row=dict(candidate_id=int(cid),computed_scenario=sc,n_draws=len(h),
                 n_matched_family_wide=int((wide&h.track_role.isin(same)).sum()),
                 n_proxy_wide=int((wide&h.track_role.eq("FLAME_SKIMMER_PROXY_FOR_ELF_OWL")).sum()),
                 n_wide=int(wide.sum()),n_narrow=int(h.narrow_n.gt(0).sum()),
                 n_wide_age_ge_0p1Gyr=int(h.wide_age_ge_0p1Gyr_n.gt(0).sum()),
                 n_direct_scale=int(direct.sum()),n_direct_wide_distance_envelope=int((wide&direct).sum()))
        for tag,q in zip(["q025","q16","q50","q84","q975"],np.quantile(h.loc[direct,"direct_distance_pc_per_Rjup"],[.025,.16,.5,.84,.975]) if direct.any() else [np.nan]*5):
            row["distance_pc_per_Rjup_subset_"+tag]=float(q)
        # Envelope of nearby grid points, explicitly not a posterior interval.
        for param in ("mass","age","radius"):
            row["matched_family_wide_"+param+"_min"]=h.loc[wide&h.track_role.isin(same),"wide_"+param+"_min"].min()
            row["matched_family_wide_"+param+"_max"]=h.loc[wide&h.track_role.isin(same),"wide_"+param+"_max"].max()
        rows.append(row)
    s=aliases.merge(pd.DataFrame(rows),on=["candidate_id","computed_scenario"],validate="many_to_one")
    if len(s)!=651:raise ValueError("Scenario membership")
    csv(a.out/"extended_support_all_scenarios.csv",s)
    rich=s[s.scenario.eq("nircam_legacy_review")].copy()
    if len(rich)!=212 or rich.candidate_id.nunique()!=212:raise ValueError("Richest context membership")
    t=temp[temp.scenario.eq("nircam_legacy_review")][["candidate_id","prior","q025","q16","q50","q84","q975"]]
    for prior in ("equal_family_subfamily","equal_grid_row"):
        q=t[t.prior.eq(prior)].drop(columns="prior").rename(columns={k:"Teff_"+prior+"_"+k for k in ("q025","q16","q50","q84","q975")})
        if len(q)!=212:raise ValueError("Missing atmospheric temperature posterior")
        rich=rich.merge(q,on="candidate_id",validate="one_to_one")
    rich=rich.merge(evidence,on="candidate_id",validate="one_to_one")
    if len(rich)!=212:raise ValueError("Final sample membership")
    csv(a.out/"physical_review_catalog_212.csv",rich)
    counts=x.groupby(["family","track_status"]).size().rename("draws").reset_index()
    csv(a.out/"extended_support_by_family.csv",counts)
    errors=int(new.track_status.eq("TABLE_REVIEW").sum())
    return dict(candidates=212,new_models=len(new),new_tables_validated=len(receipts),new_table_review_models=errors,
                new_supported_models=int(new.track_status.eq("NEARBY_TRACK_SAMPLES").sum()),
                richest_context_draws_with_wide_support=int(rich.n_wide.sum()),
                richest_context_sources_any=int(rich.n_wide.gt(0).sum()),
                richest_context_sources_ge_half=int(rich.n_wide.ge(128).sum()),
                richest_context_sources_with_direct_distance_envelope=int(rich.n_direct_wide_distance_envelope.gt(0).sum()),
                note="SANDee is restricted to published ages >=1 Gyr. Nearby-point envelopes are not credible intervals; no new classification, no mass/age posterior.")
def report(a,info):
    dump(a.out/"summary.json",info)
    p=a.out/"review_sed07d_tracks.zip";tmp=p.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
        for f in sorted(a.out.iterdir()):
            if f.is_file() and f.suffix in (".csv",".gz",".json",".txt") and f.name not in ("exit_code.txt",):z.write(f,f.name)
    tmp.replace(p)
def main():
    p=argparse.ArgumentParser();p.add_argument("--bd",type=Path);p.add_argument("--assets",type=Path);p.add_argument("--self-test",action="store_true");a=p.parse_args()
    selftest()
    if a.self_test:return
    if not a.bd or not a.assets:p.error("--bd and --assets required")
    a.out=a.bd/"results/sed07d_extended_tracks_v1";a.out.mkdir(parents=True,exist_ok=True)
    info={"stage":"SED07d","status":"RUNNING"};report(a,info)
    try:info.update(status="COMPLETE_WITH_REVIEW",result=run(a))
    except Exception as exc:
        info.update(status="FAILED",error=type(exc).__name__+": "+str(exc));(a.out/"error.txt").write_text(traceback.format_exc());traceback.print_exc()
    finally:report(a,info);say(json.dumps(info,indent=2))
    if info["status"]=="FAILED":raise SystemExit(1)
if __name__=="__main__":main()
