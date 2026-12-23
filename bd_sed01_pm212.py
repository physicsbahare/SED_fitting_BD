#!/usr/bin/env python3
"""SED01: freeze the already selected PM212 sample, extract signed v13 fluxes,
and refresh the local SED asset inventory. No fitting, downloads or new cuts.
All ID-level outputs remain private on vertecs.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import traceback
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits

BANDS = ("F115W", "F150W", "F277W", "F444W")
PM_FIRST_SHA = "d5019dd31fbf79ec9dd56c42796d05471e12c3db79925ba19afddf7848b6d391"
PM_JOINT_SHA = "ad267285ae7f49a9f0aed05d17a8cd170ce6acb3971c947acf87b43d04f63c63"
SAMPLE_SHA = "87c353966c8b9b5f661a73a012a4d0394fa284557106e506e35e53c6127645f9"
MASTER_SHA = "1c988534ce895a245a7e8fd73c8a4a3b5b602708048dcd9c32cb24b5e2f664de"

def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()

def digest(ids):
    return hashlib.sha256(("".join(f"{int(i)}\n" for i in sorted(ids))).encode()).hexdigest()

def read_ids(path, col):
    d = pd.read_csv(path, dtype={col: "int64"})
    if d[col].isna().any() or d[col].duplicated().any():
        raise ValueError(f"Nonunique or missing IDs in {path}")
    return d

def assert_hash(p, expected):
    actual = sha(p)
    if actual != expected:
        raise ValueError(f"Reviewed input hash mismatch: {p}; observed {actual}")
    return actual

def valid_phot(f, e):
    return np.isfinite(f) & np.isfinite(e) & (e > 0)

def aic(chi2, k, n):
    """Common known-variance Gaussian likelihood, up to shared constant.
    k must be frozen/documented from the full searched model specification.
    AICc undefined when n <= k+1; never silently replace with AIC.
    """
    if k < 1 or n < 1:
        raise ValueError("Invalid parameter/data count")
    v = chi2 + 2*k
    return v, v + 2*k*(k+1)/(n-k-1) if n > k+1 else np.nan

def self_test():
    f = np.array([-2., 0., 1., np.nan, 4.])
    e = np.array([1., 2., 0., 1., np.inf])
    assert valid_phot(f, e).tolist() == [True, True, False, False, False]
    assert aic(4., 1, 4) == (6., 8.)
    assert np.isnan(aic(4., 3, 4)[1])
    assert digest([2, 9007199254740993]) == digest([9007199254740993, 2])
    print("SED01 signed flux, integer ID and AIC arithmetic tests passed", flush=True)

def write_json(p, obj):
    p.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")

def finite_stats(v):
    a = np.asarray(v, float)
    a = a[np.isfinite(a)]
    return dict(n=len(a), min=float(a.min()) if len(a) else None,
                median=float(np.median(a)) if len(a) else None,
                max=float(a.max()) if len(a) else None)

def extract(a, info):
    first = a.bd/"results/pm212_measurements_v1/PM212_cached_screen.csv"
    joint = a.bd/"results/pm212_joint_all_v1/PM212_joint_all.csv"
    master = a.bd/"data/02_479_v13_COSMOS2025_sersic_Re_crossmatch_NO_CUT.csv"
    cat = a.jwst/"Zhenkai/F444W_catalog_update/cosmos_F444W_v13_catalog_v1.fits"
    info["hashes"] = {str(first): assert_hash(first, PM_FIRST_SHA),
                      str(joint): assert_hash(joint, PM_JOINT_SHA),
                      str(master): assert_hash(master, MASTER_SHA)}
    p = read_ids(first, "candidate_id")
    j = read_ids(joint, "candidate_id")
    m = read_ids(master, "ID")
    ids = np.sort(j.candidate_id.to_numpy(dtype=np.int64))
    if len(ids) != 212 or digest(ids) != SAMPLE_SHA or set(ids) != set(p.candidate_id):
        raise ValueError("Frozen PM212 membership mismatch")
    if len(m) != 479 or not set(ids).issubset(set(m.ID)):
        raise ValueError("Master membership mismatch")
    labels = m.set_index("ID").loc[ids, "visual_label"]
    if not labels.eq("point_like").all():
        raise ValueError("Unexpected frozen visual label")
    info["sample_sha256"] = digest(ids)
    info["n_candidates"] = len(ids)
    info["pm_status_counts"] = {str(k): int(v) for k,v in j.gls_status.value_counts().items()}
    st = cat.stat()
    info["catalog"] = {"path": str(cat), "bytes": st.st_size, "mtime_ns": st.st_mtime_ns}
    want = ["ID", "RA", "Dec", "skycoord.ra", "skycoord.dec",
            *[f"{prefix}_{b}" for b in BANDS for prefix in ("f", "e", "new_e")]]
    with fits.open(cat, memmap=True) as h:
        tab = h[1]
        if len(tab.data) != 3280023 or len(tab.columns) != 285 or not set(want).issubset(tab.columns.names):
            raise ValueError("Authoritative F444W catalog schema differs from reviewed SED00")
        allids = np.array(tab.data["ID"], dtype=np.int64)
        hit = np.flatnonzero(np.isin(allids, ids))
        if len(hit) != 212 or len(np.unique(allids[hit])) != 212:
            raise ValueError("Missing or duplicate target ID in F444W catalog")
        order = hit[np.argsort(allids[hit])]
        if not np.array_equal(allids[order], ids):
            raise ValueError("Incorrect FITS row association")
        d = pd.DataFrame({"candidate_id": ids})
        for c in want[1:]:
            d[c] = np.asarray(tab.data[c][order], dtype=np.float64)
        optional = ["use_aper", "mag_F444W", "mag_auto", "MAG_AUTO",
                    "bad_pixel_lw_flag", "artifacts_near_badpixels_flag",
                    "combined_artifact_flag", "low_snr_flag", "flag"]
        for c in optional:
            if c in tab.columns.names:
                d[c] = np.array(tab.data[c][order], dtype=float)
        cols = [{"name": c, "unit": tab.columns[c].unit or "",
                 "format": str(tab.columns[c].format),
                 "null": str(tab.columns[c].null)} for c in want]
    pd.DataFrame(cols).to_csv(a.out/"photometry_schema.csv", index=False)
    units = {q["name"]: q["unit"] for q in cols}
    if any(units[f"f_{b}"].lower() != "njy" for b in BANDS):
        raise ValueError("Unexpected catalog flux units")
    if any(units[f"new_e_{b}"].lower() not in ("", "njy") for b in BANDS):
        raise ValueError("Unexpected corrected error units")
    if not np.isfinite(d[["RA","Dec"]]).all().all():
        raise ValueError("Invalid target coordinates")
    if not np.allclose(d.RA,d["skycoord.ra"],rtol=0,atol=1e-9) or not np.allclose(d.Dec,d["skycoord.dec"],rtol=0,atol=1e-9):
        raise ValueError("Coordinate columns disagree")
    rows, qc, comparison = [], [], []
    original = m.set_index("ID").loc[ids]
    for b in BANDS:
        for prefix in ("f","new_e"):
            col=f"{prefix}_{b}"
            x=d[col].to_numpy(float); y=original[col].to_numpy(float)
            agree=np.isclose(x,y,rtol=1e-8,atol=1e-8,equal_nan=True)
            finite=np.isfinite(x)&np.isfinite(y)
            comparison.append(dict(column=col,n_agree=int(agree.sum()),n_disagree=int((~agree).sum()),max_abs_difference=float(np.max(np.abs(x[finite]-y[finite]))) if finite.any() else None))
    write_json(a.out/"master_photometry_comparison.json",comparison)
    info["master_photometry_disagreements"]=sum(q["n_disagree"] for q in comparison)
    for b in BANDS:
        f = d[f"f_{b}"].to_numpy(float)
        e = d[f"new_e_{b}"].to_numpy(float)
        raw = d[f"e_{b}"].to_numpy(float)
        ok = valid_phot(f, e)
        # Finite signed fluxes including non-detections are retained. Unit
        # provenance and any documented sentinel must be reviewed before fitting.
        eff = np.hypot(e, .05*np.abs(f))
        d[f"provisional_valid_{b}"] = ok
        d[f"proposed_sigma_eff_{b}"] = np.where(ok,eff,np.nan)
        for i,cid in enumerate(ids):
            rows.append(dict(candidate_id=int(cid),band=b,flux_njy=f[i],
                             corrected_error_catalog=e[i],raw_error_njy=raw[i],
                             proposed_sigma_eff_njy=eff[i] if ok[i] else np.nan,
                             provisional_valid=bool(ok[i])))
        good = ok & np.isfinite(raw) & (raw > 0)
        ratio = e[good]/raw[good]
        qc.append(dict(band=b,n_valid=int(ok.sum()),n_negative=int((ok&(f<0)).sum()),
                       n_zero=int((ok&(f==0)).sum()),n_invalid=int((~ok).sum()),
                       flux=finite_stats(f),corrected_error=finite_stats(e),
                       raw_error=finite_stats(raw),corrected_raw_ratio=finite_stats(ratio),
                       exact_flux_minus99=int((f==-99).sum()),
                       exact_flux_minus999=int((f==-999).sum()),
                       corrected_error_unit=units[f"new_e_{b}"]))
    d["n_provisional_bands"] = d[[f"provisional_valid_{b}" for b in BANDS]].sum(axis=1)
    d.to_csv(a.out/"sed_selected_212.csv", index=False)
    pd.DataFrame(rows).to_csv(a.out/"photometry_long_212.csv", index=False)
    j.to_csv(a.out/"pm_context_212.csv",index=False)
    write_json(a.out/"photometry_qc.json", qc)
    info["provisional_band_counts"] = {str(k):int(v) for k,v in d.n_provisional_bands.value_counts().items()}
    info["error_unit_review_required"] = any(not units[f"new_e_{b}"] for b in BANDS)
    info["photometry_status"] = "EXTRACTED_PENDING_UNIT_SENTINEL_REVIEW"
    info["photometry_sha256"] = sha(a.out/"photometry_long_212.csv")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bd", type=Path)
    p.add_argument("--jwst",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--extra-root",action="append",type=Path,default=[])
    p.add_argument("--self-test",action="store_true")
    a = p.parse_args()
    self_test()
    if a.self_test: return 0
    if not all((a.bd,a.jwst,a.out)): p.error("bd, jwst, out required")
    a.out.mkdir(parents=True,exist_ok=False)
    repo=Path(__file__).resolve().parent
    info=dict(stage="SED01_PM212",status="FAILED",gate="HOLD",fitting_performed=False,
              code_commit=subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True).strip(),
              note="Frozen sample; no new morphology or PM cut. Corrected error units and 5% floor to validate. AIC parameter policy not yet frozen.")
    rc=1
    try:
        extract(a,info)
        # Reuse existing bounded inventory, no bulk spectra loading.
        cmd=[sys.executable,str(repo/"bd_sed00_inventory.py"),"--bd",str(a.bd),"--jwst",str(a.jwst),"--out",str(a.out/"inventory")]
        for root in a.extra_root: cmd.extend(["--extra-root",str(root)])
        ret=subprocess.run(cmd,check=False)
        inv=json.loads((a.out/"inventory/summary.json").read_text())
        info["inventory"]=inv
        if ret.returncode or inv.get("status")!="inventory_complete":
            raise ValueError("Model inventory failed; see inventory diagnostics")
        info["status"]="EXTRACTION_AND_INVENTORY_COMPLETE"
        rc=0
    except Exception:
        (a.out/"error.txt").write_text(traceback.format_exc())
        print(traceback.format_exc(),flush=True)
    finally:
        write_json(a.out/"summary.json",info)
        with zipfile.ZipFile(a.out/"review_sed01_pm212.zip","w",zipfile.ZIP_DEFLATED) as z:
            for f in sorted(a.out.rglob("*")):
                if f.is_file() and f.suffix in (".csv",".json",".txt"):
                    z.write(f,str(f.relative_to(a.out)))
        print(json.dumps(info,indent=2),flush=True)
    return rc

if __name__=="__main__":
    sys.exit(main())
