#!/usr/bin/env python3
"""SED00: read-only, bounded asset discovery. No selection, download or fitting."""
import argparse, collections, csv, hashlib, importlib.metadata as md, json, os
from pathlib import Path
import re, shutil, socket, subprocess, sys, time, traceback, tempfile, zipfile

BANDS = ('F115W', 'F150W', 'F277W', 'F444W')
FAMILIES = {'ATMO_2020_or_plus': r'atmo', 'LOWZ': r'lowz', 'SAND': r'\bsand\b|sand_models',
            'Sonora_Bobcat': r'bobcat', 'Sonora_Elf_Owl': r'elf.?owl',
            'Sonora_Flame_Skimmer': r'flame.?skimmer', 'Morley2012': r'morley',
            'EAZY_PEGASE': r'pegase|eazy', 'LePHARE_COSMOS': r'lephare|galaxy_star_models',
            'Salvato09': r'salvato|qso|agn_templates', 'LAGET': r'laget',
            'Other_stellar_or_galaxy': r'phoenix|bt.settl|brown_dwarf_model|sed_models|galaxy_templates|stellar_templates'}
EXACT = {'02_primary_479_F115W_ge2_F444W_gt5.csv', '01_pointlike310_signed_nJy_fluxes_and_corrected_errors_NO_CUT.csv',
         'step12_overall_best_bd_solution.csv', 'step12_all_family_best_fits.csv', 'step12_bd_fit_summary_compact.csv',
         'step12_best_FlameSkimmer.csv', 'step12_best_LOWZ.csv', 'step12_best_SAND.csv', 'step12_candidate_photometry_78.csv',
         'step12_run_manifest.json', 'SED_fitting.ipynb', 'stellar_locus_visual_labels_479.csv', 'monotonic_locus.csv',
         'stellar_locus_clean_with_uncertainty.png', 'bd_step05as_monotonic.py', 'bd_step05as_monotonic_overlay.py',
         'freeze_manifest.json', 'controls_primary.csv', 'candidates_primary_479_NO_CUT.csv', '02_479_v13_COSMOS2025_sersic_Re_crossmatch_NO_CUT.csv'}
EXPECTED = {'controls_primary.csv': 'bba0072b013c01b8d1fed6ad124b911f6708a2529de40d9d75c77ad9fa5cdc78',
            'candidates_primary_479_NO_CUT.csv': '1c69986689c9386a849600f756304ff2218211a08f12a4e554b4a8921e163eb5',
            'monotonic_locus.csv': '1fe9fd5846e9276ddd3e28a405a0a4e6c97ffc121098ec5377015030ed58f8fd',
            'stellar_locus_visual_labels_479.csv': '234feeb34b73c89480e5e742f6221be3dc18890f90798c89ae40ea0eb82d0a32'}
PRUNE = {'.git', '.cache', '__pycache__', 'miniforge3', 'native_images', 'core_images', 'checkpoints', 'node_modules', 'NIRCam_mosaics', 'mosaics', 'site-packages'}


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def family(name):
    return [k for k, pattern in FAMILIES.items() if re.search(pattern, name, re.I)]


def scan(root, depth, limit, seconds, warnings):
    start = time.monotonic(); n = 0
    def error(e): warnings.append(str(e))
    for d, dirs, files in os.walk(root, onerror=error, followlinks=False):
        p = Path(d); level = len(p.relative_to(root).parts)
        dirs[:] = sorted(x for x in dirs if x not in PRUNE and not x.startswith('.') and not (p/x).is_symlink()) if level < depth else []
        for x in sorted(files):
            n += 1
            if n > limit or time.monotonic()-start > seconds:
                warnings.append(f'Scan capped: {root} after {n-1} entries'); return
            yield p/x
        if time.monotonic()-start > seconds:
            warnings.append(f'Scan time capped: {root}'); return


def describe(p):
    row = {'path': str(p), 'exists': p.is_file()}
    if not row['exists']: return row
    row['bytes'] = p.stat().st_size
    if row['bytes'] <= 32*1024**2:
        row['sha256'] = sha(p)
        if p.name in EXPECTED: row['matches_handoff_sha256'] = row['sha256'] == EXPECTED[p.name]
    else: row['sha256_status'] = 'deferred_large_file'
    if p.suffix.lower() == '.csv' and row['bytes'] <= 32*1024**2:
        with p.open(newline='', encoding='utf-8-sig') as f:
            r = csv.reader(f); row['columns'] = next(r, []); row['rows'] = sum(1 for _ in r)
    return row


def catalog(p):
    from astropy.io import fits
    with fits.open(p, memmap=True, lazy_load_hdus=True) as hdus:
        return [{'hdu': i, 'name': h.name, 'rows': h.header.get('NAXIS2'), 'columns':
                 [{'name': c.name, 'format': str(c.format), 'unit': str(c.unit or '')} for c in h.columns]}
                for i,h in enumerate(hdus) if isinstance(h, (fits.BinTableHDU, fits.TableHDU))]


def sample(p):
    r = describe(p) if p.stat().st_size <= 1024**2 else {'path': str(p), 'bytes': p.stat().st_size}
    try:
        if p.suffix.lower() in ('.nc', '.nc4', '.h5', '.hdf5'):
            import h5py
            with h5py.File(p, 'r') as f:
                r['format_metadata'] = {'attrs': {k:str(v)[:500] for k,v in f.attrs.items()}, 'datasets': {}}
                def visit(n,o):
                    if isinstance(o,h5py.Dataset) and len(r['format_metadata']['datasets']) < 40:
                        r['format_metadata']['datasets'][n] = {'shape': o.shape, 'attrs': {k:str(v)[:500] for k,v in o.attrs.items()}}
                f.visititems(visit)
        elif p.suffix.lower() in ('.fits', '.fit'):
            from astropy.io import fits
            with fits.open(p, memmap=True) as f:
                r['format_metadata'] = [dict(hdu=i, header={k:str(h.header[k]) for k in h.header if re.match(r'^(BUNIT|TUNIT|TTYPE|NAXIS|CTYPE|CUNIT|CRVAL|CDELT|TEFF|LOGG|METAL)',k)}) for i,h in enumerate(f)]
        elif p.suffix.lower() in ('.txt','.dat','.sed','.spec','.ascii','.csv','.res','.flx','.mod'):
            with p.open('rb') as f: r['preview'] = f.read(2048).decode('utf-8', 'replace').splitlines()[:8]
    except Exception as e: r['metadata_error'] = str(e)
    return r


def write_json(p, obj): p.write_text(json.dumps(obj, indent=2, default=str)+'\n')


def write_csv(p, rows, fields):
    with p.open('w', newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)


def inventory(a):
    out=a.out; out.mkdir(parents=True,exist_ok=False)
    bd=a.bd; jwst=a.jwst; repo=Path(__file__).resolve().parent
    warnings=[]; summary={'stage':'SED00','status':'failed','gate':'HOLD','host':socket.gethostname(),'python':sys.version,'warnings':warnings,'fitting_performed':False}
    try:
        summary['code_commit']=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip() if (repo/'.git').exists() else 'not_a_git_checkout'
        summary['dependencies']={}
        for name in ('numpy','pandas','astropy','scipy','h5py','netCDF4','xarray','synphot'):
            try: summary['dependencies'][name]=md.version(name)
            except md.PackageNotFoundError: summary['dependencies'][name]='missing'
        base=bd/'data/stellar_locus/results_v1'
        cat=jwst/'Zhenkai/F444W_catalog_update/cosmos_F444W_v13_catalog_v1.fits'
        paths=[cat,bd/'data/02_479_v13_COSMOS2025_sersic_Re_crossmatch_NO_CUT.csv',*(base/x for x in ('controls_primary.csv','candidates_primary_479_NO_CUT.csv','freeze_manifest.json')),*(bd/'scripts'/x for x in ('bd_step05as_monotonic.py','bd_step05as_monotonic_overlay.py'))]
        assets=[describe(p) for p in paths]; write_json(out/'required_assets.json',assets)
        if cat.is_file():
            try:
                schema=catalog(cat); write_json(out/'catalog_schema.json',schema)
                cols={'ID',*(f'{prefix}_{b}' for prefix in ('f','new_e') for b in BANDS)}
                summary['catalog_expected_table_found']=any(x['rows']==3280023 and cols.issubset({c['name'] for c in x['columns']}) for x in schema)
            except Exception as e: warnings.append(f'Catalog schema: {e}')
        else: warnings.append('Authoritative F444W catalog missing at expected path')
        roots=[(bd,8),(jwst,6),(bd.parent,4),(Path('/mnt/bahareh'),3),(Path.home(),3),*( (p,8) for p in a.extra_root)]
        for mount in (Path('/mnt'),Path('/run/media')/Path.home().name,Path('/media')/Path.home().name):
            if mount.is_dir():
                for p in sorted(mount.iterdir()):
                    if p.is_dir() and (family(p.name) or p.name.lower() in ('e_202','my passport','seagate hub')): roots.append((p,3))
        root_info=[]; seen=set(); found=[]; filters=[]; groups={}; locus=[]; samples=[]
        for root,depth in roots:
            info={'root':str(root),'depth':depth,'exists':root.is_dir()}; root_info.append(info)
            if not info['exists']: continue
            info['free_bytes']=shutil.disk_usage(root).free
            for p in scan(root,depth,200000,60,warnings):
                if p in seen or p.is_symlink(): continue
                name=p.name; low=name.lower(); fam=family(str(p.parent)) or family(name)
                isfilter=any(b.lower() in low for b in BANDS) and ('throughput' in low or 'throughput' in str(p.parent).lower() or 'filter' in str(p.parent).lower()) and p.suffix.lower() in ('.txt','.dat','.csv','.ecsv','.res','.fits')
                relevant=name in EXACT or (low.endswith(('.py','.ipynb','.csv','.npz','.parquet','.json','.h5','.fits','.nc')) and re.search(r'sed|synthetic.?phot|step12|model.?grid',low))
                ismodel=bool(fam) and not isfilter and (p.suffix.lower() in ('.fits','.fit','.nc','.nc4','.h5','.hdf5','.txt','.dat','.sed','.spec','.ascii','.flx','.mod','.gz','.zip','.tar','.tgz') or 'spectra' in str(p.parent).lower())
                if not (isfilter or relevant or ismodel): continue
                seen.add(p)
                try:
                    if isfilter: filters.append(sample(p))
                    if relevant:
                        found.append(describe(p))
                        if name=='monotonic_locus.csv' and (p.parent/'summary.json').is_file(): locus.append({'grid':describe(p),'summary':describe(p.parent/'summary.json')})
                    if ismodel:
                        for f in fam:
                            key=(f,str(p.parent)); g=groups.setdefault(key,{'family_hint':f,'directory':str(p.parent),'files':0,'bytes':0,'representatives':[]})
                            g['files']+=1; g['bytes']+=p.stat().st_size
                            if len(g['representatives'])<2: g['representatives'].append(str(p))
                except OSError as e: warnings.append(str(e))
        for g in groups.values():
            if len(samples)<100:
                for p in g['representatives']: samples.append(sample(Path(p)))
        write_json(out/'search_roots.json',root_info); write_json(out/'previous_assets.json',found); write_json(out/'locus_runs.json',locus)
        write_json(out/'representative_metadata.json',samples); write_json(out/'filter_metadata.json',filters)
        write_csv(out/'model_inventory.csv',[{**g,'representatives':json.dumps(g['representatives'])} for g in groups.values()],['family_hint','directory','files','bytes','representatives'])
        write_csv(out/'filter_inventory.csv',[{k:r.get(k,'') for k in ('path','bytes','sha256')} for r in filters],['path','bytes','sha256'])
        summary.update(status='inventory_complete',required_missing=[x['path'] for x in assets if not x['exists']],model_directory_groups=len(groups),filter_files=len(filters),previous_assets=len(found),locus_runs=len(locus),families_not_located=sorted(set(FAMILIES)-{g['family_hint'] for g in groups.values()}))
        summary['limitations']='Filename-based discovery; capped scans and representative metadata only. Units, versions, support and complete grid coverage not certified. No ID-level output.'
    except Exception:
        (out/'error.txt').write_text(traceback.format_exc()); summary['status']='failed'
    finally:
        write_json(out/'summary.json',summary)
        with zipfile.ZipFile(out/'review_sed00.zip','w',zipfile.ZIP_DEFLATED) as z:
            for p in sorted(out.iterdir()):
                if p.is_file() and p.suffix in ('.csv','.json','.txt'): z.write(p,p.name)
        print(json.dumps(summary,indent=2)); print(out/'review_sed00.zip')
    return int(summary['status']=='failed')


def self_test():
    with tempfile.TemporaryDirectory() as t:
        p=Path(t); (p/'LOWZ').mkdir(); f=p/'LOWZ'/'model.txt'; f.write_text('# wavelength\n1 2\n'); warnings=[]
        assert family('LOWZ')==['LOWZ']; assert list(scan(p,2,10,10,warnings))==[f]
        assert describe(f)['sha256']==hashlib.sha256(f.read_bytes()).hexdigest(); assert sample(f)['preview'][0]=='# wavelength'
        assert not describe(p/'absent')['exists']; assert not warnings
    print('SED00 self-test passed')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--self-test',action='store_true'); p.add_argument('--bd',type=Path); p.add_argument('--jwst',type=Path); p.add_argument('--out',type=Path); p.add_argument('--extra-root',type=Path,action='append',default=[]); a=p.parse_args()
    if a.self_test: self_test()
    elif not all((a.bd,a.jwst,a.out)): p.error('--bd, --jwst and --out are required')
    else: sys.exit(inventory(a))
