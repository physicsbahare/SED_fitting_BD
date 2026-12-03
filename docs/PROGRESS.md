# Progress

## SED00 — 2026-12-03

Status: inventory code committed; live vertecs execution and review pending. Gate: HOLD. No candidate selection, fitting, ML training or downloads.

- Initial repository was empty, public, default branch main; README initialized on main and dedicated `zhenkai-sed` branch created.
- Script commit: `b9f4658fbfb6559b92a871614cf12acad398066c`; Git blob `318ee8e41dc9ba9975875bab5d980e36251ab536` verified against locally tested source.
- Tests: built-in self-test passed; synthetic directory inventory (LOWZ, a throughput, missing expected catalog, private label table, valid ZIP, HOLD gate) passed. Actual server FITS/NetCDF schemas and grid coverage not tested; local astropy absent. No server execution claimed.
- Run: `python bd_sed00_inventory.py --self-test` then `python bd_sed00_inventory.py --bd "$BD" --jwst "$JWST" --out "$RUN"` in the existing phd environment on vertecs. Use a fresh result directory and pinned checkout.
- Discovery is bounded and heuristic. A missing family is not proven absent. Full hashes of large inputs, format/units, official references, coverage and grid validation remain pending; do not treat inventory_complete as a fitting approval. Repository does not contain private IDs, labels, plots or raw survey data.
- Handoff archive checksums verified. Old morphology manifest disagrees with transferred file hashes; archived and server measurement counts differ. Frozen morphology remains unchanged; reconcile exact assets before SED01. The archive is not live server photometry.
- Next gate: inspect returned private review_sed00.zip, resolve paths and frozen assets, then SED01 only. Do not publish unreviewed server inventory or unpublished candidate data.

## SED00 — returned inventory reviewed

- Reported host vertecs, pinned revision `7aad73f5564ec30f2d499a6a1a1ba0daa03c3a59`, status inventory_complete, HOLD, no fitting, no reported warnings. Review ZIP passed CRC check.
- Authoritative F444W FITS table: 3,280,023 rows, 285 columns; four signed flux columns declare nJy; corrected error columns exist but have blank FITS units (verify in SED03). All seven explicitly required assets present. Master and morphology tables each have 479 rows; ID uniqueness/matching not tested by SED00. Control, morphology and 300-row locus grid hashes match handoff expectations. Standalone frozen label table not located; master contains visual_label and morphology table contains comparison_visual_label; verify against archived labels by exact ID before selection. Old manifest discrepancy remains.
- Detected model assets: ATMO2020 (23 FITS files), ATMO2020++ archives, LOWZ (8,402 extracted files), Elf Owl (eight extracted groups of 3,603 files each plus archives), Flame Skimmer archives/assets. No throughput files detected; EAZY/PEGASE, LAGET, Morley2012, SAND, Salvato09 and Bobcat not located by this bounded scan. LePHARE-labelled COSMOS-Web archive (~151 GB) is not established as a reusable template library; do not extract blindly. Broad path regex double-counted model folders under Other_stellar_or_galaxy; 29 groups are not 29 distinct libraries. Prior exact Step12 outputs not found. NetCDF4 and synphot absent; h5py/xarray present. No blanket upgrades.
- Proposed (not frozen) galaxy comparison: LePHARE COSMOS library, EAZY FSPS templates, and a compact physically motivated CIGALE-generated grid (e.g. BC03 with nebular and attenuation modules); use common signed-flux likelihood and fixed single-template normalization for primary comparison. Native EAZY template combinations or native CIGALE fits may be separately reported as sensitivity tests, not assumed identical likelihood/model flexibility. AGN Salvato and normal stellar libraries separately. Freeze grid settings before fitting, after SED01 and SED02 validation. References: https://cigale.lam.fr/ ; https://doi.org/10.1051/0004-6361/202555799 ; https://doi.org/10.1051/0004-6361/202243088 .
- Gate remains HOLD; no candidate selection or fitting performed. Raw review ZIP retained off public GitHub; aggregate results only recorded here.
