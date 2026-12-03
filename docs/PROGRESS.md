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
