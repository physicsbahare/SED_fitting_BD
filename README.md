# SED fitting: Zhen-Kai F444W v13

This repository records the comparative SED screening workflow. The approved monotonic morphology boundary is frozen; no morphology retraining or threshold tuning is in scope.

SED00 is read-only inventory. SED01–SED05 remain gated on the actual server inventory. No fitting, model downloads or candidate selection has been performed here.

Public repository: do not commit unpublished source IDs, labels, coordinates, per-object SEDs, credentials, model grids or raw survey data. Keep server inventories and review archives private until explicitly reviewed.

The repository is initialized on its configured default branch; subsequent development uses a dedicated workflow branch.

## SED00 — inventory

Run `python bd_sed00_inventory.py --self-test` and then `python bd_sed00_inventory.py --bd "$BD" --jwst "$JWST" --out "$RUN"` from a clean, pinned checkout on vertecs (`phd`). The output path must not exist. Optional `--extra-root` adds a known model directory to the bounded search. The script produces `review_sed00.zip`, including `summary.json`, required assets, catalog schema (FITS headers only), search roots/free space, previous assets, model/filter inventories, representative metadata and frozen locus run inventory. No data is modified or downloaded. The gate remains HOLD even when discovery completes. Review all warnings, missing paths and provenance before proceeding. Do not push the raw review ZIP to this public repository.

See [progress](docs/PROGRESS.md) for the current status and tested script revision.
