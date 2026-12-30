# Data preparation

Datasets: V2V4Real and OPV2V. Raw downloads and temporary streaming extracts
belong in `data/raw/`; processed Parquet tables and split manifests belong in
`data/processed/`. Both directories are gitignored.

## Extraction rules
- Record dataset release/version and source URL.
- Preserve scene, agent, timestamp, and frame identifiers.
- Parse YAML/metadata and log malformed or excluded records with reasons.
- Align agents by timestamp using the tolerance frozen in `configs/config.yaml`.
- Compute occlusion/visibility from source annotations; document the exact rule.
- Split by scene, not frame, to prevent leakage.
- Save deterministic `splits.json` with scene IDs and seed.
- Keep raw data unchanged; write derived tables to processed Parquet.

Finalize dataset-specific field mappings and schema against the selected releases.
