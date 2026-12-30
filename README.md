# SC-NCF: Scene-Conditioned Neural Copula Fusion

Modular codebase for calibrating and fusing cooperative V2X trajectory forecasts
under scene-dependent cross-sender error dependence (IJCNN 2027 target).

## Storage rule
- **GitHub:** code in `src/`, configs, thin Colab runners, tests, and summary CSVs.
- **Shared Google Drive (`sc_ncf_shared/`):** extracted Parquet datasets,
  `splits.json`, checkpoints (`.pt`), and raw logs.

## Frozen artifact schema
Expected `predictions.parquet` columns:

`dataset, split, scene_id, frame_id, target_id, sender_id, n_senders, coord, horizon_t, y_true, y_mu, y_sigma, y_nu, d_i, rel_angle_ij, occ_ratio_i, traffic_density`

## Team workflow
- **Person A (`feat/data-marginals`):** `src/data/`, `src/marginals/`, external anchors.
- **Person B (`feat/copula-eval`):** `src/diagnostics/`, `src/copula/`,
  `src/fusion/`, `src/eval/`, `tests/`.
- Do not push raw data, model weights, or unstripped large notebook outputs to `main`.
- Keep notebooks thin: implementation belongs in importable `src/` modules.

## Quick start in Colab
1. Mount Google Drive at `/content/drive`.
2. Clone this repository and install `requirements.txt`.
3. Add the repository root to `sys.path` and import modules, e.g.
   `from src.copula import ...`.

Shared Drive root configured in `configs/config.yaml`:
`/content/drive/MyDrive/sc_ncf_shared`.
