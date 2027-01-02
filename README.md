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

## Frozen artifact schema

Expected `predictions.parquet` columns:

`dataset, split, scene_id, frame_id, target_id, sender_id, n_senders, coord, horizon_t, y_true, y_mu, y_sigma, y_nu, d_i, rel_angle_ij, occ_ratio_i, traffic_density`

### Field definitions and conventions

| Field | Definition |
|---|---|
| `dataset` | Dataset identifier. Use the canonical dataset key from the configuration (currently `v2v4real` or `opv2v`). |
| `split` | Scene-level data partition. Allowed values are `train_marginal`, `copula_train_diag`, `val`, and `test`, matching `configs/config.yaml`. A scene must belong to exactly one split. |
| `scene_id` | Stable identifier of the source driving scene. |
| `frame_id` | Identifier of the prediction-origin frame within the scene. |
| `target_id` | Stable identifier of the vehicle whose future trajectory is being predicted. |
| `sender_id` | Stable identifier of the cooperating vehicle/sender supplying the prediction or observation. |
| `n_senders` | Number of valid cooperating senders associated with the target and prediction-origin frame after timestamp alignment and filtering. |
| `coord` | Coordinate component: `x` or `y`. Both components use the same scene-level metric coordinate frame; do not mix coordinate frames within a record group. |
| `horizon_t` | Elapsed forecast time in seconds after the prediction-origin frame. It is positive and no greater than the configured prediction duration (currently 3.0 s). |
| `y_true` | Ground-truth target coordinate at `horizon_t`, in metres. |
| `y_mu` | Predicted marginal location parameter (mean/location) for that coordinate, in metres. |
| `y_sigma` | Positive Student-t scale parameter (s), in metres. It is **not** the Student-t standard deviation. |
| `y_nu` | Student-t degrees-of-freedom parameter, with `nu > 2` for finite variance. For a Gaussian marginal, store `NaN` to indicate that degrees of freedom do not apply. |
| `d_i` | Euclidean distance in metres between the target and sender (i), measured at the prediction-origin frame in the shared scene coordinate frame. |
| `rel_angle_ij` | Signed relative bearing in radians from target (i)'s heading direction to the line of sight from target (i) to sender (j), wrapped to ([-pi, pi]). Store one value per target–sender pair; do not average angles across senders. |
| `occ_ratio_i` | Fraction of the target's 2D footprint occluded from sender (i)'s viewpoint at the prediction-origin frame: occluded target-footprint area divided by total target-footprint area. It lies in ([0,1]). If the source annotations cannot support this calculation, store `NaN` and record the reason rather than substituting an estimate. |
| `traffic_density` | Number of annotated vehicles per square metre in the defined local scene region at the prediction-origin frame. The region must be fixed and identical across samples; record its geometry in the dataset-preparation documentation. |

### Residual convention

For each coordinate and forecast horizon, define the raw prediction residual as

[
e_i = y_{\text{true},i} - y_{\mu,i}.
]

For a Student-t marginal, define the standardized residual as

[
z_i = \frac{e_i}{y_{\sigma,i}}.
]

Here (y_{\sigma,i}) is the Student-t **scale**, not its standard deviation. Apply this same sign convention consistently in diagnostics, marginal calibration, and copula fitting.

### Data types and missing values

- Identifiers (`scene_id`, `frame_id`, `target_id`, `sender_id`) retain their source identity; do not convert identifiers to floating-point values.
- `n_senders` is a non-negative integer. `coord` and `split` are categorical strings.
- `horizon_t`, `y_true`, `y_mu`, `y_sigma`, `y_nu`, `d_i`, `rel_angle_ij`, `occ_ratio_i`, and `traffic_density` are numeric.
- Missing or inapplicable numeric values use `NaN`; do not use zero as a missing-value marker.
- `y_sigma` must be finite and strictly positive for every fitted marginal row. Values of `y_nu` must be finite and greater than 2 for Student-t rows.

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
