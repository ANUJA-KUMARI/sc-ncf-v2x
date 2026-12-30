# SC-NCF-V2X

Research codebase for dependence-aware uncertainty and failure-risk estimation
in cooperative vehicle perception (V2X).

## Structure
- `configs/`: reproducibility and experiment settings.
- `data/`: V2V4Real / OPV2V extraction rules; local data are gitignored.
- `src/data/`: Phase 1 parsing, alignment, occlusion, and scene splits.
- `src/marginals/`: Phase 2 Gaussian/Student-t predictors and recalibration.
- `src/diagnostics/`: Phase 3 residual dependence and bootstrap intervals.
- `src/copula/`, `src/fusion/`: Phase 4 copula modeling and risk fusion.
- `src/eval/`: Phase 5 evaluation metrics and plots.
- `notebooks/`: thin Colab wrappers importing implementation from `src/`.
- `tests/`: numerical and modeling unit tests.
- `results/`: paper figures and summary tables.

## Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Finalize TODO/null fields in `configs/config.yaml` before experiments. Record
dataset versions, extraction rules, temporal windows, and split ratios. Split
by scene to avoid leakage.

## Pipeline
1. Extract and align V2V4Real / OPV2V.
2. Train and recalibrate marginal predictors.
3. Diagnose residual dependence and estimate scene-bootstrap intervals.
4. Fit static and SC-NCF neural copulas; fuse joint failure risk.
5. Evaluate coverage, sharpness, NLL, ADE, FDE, and MR.

This is a structural scaffold: implementation is intentionally left for the
corresponding `src/` modules rather than fabricated placeholder algorithms.
