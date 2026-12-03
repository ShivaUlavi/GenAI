# DataScienceAgentV2 — Phase 2D Benchmark Summary

## Aggregate Metrics by Configuration

| Mode (Coder / Critic) | Runs | Pass@1 | Overall Success | Post-Retry Recovery | AST Catch Rate | Local Offload | Mean Δ vs FLAML | Avg Local J | Avg Cloud Reasoning Tok |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `hybrid` / `ast_only` | 15 | 0.0% | 100.0% | 100.0% | 93.3% | 0.0% | -0.0073 | 4432.7 J | 2559 |

## Per-Dataset Results

| Dataset | Task | Mode | Succeeded | Retries | AST Catches | Local Only | Metric | Agent | FLAML | Δ | Local J | Wall (s) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `Diabetes_Missing_Data.csv` | binary_classification | `hybrid/ast_only` | True | 1 | 1 | False | ROC-AUC | 0.8070 | 0.8087 | -0.0017 | 3279.5 | 109.8 |
| `openml_credit_g.csv` | binary_classification | `hybrid/ast_only` | True | 1 | 1 | False | ROC-AUC | 0.7746 | 0.7367 | +0.0379 | 4122.4 | 153.7 |
| `openml_breast_w.csv` | binary_classification | `hybrid/ast_only` | True | 1 | 1 | False | ROC-AUC | 0.9916 | 0.9903 | +0.0013 | 4018.9 | 150.7 |
| `openml_wdbc.csv` | binary_classification | `hybrid/ast_only` | True | 1 | 1 | False | ROC-AUC | 0.9944 | 0.9950 | -0.0006 | 4030.0 | 150.1 |
| `openml_blood_transfusion.csv` | binary_classification | `hybrid/ast_only` | True | 1 | 1 | False | ROC-AUC | 0.7485 | 0.7366 | +0.0119 | 2870.1 | 101.5 |
| `openml_ilpd.csv` | binary_classification | `hybrid/ast_only` | True | 1 | 1 | False | ROC-AUC | 0.6386 | 0.6928 | -0.0542 | 2988.2 | 106.3 |
| `openml_qsar_biodeg.csv` | binary_classification | `hybrid/ast_only` | True | 1 | 1 | False | ROC-AUC | 0.9356 | 0.9211 | +0.0145 | 3707.4 | 127.3 |
| `openml_tic_tac_toe.csv` | binary_classification | `hybrid/ast_only` | True | 1 | 1 | False | ROC-AUC | 0.9968 | 1.0000 | -0.0032 | 3870.4 | 159.3 |
| `openml_banknote.csv` | binary_classification | `hybrid/ast_only` | True | 1 | 1 | False | ROC-AUC | 0.9998 | 1.0000 | -0.0002 | 3513.2 | 122.8 |
| `openml_credit_approval.csv` | binary_classification | `hybrid/ast_only` | True | 1 | 1 | False | ROC-AUC | 0.9538 | 0.9667 | -0.0129 | 2954.0 | 98.2 |
| `openml_spambase.csv` | binary_classification | `hybrid/ast_only` | True | 1 | 1 | False | ROC-AUC | 0.9845 | 0.9870 | -0.0025 | 4538.8 | 150.4 |
| `openml_vehicle.csv` | multiclass_classification | `hybrid/ast_only` | True | 1 | 1 | False | F1 | 0.7639 | 0.7882 | -0.0243 | 4116.7 | 143.0 |
| `openml_cmc.csv` | multiclass_classification | `hybrid/ast_only` | True | 1 | 0 | False | F1 | 0.5058 | 0.5776 | -0.0718 | 4346.4 | 148.0 |
| `openml_steel_plates.csv` | multiclass_classification | `hybrid/ast_only` | True | 1 | 1 | False | F1 | 0.8227 | 0.7978 | +0.0249 | 11300.3 | 356.1 |
| `california_housing.csv` | regression | `hybrid/ast_only` | True | 1 | 1 | False | R2 | 0.8236 | 0.8516 | -0.0280 | 6834.7 | 210.9 |
