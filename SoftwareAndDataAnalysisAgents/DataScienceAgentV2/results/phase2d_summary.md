# DataScienceAgentV2 — Phase 2D Benchmark Summary

## Aggregate Metrics by Configuration

| Mode (Coder / Critic) | Runs | Pass@1 | Overall Success | Post-Retry Recovery | AST Catch Rate | Local Offload | Mean Δ vs FLAML | Avg Local J | Avg Cloud Reasoning Tok |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cloud` / `ast_only` | 15 | 100.0% | 100.0% | 100.0% | 0.0% | 0.0% | -0.0049 | 1132.1 J | 1956 |
| `hybrid` / `ast_only` | 15 | 66.7% | 100.0% | 100.0% | 0.0% | 66.7% | -0.0049 | 2131.8 J | 345 |

## Per-Dataset Results

| Dataset | Task | Mode | Succeeded | Retries | AST Catches | Local Only | Metric | Agent | FLAML | Δ | Local J | Wall (s) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `Diabetes_Missing_Data.csv` | binary_classification | `hybrid/ast_only` | True | 0 | 0 | True | ROC-AUC | 0.8169 | 0.8087 | +0.0082 | 2004.1 | 63.7 |
| `openml_credit_g.csv` | binary_classification | `hybrid/ast_only` | True | 1 | 0 | False | ROC-AUC | 0.7608 | 0.7367 | +0.0241 | 2287.7 | 79.1 |
| `openml_breast_w.csv` | binary_classification | `hybrid/ast_only` | True | 0 | 0 | True | ROC-AUC | 0.9916 | 0.9903 | +0.0013 | 1543.9 | 46.0 |
| `openml_wdbc.csv` | binary_classification | `hybrid/ast_only` | True | 0 | 0 | True | ROC-AUC | 0.9964 | 0.9950 | +0.0014 | 1406.8 | 43.4 |
| `openml_blood_transfusion.csv` | binary_classification | `hybrid/ast_only` | True | 1 | 0 | False | ROC-AUC | 0.7403 | 0.7366 | +0.0037 | 2026.1 | 67.6 |
| `openml_ilpd.csv` | binary_classification | `hybrid/ast_only` | True | 1 | 0 | False | ROC-AUC | 0.6538 | 0.6928 | -0.0390 | 1793.4 | 63.1 |
| `openml_qsar_biodeg.csv` | binary_classification | `hybrid/ast_only` | True | 0 | 0 | True | ROC-AUC | 0.9356 | 0.9211 | +0.0145 | 1616.1 | 52.1 |
| `openml_tic_tac_toe.csv` | binary_classification | `hybrid/ast_only` | True | 1 | 0 | False | ROC-AUC | 0.9968 | 1.0000 | -0.0032 | 1871.4 | 65.9 |
| `openml_banknote.csv` | binary_classification | `hybrid/ast_only` | True | 0 | 0 | True | ROC-AUC | 0.9999 | 1.0000 | -0.0001 | 1377.8 | 44.4 |
| `openml_credit_approval.csv` | binary_classification | `hybrid/ast_only` | True | 1 | 0 | False | ROC-AUC | 0.9406 | 0.9667 | -0.0261 | 1881.0 | 61.6 |
| `openml_spambase.csv` | binary_classification | `hybrid/ast_only` | True | 0 | 0 | True | ROC-AUC | 0.9845 | 0.9870 | -0.0025 | 2748.6 | 84.4 |
| `openml_vehicle.csv` | multiclass_classification | `hybrid/ast_only` | True | 0 | 0 | True | F1 | 0.7701 | 0.7882 | -0.0181 | 1925.5 | 61.7 |
| `openml_cmc.csv` | multiclass_classification | `hybrid/ast_only` | True | 0 | 0 | True | F1 | 0.5613 | 0.5776 | -0.0163 | 1616.1 | 51.1 |
| `openml_steel_plates.csv` | multiclass_classification | `hybrid/ast_only` | True | 0 | 0 | True | F1 | 0.8227 | 0.7978 | +0.0249 | 4676.0 | 142.5 |
| `california_housing.csv` | regression | `hybrid/ast_only` | True | 0 | 0 | True | R2 | 0.8058 | 0.8516 | -0.0458 | 3202.1 | 99.0 |
| `Diabetes_Missing_Data.csv` | binary_classification | `cloud/ast_only` | True | 0 | 0 | False | ROC-AUC | 0.8169 | 0.8087 | +0.0082 | 967.1 | 35.5 |
| `openml_credit_g.csv` | binary_classification | `cloud/ast_only` | True | 0 | 0 | False | ROC-AUC | 0.7608 | 0.7367 | +0.0241 | 749.8 | 32.6 |
| `openml_breast_w.csv` | binary_classification | `cloud/ast_only` | True | 0 | 0 | False | ROC-AUC | 0.9916 | 0.9903 | +0.0013 | 609.5 | 30.8 |
| `openml_wdbc.csv` | binary_classification | `cloud/ast_only` | True | 0 | 0 | False | ROC-AUC | 0.9964 | 0.9950 | +0.0014 | 688.8 | 30.4 |
| `openml_blood_transfusion.csv` | binary_classification | `cloud/ast_only` | True | 0 | 0 | False | ROC-AUC | 0.7403 | 0.7366 | +0.0037 | 507.8 | 24.8 |
| `openml_ilpd.csv` | binary_classification | `cloud/ast_only` | True | 0 | 0 | False | ROC-AUC | 0.6538 | 0.6928 | -0.0390 | 806.6 | 34.2 |
| `openml_qsar_biodeg.csv` | binary_classification | `cloud/ast_only` | True | 0 | 0 | False | ROC-AUC | 0.9356 | 0.9211 | +0.0145 | 945.4 | 33.4 |
| `openml_tic_tac_toe.csv` | binary_classification | `cloud/ast_only` | True | 0 | 0 | False | ROC-AUC | 0.9968 | 1.0000 | -0.0032 | 700.5 | 28.7 |
| `openml_banknote.csv` | binary_classification | `cloud/ast_only` | True | 0 | 0 | False | ROC-AUC | 0.9999 | 1.0000 | -0.0001 | 743.5 | 28.0 |
| `openml_credit_approval.csv` | binary_classification | `cloud/ast_only` | True | 0 | 0 | False | ROC-AUC | 0.9406 | 0.9667 | -0.0261 | 859.0 | 33.3 |
| `openml_spambase.csv` | binary_classification | `cloud/ast_only` | True | 0 | 0 | False | ROC-AUC | 0.9845 | 0.9870 | -0.0025 | 1130.0 | 40.1 |
| `openml_vehicle.csv` | multiclass_classification | `cloud/ast_only` | True | 0 | 0 | False | F1 | 0.7701 | 0.7882 | -0.0181 | 1104.8 | 43.9 |
| `openml_cmc.csv` | multiclass_classification | `cloud/ast_only` | True | 0 | 0 | False | F1 | 0.5613 | 0.5776 | -0.0163 | 869.0 | 33.6 |
| `openml_steel_plates.csv` | multiclass_classification | `cloud/ast_only` | True | 0 | 0 | False | F1 | 0.8227 | 0.7978 | +0.0249 | 3761.2 | 118.2 |
| `california_housing.csv` | regression | `cloud/ast_only` | True | 0 | 0 | False | R2 | 0.8058 | 0.8516 | -0.0458 | 2539.1 | 81.7 |
