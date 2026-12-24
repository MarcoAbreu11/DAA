# Tabela global de resultados

Gerada por `notebooks/E1_07_tabela_resultados.py` a partir de `oof/`. Macro F1 = média ± desvio entre os 5 folds do CV comum.

## data_prep v2 — modo anomalias

| # | Modelo | Autor | Macro F1 | Acerta | Erro ≤ 1 | Erro ≥ 3 | Kaggle |
|---|---|---|---|---|---|---|---|
| 1 | `final_xgb_anomalias_v2_seed2` | E2 | 0,3979 ± 0,0113 | 38% | 78% | 8,2% | — |
| 2 | `final_xgb_anomalias_v2_seed1` | E2 | 0,3940 ± 0,0131 | 38% | 78% | 8,2% | — |
| 3 | `final_xgb_anomalias_v2_seed0` | E2 | 0,3938 ± 0,0103 | 38% | 78% | 7,9% | — |
| 4 | `E1_lr_l1_saga_C0.3_None_anomalias_v2` | E1 | 0,3769 ± 0,0071 | 37% | 76% | 9,1% | — |
| 5 | `E1_lr_l2_lbfgs_C0.1_None_anomalias_v2` | E1 | 0,3731 ± 0,0082 | 36% | 75% | 9,3% | — |
| 6 | `E1_rf_default_balanced_anomalias_v2` | E1 | 0,3551 ± 0,0056 | 35% | 73% | 10,9% | — |

## data_prep v2 — modo kaggle

| # | Modelo | Autor | Macro F1 | Acerta | Erro ≤ 1 | Erro ≥ 3 | Kaggle |
|---|---|---|---|---|---|---|---|
| 1 | `final_mlp_xgb_v2_seed42` | E3 | 0,4922 ± 0,0055 | 50% | 88% | 3,2% | 0,49 |
| 2 | `E3_xgb_rs_c16_v2_seed2` | E3 | 0,4779 ± 0,0106 | 49% | 86% | 4,3% | — |
| 3 | `final_xgb_v2_seed2` | E2 | 0,4774 ± 0,0059 | 49% | 86% | 4,2% | 0,48 |
| 4 | `E3_xgb_rs_c16_v2_seed1` | E3 | 0,4767 ± 0,0092 | 48% | 85% | 4,2% | — |
| 5 | `final_xgb_v2_seed1` | E2 | 0,4766 ± 0,0093 | 49% | 86% | 4,1% | 0,48 |
| 6 | `E3_xgb_rs_c16_v2_seed0` | E3 | 0,4764 ± 0,0098 | 48% | 85% | 4,4% | — |
| 7 | `E3_mlp_rs_adam_h0.5x2_lr1e-04_wd7e-03_do0.5_b512_5seeds_v2` | E3 | 0,4707 ± 0,0074 | 47% | 87% | 3,6% | — |
| 8 | `final_xgb_v2_seed0` | E2 | 0,4694 ± 0,0077 | 48% | 86% | 4,2% | 0,48 |
| 9 | `E3_mlp_rs_adam_h0.5x2_lr1e-04_wd7e-03_do0.5_b512_v2` | E3 | 0,4674 ± 0,0055 | 47% | 86% | 3,5% | — |
| 10 | `final_lr_l1_v2_seed2` | E1 | 0,4592 ± 0,0077 | 47% | 85% | 4,2% | — |
| 11 | `E1_lr_l1_saga_C0.3_None_v2` | E1 | 0,4591 ± 0,0075 | 47% | 85% | 4,2% | 0,48 |
| 12 | `final_lr_l1_v2_seed1` | E1 | 0,4591 ± 0,0078 | 47% | 85% | 4,2% | — |
| 13 | `final_lr_l1_v2_seed0` | E1 | 0,4590 ± 0,0077 | 47% | 85% | 4,2% | — |
| 14 | `E3_svm_rbf_C3_g0.003_balanced_v2` | E3 | 0,4547 ± 0,0052 | 47% | 85% | 4,1% | — |
| 15 | `E3_svm_rbf_C5_g0.003_balanced_v2` | E3 | 0,4528 ± 0,0064 | 47% | 85% | 4,0% | — |
| 16 | `E1_lr_l2_lbfgs_C0.1_None_v2` | E1 | 0,4507 ± 0,0070 | 46% | 84% | 4,6% | — |
| 17 | `E3_mlp_adam_reg_h0.5_v2` | E3 | 0,4487 ± 0,0093 | 45% | 84% | 4,7% | — |
| 18 | `E3_mlp_adam_reg_v2` | E3 | 0,4468 ± 0,0107 | 45% | 83% | 5,0% | — |
| 19 | `E1_lr_l2_lbfgs_C0.3_None_v2` | E1 | 0,4440 ± 0,0071 | 45% | 83% | 4,9% | — |
| 20 | `E1_lr_l2_lbfgs_C0.03_balanced_v2` | E1 | 0,4439 ± 0,0038 | 45% | 83% | 5,2% | — |
| 21 | `E1_lr_l2_lbfgs_C0.1_balanced_v2` | E1 | 0,4438 ± 0,0089 | 45% | 83% | 5,2% | — |
| 22 | `E3_mlp_sgd_balanced_v2` | E3 | 0,4436 ± 0,0091 | 46% | 84% | 4,5% | — |
| 23 | `E1_lr_l2_lbfgs_C0.03_None_v2` | E1 | 0,4435 ± 0,0037 | 46% | 84% | 4,6% | — |
| 24 | `E1_lr_l2_lbfgs_C0.3_balanced_v2` | E1 | 0,4400 ± 0,0083 | 45% | 83% | 5,3% | — |
| 25 | `E3_mlp_sgd_None_v2` | E3 | 0,4371 ± 0,0106 | 46% | 85% | 4,1% | — |
| 26 | `E1_lr_l2_lbfgs_C0.01_balanced_v2` | E1 | 0,4347 ± 0,0029 | 44% | 82% | 5,8% | — |
| 27 | `E1_lr_l2_lbfgs_C1.0_None_v2` | E1 | 0,4339 ± 0,0072 | 44% | 83% | 5,1% | — |
| 28 | `E1_rf_default_balanced_v2` | E1 | 0,4317 ± 0,0058 | 44% | 82% | 5,8% | — |
| 29 | `E1_lr_l2_lbfgs_C1.0_balanced_v2` | E1 | 0,4292 ± 0,0102 | 44% | 82% | 5,4% | — |
| 30 | `E1_lr_l2_lbfgs_C0.01_None_v2` | E1 | 0,4291 ± 0,0079 | 45% | 83% | 5,0% | — |

## data_prep v1 — modo kaggle

| # | Modelo | Autor | Macro F1 | Acerta | Erro ≤ 1 | Erro ≥ 3 | Kaggle |
|---|---|---|---|---|---|---|---|
| 1 | `E1_lr_l2_C0.1_None_v1` | E1 | 0,4499 ± 0,0050 | 46% | 84% | 4,7% | 0,45 |
| 2 | `E3_mlp_adam_reg_h0.5_v1` | E3 | 0,4497 ± 0,0042 | 46% | 84% | 4,8% | — |
| 3 | `E3_svm_rbf_C3_g0.003_balanced_v1` | E3 | 0,4482 ± 0,0080 | 46% | 85% | 4,3% | — |
| 4 | `E3_mlp_adam_reg_v1` | E3 | 0,4423 ± 0,0068 | 45% | 83% | 4,9% | — |
| 5 | `E1_lr_l2_C0.1_balanced_v1` | E1 | 0,4422 ± 0,0059 | 45% | 83% | 5,2% | — |
| 6 | `E3_mlp_sgd_balanced_v1` | E3 | 0,4415 ± 0,0027 | 45% | 83% | 4,6% | — |
| 7 | `E3_svm_rbf_C1_balanced_v1` | E3 | 0,4378 ± 0,0067 | 45% | 84% | 5,0% | — |
| 8 | `E3_mlp_sgd_None_v1` | E3 | 0,4334 ± 0,0089 | 46% | 85% | 4,3% | — |
| 9 | `E2_rf_default_balanced_semIN45_v1` | E2 | 0,4220 ± 0,0062 | 43% | 81% | 6,4% | — |
| 10 | `E2_rf_default_balanced_v1` | E2 | 0,4209 ± 0,0087 | 43% | 81% | 6,2% | — |
| 11 | `E2_rf_default_None_v1` | E2 | 0,4079 ± 0,0060 | 43% | 81% | 6,0% | — |
| 12 | `E2_dt_gs_v1` | E2 | 0,4027 ± 0,0088 | 42% | 79% | 7,7% | — |
| 13 | `E2_dt_default_None_v1` | E2 | 0,3674 ± 0,0161 | 37% | 75% | 9,5% | — |
| 14 | `E2_dt_default_balanced_v1` | E2 | 0,3673 ± 0,0056 | 37% | 75% | 10,1% | — |
| 15 | `E1_dummy_stratified_v1` | E1 | 0,0611 ± 0,0030 | 7% | 21% | 65,6% | — |
| 16 | `E1_dummy_most_frequent_v1` | E1 | 0,0110 ± 0,0000 | 10% | 28% | 54,2% | — |

## data_prep v1 — modo sem proxies

| # | Modelo | Autor | Macro F1 | Acerta | Erro ≤ 1 | Erro ≥ 3 | Kaggle |
|---|---|---|---|---|---|---|---|
| 1 | `E1_lr_sem_proxies_v1` | E1 | 0,4244 ± 0,0064 | 43% | 81% | 5,9% | — |
