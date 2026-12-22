# Registo de experiências — DAA 2026/27

Todas as experiências usam o CV comum: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`
(`src/evaluate.py`). Métrica principal: **Macro F1** (média ± desvio entre folds).

**Regras**
- Uma linha por experiência, acrescentada no fim da tabela do autor. Não se apagam linhas.
- **Features**: versão do `data_prep` (v1, v2…) e, se aplicável, das `add_features()` (ex.: `v2+f1`).
- **OOF**: nome do ficheiro em `oof/` (sem `.csv`).
- **Kaggle**: Public Score, só se foi submetido. Na coluna **Hipótese** diz-se porque se submeteu.
- Depois de editar: `git pull` → editar → `git commit -m "Registo: <modelo>"` → `git push` (evita conflitos).

## Resultados

| Modelo | Features | Hiperparâmetros | Pesos | Seed | CV Macro F1 | Kaggle | OOF | Hipótese / notas |
|---|---|---|---|---|---|---|---|---|
| Dummy (most_frequent) | v1 | — | — | 42 | 0,0110 ± 0,0000 | — | E1_dummy_most_frequent_v1 | Limite inferior |
| Dummy (stratified) | v1 | — | — | 42 | 0,0611 ± 0,0030 | — | E1_dummy_stratified_v1 | Limite inferior (acaso) |
| Logistic Regression | v1 | L2, C=0,1, lbfgs, max_iter=3000 | não | 42 | **0,4503 ± 0,0045** | 0,45 | E1_lr_l2_C0.1_None_v1 | 1.ª submissão: baseline linear |
| Logistic Regression | v1 | L2, C=0,1, lbfgs, max_iter=3000 | balanced | 42 | 0,4420 ± 0,0058 | — | E1_lr_l2_C0.1_balanced_v1 | Pesos não ajudam na LR (−0,008) |
| Logistic Regression sem proxies da idade | v1 − 7 proxies | L2, C=0,1, lbfgs | não | 42 | 0,4242 ± 0,0066 | — | E1_lr_sem_proxies_v1 | Retirar IN24, IN4, IN45, IN47, MAINSTAT, MARSTALEGAL, HH_ACT custa −0,026 |
| Decision Tree (defeito) | v1 | sem limites | não | 42 | 0,3674 ± 0,0161 | — | E2_dt_default_None_v1 | Referência: overfitting (folhas puras) |
| Decision Tree (defeito) | v1 | sem limites | balanced | 42 | 0,3673 ± 0,0056 | — | E2_dt_default_balanced_v1 | Pesos sem efeito com folhas puras |
| Decision Tree (GridSearch) | v1 | entropy, max_depth=10, min_samples_leaf=20 | não | 42 | 0,4027 ± 0,0088 | — | E2_dt_gs_v1 | Tuning +0,035. Top 10 indistinguível (0,398–0,403); pesos sem ganho |
| Random Forest (defeito) | v1 | 100 árvores, max_features=sqrt | não | 42 | 0,4079 ± 0,0060 | — | E2_rf_default_None_v1 | RF sem tuning já > DT afinada |
| Random Forest (defeito) | v1 | 100 árvores, max_features=sqrt | balanced | 42 | 0,4209 ± 0,0087 | — | E2_rf_default_balanced_v1 | Pesos +0,013 (4 de 5 folds), ao contrário da LR e da DT |
| SVM linear | v1 | C=1, probability=False | não | 42 | 0,4233 ± 0,0053 | — | — | Medição de tempo: fit 19 s/fold, predict 4,7 s (figures/E3_svm_tempos_fold.csv) |
| SVM linear | v1 | C=1, probability=False | balanced | 42 | 0,4214 ± 0,0073 | — | — | Pesos sem efeito no linear |
| SVM RBF | v1 | C=1, gamma=scale, probability=False | não | 42 | 0,4236 ± 0,0104 | — | — | fit 14 s/fold, predict 8,7 s |
| SVM RBF | v1 | C=1, gamma=scale, probability=False | balanced | 42 | 0,4435 ± 0,0067 | — | — | Pesos +0,020 (5 de 5 folds). ≈98% dos pontos são vetores de suporte: explorar C maiores no tuning |
| SVM RBF (OOF) | v1 | C=1, gamma=scale, probability=True | balanced | 42 | 0,4378 ± 0,0067 | — | E3_svm_rbf_C1_balanced_v1 | Platt scaling custa −0,006 face ao predict(); fit 69 s/fold (≈5×) |
| MLP PyTorch (só fold 0) | v1 | 1×866 ReLU, Adam lr=1e-3, wd=1e-4, batch 256, early stop (10% do treino) | balanced | 42 | 0,4183 (fold 0) | — | — | Overfitting rápido: melhor época 4 (figures/E3_mlp_curvas_fold0.png) |
| MLP PyTorch (só fold 0) | v1 | igual, Adam lr=1e-3 | não | 42 | 0,4232 (fold 0) | — | — | Melhor época 3 |
| MLP PyTorch (só fold 0) | v1 | igual, SGD lr=1e-2, momentum 0,9 | balanced | 42 | 0,4454 (fold 0) | — | — | Treino mais gradual (melhor época 17); fit ≈ 6 s. Só 1 fold: não comparável com médias de 5 folds |
| Random Forest (defeito) sem IN45 | v1 − IN45, IN45_NA | 100 árvores, max_features=sqrt | balanced | 42 | 0,4220 ± 0,0062 | — | E2_rf_default_balanced_semIN45_v1 | Retirar a IN45 não custa nada (+0,001, ruído): fica no Kaggle, sai das anomalias |
| SVM GridSearch grosseiro | v1 | RBF C∈{1,3,10,30} × gamma∈{3e-4,1e-3,3e-3,scale}; linear C∈{0,003…0,1} | balanced (RBF) / ambos (linear) | 42 | 0,4579 ± 0,0050 (best_score_) | — | — | Melhor: RBF C=3, gamma=0,003. Crista diagonal C·gamma (C=10/1e-3 0,4567; C=30/3e-4 0,4540). Linear melhor C=0,03 balanced 0,4533. 24 comb., 1142 s com n_jobs=8 (tuning/E3_svm_gs_coarse_v1.csv) |
| SVM RBF (OOF) | v1 | C=3, gamma=0,003, probability=True | balanced | 42 | 0,4482 ± 0,0080 | — | E3_svm_rbf_C3_g0.003_balanced_v1 | Com predict() = 0,4579 (mesmos folds); o argmax do Platt scaling custa ≈ −0,01. Para o Kaggle usar predict(); OOF só para ensemble/anomalias. Erro ≥3 grupos: 4% |
| SVM RBF sem o bloco NT | v1 − NT1–NT3 | C=3, gamma=0,003, probability=False | balanced | 42 | 0,4587 ± 0,0050 | — | — | Ablação: Δ = +0,0008. Retirar NT1–NT3 (filtro de idade) não custa nada |
| MLP PyTorch | v1 | SGD lr=1e-2, 1×866, wd=1e-4 | balanced | 42 | 0,4415 ± 0,0027 | — | E3_mlp_sgd_balanced_v1 | 5 folds; o mais estável |
| MLP PyTorch | v1 | SGD lr=1e-2, 1×866, wd=1e-4 | não | 42 | 0,4334 ± 0,0089 | — | E3_mlp_sgd_None_v1 | Pesos +0,008; classe 1: F1 0,18 → 0,38 com pesos |
| MLP PyTorch | v1 | Adam lr=3e-4, 1×866, wd=1e-3, dropout 0,3 | balanced | 42 | 0,4423 ± 0,0068 | — | E3_mlp_adam_reg_v1 | Regularização resolve o overfitting do Adam (fase 1: 0,418 no fold 0) |
| MLP PyTorch | v1 | Adam lr=3e-4, 1×433 (½ entradas), wd=1e-3, dropout 0,3 | balanced | 42 | **0,4497 ± 0,0042** | — | E3_mlp_adam_reg_h0.5_v1 | Melhor MLP; empata com a LR (0,4503). Tempos inflacionados (correu em paralelo com a grelha do SVM) |
| Logistic Regression | v2 kaggle | L2, C=0,1, lbfgs | não | 42 | 0,4507 ± 0,0070 | — | E1_lr_l2_lbfgs_C0.1_None_v2 | v2 igual à v1 (0,4503) |
| Random Forest (defeito) | v2 kaggle | 100 árvores | balanced | 42 | 0,4317 ± 0,0058 | — | E1_rf_default_balanced_v2 | +0,011 face à v1: as escalas ajudam as árvores |
| Logistic Regression | v2 anomalias | L2, C=0,1, lbfgs | não | 42 | 0,3731 ± 0,0082 | — | E1_lr_l2_lbfgs_C0.1_None_anomalias_v2 | Modo anomalias custa −0,078 |
| Random Forest (defeito) | v2 anomalias | 100 árvores | balanced | 42 | 0,3551 ± 0,0056 | — | E1_rf_default_balanced_anomalias_v2 | Modo anomalias custa −0,077 |
| Logistic Regression | v2 kaggle | **L1**, C=0,3, saga, tol=1e-3 | não | 42 | **0,4591 ± 0,0075** | **0,48** | E1_lr_l1_saga_C0.3_None_v2 | Melhor LR: ganha à L2 em 4/5 folds (+0,008) e no Kaggle (0,48 vs 0,45). 47 min no CV |
| Logistic Regression | v2 anomalias | L1, C=0,3, saga | não | 42 | 0,3769 ± 0,0071 | — | E1_lr_l1_saga_C0.3_None_anomalias_v2 | +0,004 face à L2 no modo anomalias |
| Logistic Regression (grelha) | v2 kaggle | L2 lbfgs C∈{0,01…1} × pesos; L1 saga C=0,3 | — | 42 | ver figures/E1_lr_v2_grid.csv | — | — | L2: ótimo em C=0,1 (0,4507). Pesos pioram em todos os C. saga ≈ lbfgs na L2, mas 6× mais lento |
| Logistic Regression (3 seeds) | v2 kaggle | L1, C=0,3, saga, tol=1e-3 | não | 0, 1, 2 | 0,4591 ± 0,0077 | — | final_lr_l1_v2_seed0 / _seed1 / _seed2 | Robustez: 0,4590 / 0,4591 / 0,4592. Desvio entre seeds 0,0001, muito menor do que entre folds: resultado estável |
| XGBoost (3 seeds) | v2 kaggle | 300 árvores, lr=0,05, prof. 4, subsample=0,8, colsample=0,3 | não | 0, 1, 2 | **0,4745** ± 0,0076 | 0,48 | final_xgb_v2_seed0 / _seed1 / _seed2 | Melhor modelo no CV. 0,4694 / 0,4766 / 0,4774; desvio entre seeds 0,0036. Kaggle: treino final com seed 42 |
| XGBoost (3 seeds) | v2 anomalias | idem | não | 0, 1, 2 | 0,3952 ± 0,0116 | — | final_xgb_anomalias_v2_seed0 / _seed1 / _seed2 | Modo anomalias custa −0,079. 0,3938 / 0,3940 / 0,3979 |

## Ablação das variáveis que substituem a idade (LR, v1)

| Variante | Macro F1 | Δ |
|---|---|---|
| Todas | 0,4503 | — |
| sem IN24 | 0,4461 | −0,0041 |
| sem IN4 | 0,4506 | +0,0003 |
| sem IN45 | 0,4481 | −0,0021 |
| sem IN47 | 0,4481 | −0,0022 |
| sem MAINSTAT | 0,4449 | −0,0053 |
| sem MARSTALEGAL | 0,4430 | −0,0072 |
| sem HH_ACT | 0,4368 | −0,0134 |
| sem todos | 0,4242 | −0,0261 |


## Ablação de features (E2) — PRELIMINAR, v1

LR (L2, C=0,1) e RF balanced por defeito (média de 3 seeds). `add_features()` em `src/features.py`.
Regra (definida antes): mantém-se se Δ > 0 e ganhar em ≥ 4/5 folds num modelo, sem piorar o outro > 0,002.

| Grupo | Features | ΔLR (folds) | ΔRF (folds) | Decisão |
|---|---|---|---|---|
| +imc | FE_IMC | +0,0001 (3/5) | +0,0010 (3/5) | não passa |
| +doencas | FE_N_DOENCAS | +0,0016 (5/5) | −0,0019 (3/5) | **passa** |
| +doencas_sem_k | FE_N_DOENCAS_SEM_K | +0,0014 (5/5) | −0,0039 (1/5) | não passa |
| +atividade | FE_MIN_ANDAR/BICICLETA/DESPORTO/ATIVIDADE | −0,0019 (2/5) | −0,0033 (2/5) | não passa |
| +tabaco | FE_CIGARROS_DIA, FE_FUMOU_ALGUMA_VEZ, FE_FUMO_PASSIVO, FE_CIG_ELETRONICO | −0,0003 (2/5) | −0,0030 (1/5) | não passa |
| +tabaco_proxy | FE_ANOS_A_FUMAR (só Kaggle) | −0,0009 (3/5) | −0,0030 (2/5) | não passa |
| todas | — | −0,0010 (3/5) | −0,0041 (1/5) | não passa |

Baseline: LR 0,4494 (variação de ±0,001 face ao 0,4503 do E1 por convergência incompleta do lbfgs) | RF 0,4213.
A repetir na v2 e com a RF afinada, com a mesma regra.

## Ablação de features e seleção (E2) — OFICIAL, v2 kaggle (22/12)

Modelos: LR L2 C=0,1 | SVM RBF C=3, gamma=0,003 | RF 200 árvores, max_features=0,2 | XGB 300 árvores, lr=0,05, prof. 4.
RF e XGB: média de 3 seeds. Baselines: LR 0,4506 | SVM 0,4653 | RF 0,4618 | XGB 0,4731.
Regra (definida antes): Δ > 0 e ≥ 4/5 folds em ≥ 3 dos 4 modelos, sem piorar nenhum > 0,002; ou 5/5 num só modelo.

| Teste | ΔLR | ΔSVM | ΔRF | ΔXGB | Passa? |
|---|---|---|---|---|---|
| ruído (controlo) | −0,0009 (2/5) | −0,0013 (2/5) | −0,0019 (1/5) | −0,0030 (0/5) | não |
| imc | +0,0009 (3/5) | −0,0015 (1/5) | +0,0010 (3/5) | −0,0014 (2/5) | não |
| doencas | +0,0005 (3/5) | −0,0003 (2/5) | −0,0007 (3/5) | +0,0011 (2/5) | não |
| doencas_sem_alergia | +0,0003 (2/5) | −0,0013 (1/5) | −0,0030 (2/5) | +0,0008 (4/5) | não |
| atividade | +0,0003 (2/5) | −0,0041 (1/5) | −0,0011 (2/5) | +0,0009 (4/5) | não |
| tabaco | +0,0010 (2/5) | +0,0002 (2/5) | −0,0028 (2/5) | +0,0025 (4/5) | não |
| tabaco_proxy | −0,0000 (2/5) | −0,0007 (2/5) | +0,0002 (3/5) | +0,0013 (3/5) | não |
| limitacoes | +0,0011 (4/5) | −0,0004 (1/5) | −0,0028 (2/5) | +0,0011 (3/5) | não |
| limitacoes_55 | +0,0004 (2/5) | −0,0000 (3/5) | +0,0001 (2/5) | −0,0004 (1/5) | não |
| alcool | +0,0012 (4/5) | +0,0011 (3/5) | −0,0020 (1/5) | +0,0004 (4/5) | não |
| phq8 | −0,0002 (2/5) | −0,0009 (3/5) | −0,0021 (1/5) | +0,0005 (3/5) | não |
| todas juntas | +0,0014 (4/5) | −0,0029 (2/5) | −0,0014 (3/5) | +0,0007 (3/5) | não |
| filtro: falta > 90% | −0,0010 (2/5) | −0,0007 (1/5) | −0,0014 (2/5) | −0,0013 (2/5) | não |
| filtro: dominante > 99% | −0,0009 (2/5) | −0,0008 (1/5) | +0,0013 (2/5) | +0,0011 (3/5) | não |
| filtro: correlação > 0,95 | −0,0022 (0/5) | −0,0000 (3/5) | +0,0001 (3/5) | −0,0017 (1/5) | não |
| 3 filtros | −0,0024 (1/5) | −0,0007 (3/5) | −0,0046 (1/5) | −0,0000 (3/5) | não |
| substituição (53 → 10 resumos) | +0,0032 (3/5) | −0,0042 (2/5) | −0,0005 (2/5) | −0,0002 (2/5) | não |

Conclusão: mantém-se a v2 sem features novas. `add_features()` fica disponível para caracterizar as anomalias.

## Submissões no Kaggle (máx. 3 por dia)

| Data | Ficheiro | Modelo | CV Macro F1 | Public Score | Hipótese |
|---|---|---|---|---|---|
| 28/11 | E1_lr_l2_C0.1_None_v1.csv | LR L2 C=0,1 | 0,4503 | 0,45 | Baseline: validar o formato e a relação CV ↔ Kaggle |
| 01/12 | E1_lr_l1_saga_C0.3_None_v2.csv | LR L1 saga C=0,3 (v2) | 0,4591 | **0,48** | A L1 ganha à L2 em 4/5 folds no CV: confirmar no Kaggle. Confirmado |
| 22/12 | final_xgb_v2.csv | XGBoost 300 árvores, prof. 4 (v2) | 0,4731 | 0,48 | O XGBoost ganha à LR L1 no CV: deve passar os 0,48. Não confirmado: empata a duas casas decimais |

**Submissão final escolhida:** _a decidir em grupo (31/12), com base no CV._
