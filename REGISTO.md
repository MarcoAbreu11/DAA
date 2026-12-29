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
| MLP PyTorch | v2 kaggle | SGD lr=1e-2, 1×773 (= entradas), wd=1e-4 | balanced | 42 | 0,4436 ± 0,0091 | — | E3_mlp_sgd_balanced_v2 | v1 0,4415 → +0,002. Desvio sobe (0,0027 → 0,0091) |
| MLP PyTorch | v2 kaggle | SGD lr=1e-2, 1×773 (= entradas), wd=1e-4 | não | 42 | 0,4371 ± 0,0106 | — | E3_mlp_sgd_None_v2 | v1 0,4334 → +0,004. Pesos continuam a ajudar (+0,007); classe 1: F1 0,21 → 0,38 com pesos |
| MLP PyTorch | v2 kaggle | Adam lr=3e-4, 1×773, wd=1e-3, dropout 0,3 | balanced | 42 | 0,4468 ± 0,0107 | — | E3_mlp_adam_reg_v2 | v1 0,4423 → +0,005 |
| MLP PyTorch | v2 kaggle | Adam lr=3e-4, 1×386 (½ entradas), wd=1e-3, dropout 0,3 | balanced | 42 | **0,4487 ± 0,0093** | — | E3_mlp_adam_reg_h0.5_v2 | Melhor MLP na v2, igual à v1 (0,4497, −0,001, dentro do ruído). Fica 0,010 abaixo da LR L1 (0,4591). 6,7 s/fold, 2,5 min nas 4 configurações |
| SVM GridSearch grosseiro | v2 kaggle | igual à v1: RBF C∈{1,3,10,30} × gamma∈{3e-4,1e-3,3e-3,scale}; linear C∈{0,003…0,1} | balanced (RBF) / ambos (linear) | 42 | **0,4653 ± 0,0051** (best_score_) | — | — | Melhor: RBF C=3, gamma=0,003 (igual à v1, +0,007). Acima da LR L1 (0,4591), mas abaixo do XGBoost (0,4745) e do ensemble `mlp_xgb` (0,4922). A crista C·gamma mantém-se (C=10/1e-3 0,4598; C=30/3e-4 0,4586). Linear: C=0,03 balanced 0,4570. gamma=0,003 é o maior valor da grelha: falta a grelha fina. 966 s com n_jobs=8 (tuning/E3_svm_gs_coarse_v2.csv) |
| SVM RBF sem o bloco NT | v2 kaggle − NT1–NT3 e indicadores | C=3, gamma=0,003, probability=False | balanced | 42 | 0,4640 ± 0,0057 | — | — | Ablação: Δ = −0,0013 (na v1, +0,0008). O NT continua a pesar pouco |
| SVM RBF (OOF) | v2 kaggle | C=3, gamma=0,003, probability=True | balanced | 42 | 0,4547 ± 0,0052 | — | E3_svm_rbf_C3_g0.003_balanced_v2 | Platt scaling −0,011 face ao predict() (igual à v1). Classe 1: F1 0,25 com o argmax das probabilidades. Erro ≥ 3 grupos: 4%. Fit 56 s/fold (notebooks/E3_01_svm.ipynb) |
| SVM GridSearch fino | v2 kaggle | RBF C∈{1,5; 2; 3; 5} × gamma∈{0,002; 0,003; 0,005; 0,008} | balanced | 42 | **0,4668 ± 0,0037** (best_score_) | — | — | Melhor: C=5, gamma=0,003. Ganha a C=3 (0,4653) em 3/5 folds e por +0,0015: dentro do ruído, mas mais estável. Com C=3, gamma=0,005 dá 0,4607 ± 0,0070 (−0,0046, ganha em 2/5 folds). gamma=0,005 só compensa com C ≤ 2 (C=2: 0,4627 vs 0,4585) e nunca chega ao máximo: o ótimo está em 0,003, não na borda. Na grosseira, C=10 já dava 0,4559, por isso o pico em C fica entre 3 e 10. 695 s (tuning/E3_svm_gs_fina_v2.csv) |
| SVM RBF: escalas ordenadas | v2 kaggle | C=5, gamma=0,003; ordinal = onehot / num / both | balanced | 42 | onehot 0,4668 · num 0,4414 · both 0,4466 | — | — | O one-hot (defeito com scale=True) é claramente melhor: num −0,025, both −0,020, e ambos com desvio ≈ 3× maior (tuning/E3_svm_ordinal_v2.csv) |
| SVM RBF (OOF) | v2 kaggle | C=5, gamma=0,003, probability=True | balanced | 42 | 0,4528 ± 0,0064 | — | E3_svm_rbf_C5_g0.003_balanced_v2 | Platt −0,014 face ao predict(). Com probabilidades fica abaixo de C=3 (0,4547): C=5 para predict()/Kaggle, C=3 para o ensemble. A diferença entre os dois está dentro do ruído (notebooks/E3_01_svm.ipynb) |
| MLP RandomizedSearch | v2 kaggle | 60 config.: Adam lr∈[1e-4; 3e-3] / SGD lr∈[3e-3; 5e-2]; hidden_ratio∈{0,5…2}; 1–2 camadas; dropout∈{0…0,5}; wd∈[1e-5; 1e-2]; batch∈{128; 256; 512} | balanced | 42 | 0,4668 ± 0,0069 (best_score_) | — | — | Melhor: Adam lr=1,2e-4, wd=6,7e-3, dropout 0,5, 2×386 (½ entradas), batch 512. Ganha quem regulariza mais: 2 camadas > 1 (média 0,450 vs 0,446), ½ entradas > 2× (0,456 vs 0,440), dropout 0,5 e batch 512 com as melhores médias. Adam e SGD empatam (máx. 0,4668 vs 0,4656; o SGD é menos estável). O melhor está na borda do espaço (lr mín., dropout máx., batch máx., ratio mín.). 46 min com n_jobs=8 × 2 threads (tuning/E3_mlp_rs_v2.csv) |
| MLP PyTorch (afinado) | v2 kaggle | Adam lr=1,2e-4, wd=6,7e-3, dropout 0,5, 2×386, batch 512 | balanced | 42 | **0,4674 ± 0,0055** | — | E3_mlp_rs_adam_h0.5x2_lr1e-04_wd7e-03_do0.5_b512_v2 | +0,019 face ao melhor MLP anterior (0,4487). Empata com o SVM C=5 (0,4668), mas com probabilidades nativas (o SVM perde 0,011 com o Platt). Classe 1: F1 0,46. Erro ≥ 3 grupos: 3%. Curvas sem overfitting: a validação estabiliza a partir da época ≈ 80, melhor época 132 (figures/E3_mlp_curvas_best_v2.png). 34 s/fold |
| MLP PyTorch (afinado), 3 seeds | v2 kaggle | igual, seeds 42/43/44 | balanced | 42–44 | 0,4653 ± 0,0022 entre seeds | — | — | Seeds: 0,4674 · 0,4623 · 0,4660. A variação entre seeds (±0,002) é da ordem da diferença entre os candidatos |
| MLP PyTorch (afinado), média de 5 redes | v2 kaggle | igual, n_seeds=5 (média das probabilidades) | balanced | 42–46 | **0,4707 ± 0,0074** | — | E3_mlp_rs_adam_h0.5x2_lr1e-04_wd7e-03_do0.5_b512_5seeds_v2 | Melhor MLP; fica abaixo do XGBoost (0,4745, média de 3 seeds) e do ensemble `mlp_xgb` (0,4922). +0,005 face à média das 3 seeds individuais. 181 s/fold (5×). Soft voting com OOF: SVM C=3 + este MLP 0,4772 ± 0,0038; SVM + LR + MLP + RF 0,4770; LR + MLP + RF 0,4765 ± 0,0009 (notebooks/E3_02_mlp.ipynb) |
| SVM e MLP afinados: com e sem pesos | v2 kaggle | SVM RBF C=5, gamma=0,003 (predict); MLP afinado, 1 rede | não → balanced | 42 | SVM 0,4573 → 0,4668; MLP 0,4502 → 0,4673 | — | — | Pesos: +0,010 na SVM e +0,017 no MLP, 5/5 folds nos dois. No MLP, a classe 1 passa de F1 0,09 para 0,45. Ressalva: hiperparâmetros afinados com pesos (notebooks/E3_03_pesos_classe.ipynb, tuning/E3_pesos_v2.csv) |
| XGBoost: pesquisa aleatória (2 fases) | v2 kaggle | 60 config. + a do E2: lr∈[0,02; 0,15], prof. 2–6, subsample∈[0,5; 1], colsample∈[0,05; 0,8], min_child_weight∈[1; 30], reg_lambda∈[0,1; 30], até 1000 árvores | com e sem | 42 | 0,4780 ± 0,0098 | — | — | Sem ganho: a configuração do E2 fica em 2.º, com 0,4778 ± 0,0042. Fase 1 em 2 folds, fase 2 com as 20 melhores nos 5 folds. N.º de árvores escolhido na curva de validação de cada configuração. 22 min (notebooks/E3_09_xgb_tuning.py, na tag e3-historico, tuning/E3_xgb_rs_v2.csv) |
| XGBoost afinado (3 seeds) | v2 kaggle | 450 árvores, lr=0,12, prof. 2, subsample=0,95, colsample=0,09, min_child_weight=2,9, reg_lambda=1,8 | não | 0, 1, 2 | 0,4770 ± 0,0099 | — | E3_xgb_rs_c16_v2_seed0 / _seed1 / _seed2 | +0,0038 face à do E2 no mesmo ambiente (0,4732), 4/5 folds, mas é a melhor de 61: dentro do ruído. As outras duas finalistas empatam (0,4738 e 0,4724) (notebooks/E3_10_xgb_final.py, na tag e3-historico, tuning/E3_xgb_final_v2.csv) |
| Soft voting: MLP (5 redes) + XGBoost (3 seeds) | v2 kaggle | média simples das probabilidades OOF; XGBoost do E2 | — | MLP 42–46; XGB 0, 1, 2 | **0,4925 ± 0,0093** | — | — | Melhor resultado no CV. Com o XGBoost afinado: 0,4904 ± 0,0033 (ganha em 2/5 folds). **Decisão: manter a configuração do E2.** Com as OOF final_xgb_v2 do E1: 0,4919 ± 0,0052 (tuning/E3_xgb_final_v2.csv) |
| Ensemble `mlp_xgb` (config. antiga do XGBoost) | v2 kaggle | VotingClassifier soft: MLP afinado (5 redes, peso ½) + 3 XGBoost do E2 (peso ½) | balanced no MLP | 42 (redes 42–46; XGB 42–44) | **0,4922 ± 0,0055** | **0,49** | final_mlp_xgb_v2_seed42 | CV com o código do treino final (`python -m src.train_final mlp_xgb`). Ganha ao XGBoost (média de 3 seeds, 0,4771) em 5/5 folds. Acerta 50%, erro ≤ 1 grupo 87,5%, erro ≥ 3 grupos 3,2%. Treino completo 357 s com 6 núcleos. Submissão: submissions/final_mlp_xgb_v2.csv, 79% igual à do XGBoost |
| XGBoost afinado (3 seeds) | v2 kaggle | 710 árvores, lr=0,0285, prof. 3, subsample=0,858, colsample=0,296, reg_lambda=1,15 | não | 0, 1, 2 | 0,4748 ± 0,0102 | — | final_xgb_v2_seed0 / _seed1 / _seed2 | Config. final do E2. 0,4733 / 0,4760 / 0,4749; igual à anterior (0,4745). Substitui as OOF antigas |
| XGBoost afinado (3 seeds) | v2 anomalias | idem | não | 0, 1, 2 | 0,3963 ± 0,0108 | — | final_xgb_anomalias_v2_seed0 / _seed1 / _seed2 | Usado nas anomalias. 0,3944 / 0,3959 / 0,3986. Custo do modo: −0,079 |
| **Ensemble final `mlp_xgb` (XGBoost afinado)** | v2 kaggle | MLP afinado (5 redes, peso ½) + 3 XGBoost afinados (peso ½) | balanced no MLP | 42 | **0,4956 ± 0,0083** | 0,48 | final_mlp_xgb_v2_seed42 | **Modelo final.** Anterior: 0,4922 (Kaggle 0,49), diferença dentro do ruído. A RF afinada não entra: +0,0004 com pesos iguais |
| XGBoost: pesquisa aleatória (E2) | v2 kaggle | 710 árvores, lr=0,0285, prof. 3, subsample=0,858, colsample=0,296, reg_lambda=1,15 | não | 0, 1, 2 | 0,4775 ± 0,0093 | — | — | Melhor de 40 config., confirmada com 3 seeds: +0,004 face à da ablação (4/5 folds). Pesos −0,0022 (2/5). Coincide com a pesquisa do E3 (0,4770): patamar de ≈ 0,477. **Configuração final do E2.** No ensemble com o MLP empata com a da ablação (0,4923 vs 0,4919); a proposta de troca aguarda o grupo |
| Random Forest: pesquisa aleatória (E2) | v2 kaggle | 666 árvores, max_features=0,319, min_samples_leaf=2, prof. livre | balanced | 0, 1, 2 | 0,4676 ± 0,0038 | — | — | **Configuração final do E2.** Melhor de 40 config., confirmada com 3 seeds: +0,006 face à da ablação (5/5 folds). Pesos +0,0086 (4/5). OOB ≈ 0,469, coerente com o CV |
| Árvore de decisão: GridSearch e poda (E2) | v2 kaggle | ccp_alpha=0,000428 (124 folhas, prof. 14) | não | 0, 1, 2 | 0,4086 ± 0,0085 | — | — | **Configuração final do E2.** +0,036 face ao defeito (0,3725, 3207 folhas; 5/5 folds). Empata com o GridSearch (0,4089, 330 folhas): escolhida por ser mais simples |
| **Soft voting com pesos: MLP + XGBoost + RF** | v2 kaggle | pesos 0,3 / 0,4 / 0,3; MLP afinado (5 redes), XGB e RF afinados do E2 (3 seeds cada) | balanced no MLP e na RF | MLP 42–46; XGB e RF 0, 1, 2 | **0,4967 ± 0,0066** | — | — | +0,0038 (5/5 folds) face a MLP + XGB com pesos iguais (0,4929), com os pesos escolhidos em 4 folds e medidos no 5.º. Confirmado na divisão nova (seed 7), mas o ganho depende das seeds: ver a linha seguinte (notebooks/E3_04_ensemble.ipynb, tuning/E3_ensemble_rf_v2.csv) |
| Ensemble `mlp_xgb_rf` (código final) | v2 kaggle | VotingClassifier soft: MLP afinado (5 redes, peso 0,3) + 3 XGBoost (0,4) + 3 RF (0,3) | balanced no MLP e na RF | 42 (redes 42–46; XGB e RF 42–44) | **0,4950 ± 0,0047** | — | final_mlp_xgb_rf_v2_seed42 | CV com o código do treino final. **Empata com o `mlp_xgb` com as mesmas seeds** (0,4956): −0,0005 (2/5). Acerta 50%, erro ≤ 1 grupo 87,3%, erro ≥ 3 grupos 3,6%. Treino completo 288 s com 8 threads; modelo com 1,45 GB (`mlp_xgb`: 30 MB). Submissão gerada e não submetida: submissions/final_mlp_xgb_rf_v2.csv, 89% igual à do `mlp_xgb` |
| MLP ordinal (cumulativo), média de 5 redes | v2 kaggle | parâmetros do MLP afinado; 15 saídas P(classe > k) com BCE, em vez de softmax | balanced | 42–46 | 0,4681 ± 0,0074 | — | E3_mlp_ordinal_5seeds_v2 | Sozinho não ganha ao MLP atual (0,4707), mas erra menos por ≥ 3 grupos (2,8%) e combina melhor no ensemble (src/mlp.py, `TorchMLPOrdinal`) |
| **MLP ordinal + XGBoost + RF, com suavização de 30%** | v2 kaggle | pesos 0,3 / 0,4 / 0,3; suavização pelos grupos vizinhos (src/suavizacao.py) | balanced no MLP e na RF | redes 42–46; XGB e RF 0, 1, 2 | 0,5078 ± 0,0085 (seed 42); **0,5055 ± 0,0083 (seed 99)** | — | seed99/MLP_ordinal, XGB, RF | **Passou o teste final** contra o mesmo ensemble com o MLP atual (0,4979): +0,0076 (5/5). O valor a citar é o da seed 99: a divisão 42 foi usada na procura e é otimista (notebooks/E3_06_teste_final.py) |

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

### Última iteração (24–25/12): ensemble MLP + XGB + RF com as configurações finais
12 variantes (9 grupos, todas juntas, substituição, 3 filtros) aplicadas aos três modelos ou a um só: 48 testes.
Regra: Δ > 0 e 5/5 folds no ensemble, com confirmação numa divisão nova (seed 7, ≥ 4/5).
- Uma candidata: tabaco só na RF (+0,0014, 5/5). Não confirmou: −0,0022 (2/5) → rejeitada.
- RF no ensemble (pesos iguais): +0,0084 (4/5) na divisão nova, mas −0,0003 (3/5) nas OOF oficiais → em avaliação pelo E3.
Conclusão: v2 sem features novas. Features e seleção fechadas.

### Posição no agregado (25/12): últimos dois dígitos do HHID
Hipótese: a posição da pessoa no agregado (1, 2, 3, 4+) ajuda a prever a idade (classe média 9,7 / 8,4 / 3,5 nas posições 1 / 2 / 3).
Regra: MLP + XGB com Δ > 0 e ≥ 4/5 folds nas duas divisões.
- Folds originais: +0,0028 (4/5). Divisão nova (seed 7): +0,0017 (3/5) → rejeitada.
Conclusão: a v2 já capta quase toda esta informação. Modelação do E2 fechada (tuning/E2_ordem_v2.csv).

### RF no ensemble: pesos iguais, pesos ajustados e stacking (E3)
Pergunta: a RF afinada melhora o MLP + XGB? Sem treinar nada: OOF do MLP (5 redes) e médias das 3 seeds de `final_xgb_v2` e `final_rf_v2`.
Regra (definida antes): Δ > 0 e ≥ 4/5 folds face a MLP + XGB com pesos iguais; o que passar repete-se na divisão nova (seed 7).
Pesos e meta-modelo escolhidos em 4 folds e medidos no 5.º. Se várias confirmarem, fica a mais simples.

| Abordagem (MLP + XGB + RF) | Folds originais (ref. 0,4929) | Divisão nova, seed 7 (ref. 0,4890) | Resultado |
|---|---|---|---|
| 1. Pesos iguais | −0,0003 (3/5) | — | não passa |
| 2. Pesos ajustados | **+0,0038 (5/5)** | **+0,0082 (5/5)** | **confirmada** |
| 3. Stacking (LR L2 sobre log-probabilidades) | +0,0071 (5/5) | +0,0033 (3/5) | não confirma |
| Controlo: pesos ajustados, sem RF | 0,0000 (escolhe 0,5/0,5) | — | o ganho vem da RF |
| Controlo: stacking, sem RF | +0,0027 (3/5) | — | não passa |

- Pesos MLP/XGB/RF escolhidos: 0,3/0,4/0,3 nos 5 folds originais; 0,4/0,4/0,2 nos 5 da seed 7. Os pesos exatos não são estáveis.
- Verificação extra (acrescentada depois): 0,3/0,4/0,3 fixos, escolhidos só nos folds originais, dão +0,0049 (4/5) na seed 7. Também passam.
- Incerteza: IC 95% (bootstrap) com esses pesos: [−0,0015; +0,0088] nos folds originais e [−0,0003; +0,0104] na seed 7. O zero fica dentro dos dois intervalos.
- **Dependência das seeds (folds originais, pesos 0,3/0,4/0,3), acrescentada depois:**
  - Com o MLP oficial e XGB e RF com as seeds 42–44 (as do treino final), o Δ desce de +0,0038 (5/5) para +0,0013 (4/5).
  - Código final completo, com o MLP também treinado de novo: 0,4950 contra 0,4949 do MLP + XGB na mesma máquina, +0,0002 (3/5). Não passaria a regra.
  - Nos 20 trios possíveis das seeds 0, 1, 2, 42, 43, 44 do XGB, cada um com duas médias da RF: Δ médio +0,0026 (de −0,0001 a +0,0041); 65% passam a regra. Com o MLP novo: +0,0019 e 55%.
  - As OOF das seeds 42–44 não estão no repositório; geram-se com `python -m src.train_final xgb --seeds 42 43 44` (e `rf`).
- As duas divisões usam as mesmas pessoas: a seed 7 confirma face à divisão dos folds, não com dados novos.
- Stacking: com o solver `lbfgs`, o resultado mudava com o número de threads (+0,0059 a +0,0085). Usa-se `newton-cholesky`, que converge.

Conclusão: pela regra definida, passa MLP + XGB + RF com pesos 0,3/0,4/0,3. O ganho real deve andar por +0,002, abaixo da variação entre seeds: na prática é um empate com o `mlp_xgb`.
O candidato `mlp_xgb_rf` está em `src/train_final.py`. O modelo final (D10) fica para o grupo decidir.

### Ordem das classes: suavização e MLP ordinal (E3)
Ideia: as classes são idades por ordem, mas os modelos tratam-nas como 16 categorias soltas.
- **Suavização:** antes do argmax, soma-se a cada grupo 30% da probabilidade dos dois grupos vizinhos. Não treina nada nem usa o alvo.
- **MLP ordinal:** a mesma rede responde a 15 perguntas "a classe é maior do que k?".

**Procura (divisões 42 e 7).** Referência: MLP + XGB com pesos iguais, sem suavização.

| Contagem | N.º |
|---|---|
| Modelos novos treinados (5 XGBoost ordinais, MLP ordinal, RF ordinal, XGBoost com alvo suave, CatBoost, LightGBM) | 10 |
| Configurações comparadas uma a uma (mistura × regra de decisão), mais 1 referência e 24 controlos com a referência retreinada | 239 |
| Configurações percorridas por grelhas automáticas (pesos × fração) | 1731 |
| Candidatos levados às divisões de confirmação | 5 |

Lista completa, com o Macro F1 de cada uma: tuning/E3_variantes_ordem_v2.csv (1995 linhas). Fora da lista: um MLP com alvo suave e um ExtraTrees, vistos só no fold 0. O CatBoost e o LightGBM não estão no requirements.txt e não são usados.
Não ajudaram: multiplicadores por classe, correção pelo prior, média geométrica, mediana, alvo suave no XGBoost e CatBoost no ensemble.

**Confirmação (divisões 2026 e 11, nunca usadas).** Candidatos fixados antes de treinar. Regra: Δ > 0 e ≥ 4/5 folds nas duas.

| Candidato (todos com suavização) | Seed 2026 (ref. 0,4930) | Seed 11 (ref. 0,4966) | Passa? |
|---|---|---|---|
| MLP + XGB | +0,0057 (4/5) | +0,0038 (5/5) | sim |
| MLP + XGB + RF (0,3/0,4/0,3) | +0,0064 (4/5) | +0,0022 (4/5) | sim |
| MLP ordinal + XGB | +0,0085 (4/5) | +0,0020 (3/5) | não |
| MLP ordinal + XGB + RF (0,3/0,4/0,3) | +0,0131 (5/5) | +0,0079 (3/5) | não |
| Média de 5 modelos (com XGBoost ordinal) | +0,0131 (5/5) | +0,0062 (3/5) | não |

O ganho médio do MLP ordinal + XGB + RF cai de +0,017 na procura para +0,010 na confirmação: é o otimismo de escolher entre muitas variantes.

**Teste final (divisão 99, corrido uma só vez).** Regra do grupo: B entra se Δ > 0 e ≥ 4/5 folds, ou Δ > 0,0040 e ≥ 3/5, face a A. Só muda o MLP; XGB, RF, pesos e suavização são iguais.

| Fold | A: MLP atual + XGB + RF | B: MLP ordinal + XGB + RF | Δ |
|---|---|---|---|
| 0 | 0,4893 | 0,4946 | +0,0053 |
| 1 | 0,4977 | 0,4984 | +0,0008 |
| 2 | 0,4999 | 0,5116 | +0,0117 |
| 3 | 0,4894 | 0,5054 | +0,0160 |
| 4 | 0,5131 | 0,5174 | +0,0043 |
| **Média** | **0,4979 ± 0,0087** | **0,5055 ± 0,0083** | **+0,0076 (5/5)** |

- IC 95% (bootstrap) de B − A: [+0,0025; +0,0133]. Erro ≥ 3 grupos: A 2,8%, B 2,6%.
- Todas as divisões usam as mesmas pessoas: confirmam face à divisão dos folds, não com dados novos.
- O treino em CPU tem ruído numérico: repetir pode mudar ligeiramente as probabilidades do MLP (99,6% das classes iguais no MLP atual e 98,3% no ordinal, num ensaio na divisão 2026).

**Conclusão: entra B (MLP ordinal + XGB + RF, 0,3/0,4/0,3, suavização de 30%).** Sem mais testes. OOF em oof/seed7, seed11, seed2026 e seed99 (mesma ordem do train.csv).

## Submissões no Kaggle (máx. 3 por dia)

| Data | Ficheiro | Modelo | CV Macro F1 | Public Score | Hipótese |
|---|---|---|---|---|---|
| 28/11 | E1_lr_l2_C0.1_None_v1.csv | LR L2 C=0,1 | 0,4503 | 0,45 | Baseline: validar o formato e a relação CV ↔ Kaggle |
| 01/12 | E1_lr_l1_saga_C0.3_None_v2.csv | LR L1 saga C=0,3 (v2) | 0,4591 | **0,48** | A L1 ganha à L2 em 4/5 folds no CV: confirmar no Kaggle. Confirmado |
| 22/12 | final_xgb_v2.csv (config. antiga) | XGBoost 300 árvores, prof. 4 (v2) | 0,4731 | 0,48 | O XGBoost ganha à LR L1 no CV: deve passar os 0,48. Não confirmado: empata a duas casas decimais |
| 24/12 | final_mlp_xgb_v2.csv (config. antiga) | Ensemble MLP (5 redes) + XGBoost (3 seeds), v2 | 0,4922 | **0,49** | O ensemble ganha ao XGBoost em 5/5 folds no CV: deve passar os 0,48. Confirmado |
| 24/12 | final_mlp_xgb_v2.csv | Ensemble MLP (5 redes) + XGBoost afinado (3 seeds), v2 | 0,4956 | 0,48 | O XGBoost afinado não piora o ensemble: esperado ≥ 0,49. Não confirmado: −0,01 no público, +0,003 no CV, ambos dentro do ruído |
| 28/12 | final_mlpord_xgb_rf_v2.csv | Modelo final: MLP ordinal + XGBoost + RF, com suavização (v2) | 0,5055 (seed 99) | **0,50** | Ganha ao ensemble antigo em 5/5 folds na divisão nova: deve passar os 0,48. Confirmado |


**Submissão final escolhida:** final_mlpord_xgb_rf_v2.csv (28/12), com base no CV.

**Reprodução independente (E2, 29/12):** repositório clonado de novo e ambiente criado com o `requirements.txt`. 97,98% das previsões iguais às da submissão final (74 de 3655 diferentes, no máximo 3 grupos). Com outras versões das bibliotecas: 96,80%.
