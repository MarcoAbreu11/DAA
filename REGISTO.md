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

| Data | Autor | Modelo | Features | Hiperparâmetros | Pesos | Seed | CV Macro F1 | Kaggle | OOF | Hipótese / notas |
|---|---|---|---|---|---|---|---|---|---|---|
| 27/11 | E1 | Dummy (most_frequent) | v1 | — | — | 42 | 0,0110 ± 0,0000 | — | E1_dummy_most_frequent_v1 | Limite inferior |
| 27/11 | E1 | Dummy (stratified) | v1 | — | — | 42 | 0,0611 ± 0,0030 | — | E1_dummy_stratified_v1 | Limite inferior (acaso) |
| 27/11 | E1 | Logistic Regression | v1 | L2, C=0,1, lbfgs, max_iter=3000 | não | 42 | **0,4503 ± 0,0045** | _preencher_ | E1_lr_l2_C0.1_None_v1 | 1.ª submissão: baseline linear |
| 27/11 | E1 | Logistic Regression | v1 | L2, C=0,1, lbfgs, max_iter=3000 | balanced | 42 | 0,4420 ± 0,0058 | — | E1_lr_l2_C0.1_balanced_v1 | Pesos não ajudam na LR (−0,008) |
| 27/11 | E1 | Logistic Regression sem proxies da idade | v1 − 7 proxies | L2, C=0,1, lbfgs | não | 42 | 0,4242 ± 0,0066 | — | E1_lr_sem_proxies_v1 | Retirar IN24, IN4, IN45, IN47, MAINSTAT, MARSTALEGAL, HH_ACT custa −0,026 |
| 29/11 | E2 | Decision Tree (defeito) | v1 | sem limites | não | 42 | 0,3674 ± 0,0161 | — | E2_dt_default_None_v1 | Referência: overfitting (folhas puras) |
| 29/11 | E2 | Decision Tree (defeito) | v1 | sem limites | balanced | 42 | 0,3673 ± 0,0056 | — | E2_dt_default_balanced_v1 | Pesos sem efeito com folhas puras |
| 29/11 | E2 | Decision Tree (GridSearch) | v1 | entropy, max_depth=10, min_samples_leaf=20 | não | 42 | 0,4027 ± 0,0088 | — | E2_dt_gs_v1 | Tuning +0,035. Top 10 indistinguível (0,398–0,403); pesos sem ganho |
| 29/11 | E2 | Random Forest (defeito) | v1 | 100 árvores, max_features=sqrt | não | 42 | 0,4079 ± 0,0060 | — | E2_rf_default_None_v1 | RF sem tuning já > DT afinada |
| 29/11 | E2 | Random Forest (defeito) | v1 | 100 árvores, max_features=sqrt | balanced | 42 | 0,4209 ± 0,0087 | — | E2_rf_default_balanced_v1 | Pesos +0,013 (4 de 5 folds), ao contrário da LR e da DT |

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

## Submissões no Kaggle (máx. 3 por dia)

| Data | Ficheiro | Modelo | CV Macro F1 | Public Score | Hipótese |
|---|---|---|---|---|---|
| 28/11 | E1_lr_l2_C0.1_None_v1.csv | LR L2 C=0,1 | 0,4503 | _preencher_ | Baseline: validar o formato e a relação CV ↔ Kaggle |

**Submissão final escolhida:** _a decidir em grupo (31/12), com base no CV._
