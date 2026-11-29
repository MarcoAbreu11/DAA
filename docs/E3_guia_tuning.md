# Guia de tuning — DAA 2026/27 (E3, v1)

Uma página para todos fazermos tuning da mesma maneira. Se o teu caso não couber aqui, fala no grupo antes de inventar.

## 1. Regras fixas

| Regra | Como |
|---|---|
| Mesmos folds | `cv=CV` de `src.evaluate` (StratifiedKFold 5, shuffle, `random_state=42`). Nunca um `cv=5` solto. |
| Métrica | `scoring="f1_macro"`. Ver também `std_test_score`. |
| Nada fora do fold | O tuning corre sobre o **Pipeline completo** (`pre` + `clf`). O imputer, o scaler e o one-hot reajustam-se em cada fold. Nunca `fit` do pré-processador em `X` antes do search. |
| Nomes dos parâmetros | Com prefixo do passo: `clf__C`, `clf__max_depth`. |
| Seed | `random_state=42` no modelo, no search e no `torch.manual_seed`. |
| Pesos | `class_weight ∈ {None, "balanced"}` entra **sempre** na grelha (ou é comparado à parte). No XGBoost, `sample_weight` via `evaluate(..., sample_weight_step="clf")`. |
| Paralelismo | `n_jobs=-1` no search, `n_jobs=1` no modelo (para não haver paralelismo dentro de paralelismo). |

## 2. Grid ou Randomized?

- **GridSearchCV** quando há até 2 ou 3 hiperparâmetros e até cerca de 50 combinações (DT, SVM `C × gamma`, LR).
- **RandomizedSearchCV** quando há 4 ou mais (RF, XGBoost, MLP): `n_iter` entre 30 e 60, distribuições `loguniform` para `C`, `gamma`, `learning_rate`, `lr`, `weight_decay` e `reg_lambda`, e `randint` para profundidades e tamanhos.
- **Grosso → fino:** primeiro uma grelha logarítmica larga (`C ∈ {0,01; 0,1; 1; 10; 100}`), depois uma grelha apertada à volta do melhor. Se o melhor ficar **na borda** da grelha, alarga-a para esse lado.

## 3. Orçamento (≈ 1 h por modelo e por ronda)

1. Mede **um fit** num fold (`evaluate` mostra `tempo de treino por fold`).
2. Custo estimado = `t_fit × 5 folds × n_combinações / n_cores`. Se passar de 1 h, reduz a grelha ou passa a Randomized.
3. Truques permitidos: SVM com `probability=False` no tuning (o `predict_proba` só no modelo final, para o OOF); XGBoost com `tree_method="hist"`; MLP com early stopping.
4. **Memória:** com `n_jobs=-1` cada processo tem a sua cópia dos dados e da cache. No SVM usa `cache_size` ≤ 500 MB ou `n_jobs=8` em máquinas com 16 GB.
5. Valores medidos (v1, 29/11): fit do SVM ≈ 13–19 s por fold sem probabilidades e ≈ 70 s com `probability=True`; MLP ≈ 5 s por fold.

> Nota: no sklearn 1.9, `SVC(probability=True)` dá FutureWarning (vai sair na 1.11). Ainda funciona; a alternativa é `CalibratedClassifierCV(SVC(), ensemble=False)`.

## 4. Como ler o resultado

- `best_score_` é **otimista**, porque foi escolhido nos mesmos folds onde é medido. O número que vai para o registo é o de `evaluate()` com os hiperparâmetros fixos.
- Diferenças menores do que o desvio entre folds (≈ 0,005–0,01) **não são diferenças**. Entre configurações empatadas, escolhe a mais simples (menos profunda, `C` menor, menos neurónios).
- Vê sempre `F1 por classe`: um ganho na média que vem só das classes grandes não interessa à Macro F1.

## 5. O que registar

- **REGISTO.md**, uma linha por modelo afinado: hiperparâmetros finais, `Macro F1 ± desvio` do `evaluate()`, OOF e, nas notas, a grelha (ou as distribuições), o número de combinações e o tempo total.
- **`tuning/<E#>_<modelo>_<gs|rs>_v<n>.csv`**: o `cv_results_` completo (`pd.DataFrame(gs.cv_results_).to_csv(...)`). Serve para os gráficos de sensibilidade no relatório.
- **Candidatos finais:** repetir com 3 seeds do modelo (`42`, `123`, `2026`), mantendo os folds fixos, e registar média ± desvio.

## 6. Grelhas de partida sugeridas

| Modelo (quem) | Hiperparâmetros | Método |
|---|---|---|
| LR (E1) | `C` 1e-3…1e2 (log), `penalty` l1/l2, `solver` saga/lbfgs, `class_weight` | Grid |
| DT (E2) | `criterion`, `max_depth` 4…20, `min_samples_leaf` 1…40, depois `ccp_alpha` pelo `cost_complexity_pruning_path` | Grid |
| RF (E2) | `n_estimators` 200…800, `max_features` sqrt/0,1–0,5, `max_depth` None/10–30, `min_samples_leaf` 1…10, `class_weight` balanced/balanced_subsample | Randomized |
| XGBoost (E2) | `n_estimators` 200…1000, `learning_rate` 0,01…0,3 (log), `max_depth` 3…10, `subsample` e `colsample_bytree` 0,5…1, `reg_lambda` 0,1…10 (log) | Randomized |
| SVM (E3) | linear: `C` 1e-3…10; RBF: `C` 0,1…100 × `gamma` `scale`, 1e-4…1e-1 (log); `class_weight` | Grid |
| MLP (E3) | `lr` 1e-4…1e-2 (log), `hidden` ½×…2× entradas, 1 ou 2 camadas, `weight_decay` 1e-5…1e-2 (log), Adam vs SGD, pesos na loss | Randomized (manual, sobre os mesmos folds) |

## Exemplo mínimo

```python
from sklearn.model_selection import GridSearchCV
from src.evaluate import CV, evaluate

gs = GridSearchCV(pipe, {"clf__C": [0.1, 1, 10], "clf__class_weight": [None, "balanced"]},
                  scoring="f1_macro", cv=CV, n_jobs=-1, verbose=1)
gs.fit(X, y)
pd.DataFrame(gs.cv_results_).to_csv("tuning/E3_svm_rbf_gs_v1.csv", index=False)
best = {k.replace("clf__", ""): v for k, v in gs.best_params_.items()}
evaluate(make_pipe(**best), X, y, pid, name="E3_svm_rbf_gs_v1")   # número oficial + OOF
```
