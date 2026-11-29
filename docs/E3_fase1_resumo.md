# E3 — Fase 1: resumo (29/11)

Tudo corre sobre `data_prep` v1 e o CV comum (StratifiedKFold 5, shuffle, `random_state=42`).
Ambiente: `.venv` no repositório (Python 3.14, sklearn 1.9.1, torch CPU).

## Entregas

| O quê | Ficheiro |
|---|---|
| Guia de tuning (1 página) | `docs/E3_guia_tuning.md` |
| SVM com tempo por fold + OOF | `notebooks/E3_01_svm.py` |
| MLP PyTorch (estimador compatível com sklearn) | `src/mlp.py` |
| MLP mínimo num fold + curvas | `notebooks/E3_02_mlp.py` |
| Dicionário do bloco (AL, AM, AC, AW, HO, MD, NT, PA, UN — 43 variáveis) | `dicionario/E3_dicionario_AL_AM_AC_AW_HO_MD_NT_PA_UN.csv` |
| Tempos do SVM por fold | `figures/E3_svm_tempos_fold.csv` |
| MLP no fold 0 (tabela + curvas) | `figures/E3_mlp_fold0.csv`, `figures/E3_mlp_curvas_fold0.png` |
| OOF do SVM | `oof/E3_svm_rbf_C1_balanced_v1.csv` |
| Linhas no registo | `REGISTO.md` |

## Resultados

### SVM (5 folds, `probability=False`)

| Config | Macro F1 | Fit/fold | Predict/fold | Vetores de suporte |
|---|---|---|---|---|
| RBF, C=1, gamma=scale, balanced | **0,4435 ± 0,0067** | 13,1 s | 8,7 s | 8 572 |
| RBF, C=1, gamma=scale, sem pesos | 0,4236 ± 0,0104 | 14,1 s | 8,7 s | 8 573 |
| Linear, C=1, sem pesos | 0,4233 ± 0,0053 | 19,2 s | 4,7 s | 7 548 |
| Linear, C=1, balanced | 0,4214 ± 0,0073 | 16,1 s | 4,9 s | 7 581 |

- OOF do RBF balanced com `probability=True`: **0,4378 ± 0,0067** (o Platt scaling custa −0,006); fit ≈ 69 s/fold, 390 s no total.
- Pesos: +0,020 no RBF (melhor nos 5 folds), sem efeito no linear.
- ≈ 98% dos pontos de treino são vetores de suporte → margem larga demais com C=1: o tuning deve explorar C maiores.
- Custo: ≈ 65–96 s por combinação (5 folds) → uma grelha C × gamma cabe em 1 h.

### MLP PyTorch (só o fold 0)

Arquitetura: 866 entradas → 1 camada de 866 neurónios (ReLU) → 16 saídas. Batch 256, `weight_decay=1e-4`, early stopping (paciência 15) pela loss de validação em 10% do fold de treino.

| Config | Macro F1 (fold 0) | Fit | Épocas | Melhor época |
|---|---|---|---|---|
| SGD lr=1e-2, momentum 0,9, balanced | **0,4454** | 5,9 s | 33 | 17 |
| Adam lr=1e-3, sem pesos | 0,4232 | 4,4 s | 19 | 3 |
| Adam lr=1e-3, balanced | 0,4183 | 5,2 s | 20 | 4 |

- Adam com lr=1e-3 entra em **overfitting** à 3.ª–4.ª época (a loss de validação sobe logo a seguir). Falta regularização: dropout, `weight_decay` maior, lr menor ou menos neurónios.
- O SGD treina de forma mais gradual e é o melhor dos três.
- Só 1 fold: não é comparável com as médias de 5 folds.

### Referência do grupo

LR (E1) 0,4503 · RF por defeito balanced (E2) 0,4209 · DT afinada (E2) 0,4027.

## Dicionário: o que os dados mostraram

- **NT1, NT2, NT3 — filtro de idade do questionário (PROXY FORTE).** O "Não aplicável" da NT1/NT2 é ≈ 45% nas classes 0–8, 90% na 9 e 100% da 10 em diante; o da NT3 é 100% nas classes 0–1 e 10–15. O padrão de resposta diz a idade. Decidir na reunião, como o IN24.
- **AW1:** "Não aplicável" = não tem emprego, caso a caso → redundante com MAINSTAT (100% n.a. nas classes 0 e 13–15).
- **PA7_NAC, PA8_NAC:** "Não aplicável" = homem, caso a caso → redundante com SEX.
- **Rastreios e vacina com faixas etárias por protocolo:** PA1 (gripe, gratuita aos 65+; vacinados sobem de 3% na classe 0 para 54% na 15), PA5/PA6 (colorretal 50–74), PA7 (mamografia 50–69).
- **AC_IN1** é derivada da AC2 (Sim = hospital, Não = intervenção médica) → retirar na v2. AC_IN2 = internamento entre os 312 casos hospitalares.
- **AL6** só se aplica a quem bebeu nos últimos 12 meses ("Não aplicável" = AL1 nunca/deixou), mas reaproveita os rótulos da AL1: confirmar o significado.

### Notas para o E1 (data_prep v2)

- PA1 tem datas AAAAMM (201810–201912 e "2018"): agrupar (ex.: Nunca / >1 ano / vacinado), em vez de uma categoria por data.
- PA5 tem o código `NR` (340 casos): tratar como "Sem resposta".
- AW2_COD tem `>= 181`: o `normalize_codes` converte-o em `181`.
- Mapas ordinais propostos para AL, AM, PA e AW2 estão no dicionário, já com os rótulos reais.

## Guia de tuning (resumo)

Mesmo `CV`, `scoring="f1_macro"`, tuning sempre sobre o Pipeline completo; Grid para ≤ 3 hiperparâmetros, Randomized para ≥ 4; grosso → fino; orçamento ≈ 1 h; o número oficial vem do `evaluate()` com hiperparâmetros fixos (o `best_score_` é otimista); `cv_results_` gravado em `tuning/`; 3 seeds nos candidatos finais. Notas: `n_jobs=8` ou `cache_size` ≤ 500 MB no SVM com 16 GB; `SVC(probability=True)` dá FutureWarning no sklearn 1.9.

## Como reproduzir

```bash
.venv/bin/python -m notebooks.E3_01_svm
.venv/bin/python -m notebooks.E3_02_mlp
```

## Próximo (fase 2, já a correr sobre a v1 como exploração)

Grelha grosseira do SVM (RBF C × gamma, linear C pequenos), ablação do bloco NT, MLP nos 5 folds com regularização e OOF. Repetir tudo na v2 (3/12).
