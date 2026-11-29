# Checkpoint — 30/11/2026

Prever o grupo etário (16 classes) a partir do perfil de saúde, hábitos e situação
socioeconómica (Inquérito Nacional de Saúde 2019) e usar os erros do modelo para encontrar
perfis que não batem com a idade.

**Ordem:** E1 dados e protocolo → E2 árvores → E3 SVM e MLP → E4 erros, caracterização e plano.

---

## 1. Dados (E1)

- Treino: 10 962 pessoas × 236 variáveis + alvo. Teste: 3 655 pessoas.
- 16 classes desequilibradas: 172 casos (18–19) a 1 062 (60–64).

![Distribuição do alvo](figures/E1_alvo.png)

**Códigos especiais.** "Não aplicável" = pergunta não feita (filtro do questionário), por isso é
informação: fica como categoria, ou como indicador `<col>_NA` nas numéricas. "Sem resposta" =
pergunta feita sem resposta: é valor em falta, imputado dentro do pipeline.

**O questionário revela a idade.**

| Perguntas | Só foram feitas a | Colunas |
|---|---|---|
| Cuidados pessoais e tarefas domésticas (PC, HA, IN15) | quem tem 55+ | 13 |
| Gravidez e contraceção (NT, IN20–IN28) | mulheres até aos 55 | 12 |

Além disso, várias variáveis substituem a idade: reformado, viúvo, n.º de ativos no agregado,
ano da última gravidez (Spearman −0,81), idade em que deixou de fumar.

**Dicionário:** 236 variáveis com contexto, relevância esperada, 156 mapas ordinais propostos e
alertas → [`dicionario/dicionario_final.csv`](dicionario/dicionario_final.csv).

## 2. Protocolo (E1)

- `src/data_prep.py` (v1): lê tudo como texto, normaliza os valores de topo (">=7" → 7),
  converte HHMM → minutos, retira identificadores, constantes e colunas quase constantes, e
  trata os códigos especiais.
- Imputação, normalização e one-hot **dentro do pipeline**, ajustados só no fold de treino.
- `src/evaluate.py`: StratifiedKFold (5 folds, shuffle, seed 42), **Macro F1**, previsões
  **OOF** gravadas em `oof/`. Todos usam o mesmo CV, por isso os resultados são comparáveis.
- Registo de todas as experiências: [`REGISTO.md`](REGISTO.md).

## 3. Baselines (validação cruzada, v1)

| Modelo | Autor | Macro F1 | Acerta | ≤ 1 grupo |
|---|---|---|---|---|
| Dummy (classe mais frequente) | E1 | 0,011 | — | — |
| **Logistic Regression** (L2, C=0,1) | E1 | **0,450 ± 0,005** | 46% | 84% |
| SVM RBF (C=1, balanced) | E3 | 0,444 ± 0,007 | 45% | 84% |
| MLP PyTorch (SGD, balanced) — só 1 fold | E3 | 0,445 | — | — |
| Random Forest (defeito, balanced) | E2 | 0,421 ± 0,009 | 43% | 81% |
| Árvore de Decisão (GridSearch) | E2 | 0,403 ± 0,009 | — | — |

- **Kaggle (LR):** Public Score **0,45** (validação cruzada 0,4503: o CV prevê bem o Kaggle).
- **Sem as variáveis que substituem a idade:** LR 0,424 (−0,026).
- **Pesos de classe:** ajudam a RF (+0,013) e o SVM RBF (+0,020); não ajudam a LR nem a DT.
- **O modelo raramente se engana por muito:** 84% das previsões ficam a ≤ 1 grupo de distância.

## 4. Onde o modelo erra (E4)

![Matriz de confusão do baseline](figures/E4_matriz_confusao_baseline.png)

- F1 por classe (LR): 15–17 anos 0,78 (estudantes); **50–64 anos 0,62–0,65**, precisamente
  na fronteira dos 55 do questionário; 25–49 anos só 0,28–0,38 (perfis de saúde parecidos).
- Anomalias no baseline (≥ 3 grupos de distância): 513 casos (4,7%), 166 severas (≥ 4).

![Erro ordinal](figures/E4_erro_ordinal.png)

## 5. Plano (E4)

| Data | O quê |
|---|---|
| Qui 3/12 | `data_prep` v2 (mapas ordinais, decisões D1–D5) e hipóteses de features (E4) |
| Qua 9/12 | Feature engineering (E2) |
| Dom 13/12 | DT, RF, XGBoost, SVM e MLP afinados com OOF; metodologia de discrepância (E4) |
| 17–23/12 | Modelo final, interpretabilidade e anomalias |
| Sáb 2/1 | Entrega do relatório e do código (ZIP) |

Decisões tomadas na reunião de 29/11: [`DECISOES.md`](DECISOES.md).
