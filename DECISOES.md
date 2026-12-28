# Decisões do grupo — DAA 2026/27

Decisões que afetam os dados, a validação e a análise de anomalias. Cada uma tem o problema, a
evidência, as opções, a recomendação e o que foi decidido. Este ficheiro é:
- a **lista de tarefas do `data_prep.py` v2** (E1, quinta-feira 3/12);
- a **base das secções de preparação, validação e anomalias** do relatório;
- a resposta a "porque fizeram assim?" na defesa.

**Como usar na reunião:** para cada decisão, ler o problema, discutir, marcar a opção escolhida
(`[ ]` → `[x]`) e escrever uma linha em "Decisão". Uma decisão só muda numa reunião seguinte,
com nova entrada no histórico (no fim).

---

## Resumo

| # | Tema | Recomendação | Decidido |
|---|---|---|---|
| D1 | Variáveis que substituem a idade | Ficam no Kaggle; saem na análise de anomalias | ✔ (E1, 29/11) |
| D2 | Perguntas filtradas por idade (55+, NT) | Igual à D1 | ✔ (E1, 29/11) |
| D3 | Rastreios e vacinas com idade por protocolo | Ficam sempre; referir na interpretação | ✔ (E1, 29/11) |
| D4 | Limiar de anomalia | ≥ 3 grupos = anomalia; ≥ 4 = severa | ✔ (E1, 29/11) |
| D5 | Validação cruzada | Manter StratifiedKFold (5, seed 42) | ✔ (E1, 29/11) |
| D6 | Conteúdo do `data_prep` v2 | 7 alterações (tabela D6) | ✔ (E1, 29/11) |
| D7 | Formato do checkpoint | Repositório + `CHECKPOINT.md` | ✔ (E1, 29/11) |
| D8 | Escalas por tipo de modelo (v2) | Números nas árvores; one-hot na LR, SVM e MLP | ✔ (E1, 30/11) |
| D9 | Custo do modo anomalias | −0,078 na LR; −0,077 na RF | registado (E1, 30/11) |
| D10 | Modelo final | MLP ordinal + XGBoost + RF, com suavização; XGBoost no modo "anomalias" | ✔ (grupo, 27/12) |

**Ponto de partida (v1):** LR 0,4503 ± 0,0045 em validação cruzada e **0,45 no Kaggle**. A
validação cruzada prevê bem o score público.

---

## Fecho da Fase 1

**Decidido por:** E1, a 29/11, com base nas recomendações abaixo. **Validação pelo grupo:** quem discordar de alguma decisão diz até ao checkpoint (30/11); sem objeções, ficam aprovadas. Qualquer alteração entra no histórico.

### D1. Variáveis que substituem a idade

**Problema.** Algumas variáveis dizem a idade quase diretamente (reformado, viúvo, ano da
última gravidez). Ajudam o score, mas, se ficarem, as anomalias passam a refletir o estatuto
social e não o perfil de saúde: um reformado de 50 anos seria sempre "previsto mais velho".

**Evidência**
- Ablação com LR v1 (`notebooks/E1_03_proxies_idade.py`):

  | Retirar | Δ Macro F1 |
  |---|---|
  | HH_ACT (n.º de ativos no agregado) | −0,013 |
  | MARSTALEGAL (estado civil) | −0,007 |
  | MAINSTAT (situação de trabalho) | −0,005 |
  | IN24 (ano da última gravidez; Spearman −0,81) | −0,004 |
  | IN45 (idade em que deixou de fumar) | −0,002 |
  | IN47 (idade em que começou a fumar) | −0,002 |
  | IN4 (anos em Portugal, imigrantes) | 0,000 |
  | **Todas** | **−0,026** |

- A **IN47** quase não revela a idade: mediana entre 15 e 18 em todas as classes, Spearman 0,02
  (E1, E2).
- A **IN3** (anos desde o regresso a Portugal, emigrantes) cresce com a idade (mediana 5 → 38;
  Spearman 0,44) e não estava na lista.

**Opções**
- [x] **A.** Ficam no modelo do Kaggle; saem na versão para as anomalias. *Melhor score e
  anomalias interpretáveis; obriga a treinar duas versões do modelo final.*
- [ ] **B.** Saem de todo. *Uma só versão; perde cerca de 0,026 no Kaggle.*
- [ ] **C.** Ficam em todo o lado. *Mais simples; as anomalias perdem significado.*

**Recomendação:** **A**, com a lista final: IN24, IN4, IN45, IN3, MAINSTAT, MARSTALEGAL e
HH_ACT. A IN47 sai da lista.

**Decisão:** **Opção A.** Dois modos no `data_prep` v2: `modo="kaggle"` usa todas as variáveis; `modo="anomalias"` retira IN24, IN4, IN45, IN3, MAINSTAT, MARSTALEGAL e HH_ACT. A IN47 sai da lista (Spearman 0,02). O modelo final é treinado nos dois modos; o score do Kaggle vem do primeiro, as anomalias do segundo.

### D2. Perguntas que só foram feitas a certas idades

**Problema.** O questionário salta perguntas conforme a idade. O "Não aplicável" passa a dizer
de que lado da fronteira dos 55 a pessoa está, mesmo sem olhar para a saúde dela.

**Evidência**

| Perguntas | Só feitas a | Colunas |
|---|---|---|
| PC1A–PC1E, HA1A–HA1G, IN15 (cuidados pessoais, tarefas domésticas) | 55+ (100% n.a. abaixo, 0% a partir) | 13 |
| NT1–NT3, IN20–IN28 (contraceção, gravidez) | mulheres até aos 55 | 12 |

- **O modelo usa isto.** A F1 da LR por classe é máxima precisamente à volta dos 55:

  | 25–49 | 50–54 | 55–59 | 60–64 | 65+ |
  |---|---|---|---|---|
  | 0,28–0,38 | **0,64** | **0,65** | **0,62** | 0,27–0,48 |

- Se ficarem, nenhuma pessoa com menos de 55 pode ser prevista com mais de 55, e vice-versa. A
  análise de anomalias fica cega exatamente onde é mais interessante (envelhecimento precoce).

**Opções**
- [x] **A.** Mesma regra da D1: ficam no Kaggle; saem (com os indicadores `_NA`) na versão para
  as anomalias.
- [ ] **B.** Ficam só as respostas e perde-se a informação "foi perguntado" (fundir "Não
  aplicável" com a categoria mais frequente). *Esconde o filtro, mas distorce os dados.*
- [ ] **C.** Ficam em todo o lado.

**Recomendação:** **A**. É coerente com a D1 e não inventa dados.

**Decisão:** **Opção A.** O modo "anomalias" retira também as 25 colunas filtradas por idade (PC1A–PC1E, HA1A–HA1G, IN15, NT1–NT3, IN20–IN28) e os respetivos indicadores `_NA`. No modo "kaggle" ficam.

### D3. Rastreios e vacinas com faixas etárias por protocolo médico

**Problema.** Algumas práticas de saúde dependem da idade por recomendação médica, não por
filtro do questionário. Toda a gente responde, mas a resposta está muito ligada à idade.

**Evidência (E3)**
- PA1: vacina da gripe, gratuita a partir dos 65. Vacinados sobem de 3% (15–17) para 54% (85+).
- PA5 e PA6: rastreio colorretal (50–74).
- PA7: mamografia (50–69).

**Opções**
- [x] **A.** Ficam em todas as versões e são referidas ao interpretar as anomalias. *São
  comportamentos reais: um caso de 40 anos vacinado e rastreado é informativo.*
- [ ] **B.** Saem na versão para as anomalias, como a D1.

**Recomendação:** **A**.

**Decisão:** **Opção A.** PA1, PA5, PA6 e PA7 ficam nos dois modos. Na caracterização das anomalias, o E4 indica sempre se a pessoa está dentro da faixa etária do protocolo (gripe 65+, colorretal 50–74, mamografia 50–69).

### D4. Limiar de anomalia

**Problema.** É preciso definir, antes de ver os resultados finais, a partir de que distância
um erro passa a "anomalia de perfil".

**Evidência (OOF v1)**

| Modelo | Erro ≤ 1 grupo | ≥ 3 grupos | ≥ 4 grupos |
|---|---|---|---|
| LR (E1) | 84% | 513 (4,7%) | 166 (1,5%) |
| SVM RBF (E3) | 84% | 548 (5,0%) | 196 (1,8%) |
| RF (E2) | 81% | 680 (6,2%) | 244 (2,2%) |

Grupos adjacentes (por exemplo 40–44 e 45–49) são quase indistinguíveis, por isso um erro de 1
ou 2 grupos é ruído normal.

**Opções**
- [x] **A.** ≥ 3 grupos = anomalia; ≥ 4 = severa (proposta do E4).
- [ ] **B.** ≥ 2 grupos = anomalia. *Cerca de 16% dos casos: demasiados para caracterizar.*

**Regras comuns:** calculada só sobre OOF; apresentada como distância em grupos, nunca em
anos (os grupos 15–17 e 18–19 têm 3 e 2 anos, os restantes 5); e o E4 escreve a metodologia
(1 página) antes de ver os resultados finais.

**Recomendação:** **A**.

**Decisão:** **Opção A.** Anomalia = |previsto − real| ≥ 3 grupos; severa ≥ 4. Calculada só sobre OOF do modelo final em modo "anomalias"; reportada em grupos, nunca em anos. A metodologia (E4, 1 página) é escrita até 13/12, antes dos resultados finais.

### D5. Validação cruzada

**Problema.** Confirmar que o protocolo comum não tem fugas de informação e que prevê o Kaggle.

**Evidência**
- Cada pessoa é de um agregado diferente (10 962 HHID únicos), e nenhum agregado do teste
  aparece no treino. Não há risco de fuga por agregado, por isso não é preciso
  `StratifiedGroupKFold`.
- Validação cruzada 0,4503 vs. Kaggle 0,45 na LR.
- Desvio entre folds de 0,005–0,009: diferenças abaixo de cerca de 0,01 entre modelos não são
  conclusivas sem comparar fold a fold.

**Opções**
- [x] **A.** Manter `StratifiedKFold(5, shuffle=True, random_state=42)` e Macro F1 para tudo.
  Comparar modelos fold a fold quando a diferença for menor que 0,01.

**Recomendação:** **A**.

**Decisão:** **Opção A.** Mantém-se `StratifiedKFold(5, shuffle=True, random_state=42)` e Macro F1. Diferenças entre modelos menores que 0,01 só contam se o modelo ganhar em pelo menos 4 dos 5 folds.

### D6. Conteúdo do `data_prep.py` v2 (E1, quinta-feira, 3/12)

A v2 fica **congelada** a 3/12: a partir daí, todos os resultados comparáveis usam esta versão,
e o E2 e o E3 voltam a correr os seus modelos.

| # | Alteração | Porquê | Origem | ✔ |
|---|---|---|---|---|
| a | Mapas ordinais da coluna "Mapa ordinal proposto" de `dicionario/dicionario_final.csv` (156 variáveis). As nominais (ex.: IN43) ficam em one-hot | A ordem das escalas é informação que o one-hot perde, e reduz o n.º de colunas | todos | ✔ |
| b | Código "NR" → "Sem resposta" (IN19: 725, PA5: 340, SK5: 62) | É uma não-resposta com outro nome | E1 | ✔ |
| c | PA1: datas AAAAMM (2 383 casos, 10/2018–12/2019) → categoria "nos últimos 12 meses" | Hoje cada mês é uma categoria diferente | E1, E3 | ✔ |
| d | Retirar AC_IN1 (derivada da AC2) e IN62 (99,0% "Não aplicável") | Redundante e quase constante | E3, E1 | ✔ |
| e | IN55–IN59: ficam numéricas, sem cortar os extremos | São quantidades reais, não códigos | E1 | ✔ |
| f | IN24: casos impossíveis (ex.: 15–17 anos com gravidez em 2003) ficam como estão | Corrigir seria inventar; o E4 avalia-os nas anomalias | E1 | ✔ |
| g | `load_xy(modo="kaggle" \| "anomalias")`: o modo "anomalias" aplica a D1 e a D2 | Ninguém retira colunas à mão; as duas versões ficam reproduzíveis | E1 | ✔ |
| h | IN16: as 5 602 células vazias → "Não aplicável" | O vazio quer dizer que não foi ao dentista (ver IN17) | E1 | ✔ |
| i | Indicadores `_NA` decididos só no treino e aplicados ao teste; sai o `PE9_NA` | Treino e teste ficam sempre com as mesmas colunas | E1 | ✔ |
| j | AW2_COD e SS1: a escala inclui os valores de topo já convertidos ("181", "6") | O `normalize_codes` muda o nome dessas categorias | E1 | ✔ |

**Ficam como estão:** AW1 ("Não aplicável" = não trabalha) e PA7_NAC/PA8_NAC ("Não aplicável" =
homem). São redundantes com MAINSTAT e SEX, mas não fazem mal.

**Decisão:** **Aprovadas as 10 alterações (a–j).** A v2 é congelada na quinta-feira, 3/12; a partir daí o E2 e o E3 voltam a correr os modelos sobre ela e o `REGISTO.md` passa a indicar `v2`.

### D7. Formato do checkpoint (30/11)

**Proposta.** Mostrar o repositório: `CHECKPOINT.md` (resumo com figuras), `REGISTO.md`
(todos os resultados) e o dicionário final. O E4 coordena.

| Bloco | Quem | Tempo |
|---|---|---|
| Dados, códigos especiais e filtros de idade; protocolo e baseline LR | E1 | 3 min |
| Árvore de Decisão e Random Forest | E2 | 2 min |
| SVM e MLP: resultados e custo | E3 | 2 min |
| Onde o modelo erra, caracterização e plano | E4 | 3 min |

**Decisão:** **Aprovado.** Mostra-se o repositório (`CHECKPOINT.md`, `REGISTO.md`, dicionário final), pela ordem e tempos da tabela. O E4 coordena e fecha com o plano.

### D8. Como as escalas entram em cada tipo de modelo

**Evidência (CV comum, v2):** com as escalas como números, a RF sobe de 0,4209 para 0,4317, mas a LR desce de 0,4503 para 0,4327. Com as escalas em one-hot, a LR fica em 0,4507.

**Porquê:** com números, a LR é obrigada a um efeito em linha reta; as árvores só fazem cortes. Normalizar as colunas 0/1 custava mais 0,007 à LR.

**Decisão:** **Aprovado (E1, 30/11).** Árvores (`scale=False`): escalas como números. LR, SVM e MLP (`scale=True`): escalas em one-hot. As colunas 0/1 nunca são normalizadas.

### D9. Custo do modo "anomalias"

**Evidência (v2):** LR 0,4507 → 0,3731 (−0,078); RF 0,4317 → 0,3551 (−0,077). Na v1, retirar só as variáveis que substituem a idade custava 0,026: cerca de dois terços da perda vêm das perguntas filtradas pela idade.

**Decisão:** **Registado (E1, 30/11).** Confirma a D2: as anomalias calculam-se no modo "anomalias".

### D10. Modelo final

**Decisão (27/12, grupo; substitui a de 24/12):**
- **Kaggle:** 0,3 MLP ordinal (5 redes) + 0,4 XGBoost (3 seeds) + 0,3 RF (3 seeds), com suavização de 30% pelos grupos vizinhos. No código: `mlpord_xgb_rf`.
- **Anomalias:** mantém-se o XGBoost no modo "anomalias" (0,3963), um modelo só e mais fácil de interpretar.

**Evidência:** no teste final, numa divisão nunca usada (seed 99) e com a regra definida antes, obteve 0,5055 ± 0,0083. O mesmo ensemble com o MLP normal obteve 0,4979 (+0,0076, 5/5 folds). Kaggle: 0,50.

**Cuidados:** o valor a citar é 0,5055 (seed 99). O 0,5078 da divisão 42 é otimista, porque foi usada na procura. Na confirmação anterior, este candidato ganhou em 5/5 folds (seed 2026) e em 3/5 (seed 11); por isso se fez o teste final. Todas as divisões usam as mesmas pessoas.

**Antes (24/12):** ensemble MLP + XGBoost, 0,4956 no CV comum e 0,48 no Kaggle.

---

## Ações resultantes

| Ação | Quem | Até |
|---|---|---|
| `DECISOES.md` preenchido no repositório | E1 | ✔ 29/11 |
| Objeções às decisões (se houver) | E2, E3, E4 | seg 30/11 |
| Checkpoint | todos | seg 30/11 |
| `data_prep.py` v2 congelado (D1, D2, D6) | E1 | qui 3/12 |
| Hipóteses de features e caracterização v1 | E4 | qui 3/12 |
| Voltar a correr DT, RF, SVM e MLP sobre a v2 | E2, E3 | depois de 3/12 |
| Metodologia de discrepância (1 página, antes dos resultados finais) | E4 | dom 13/12 |

## Ponto de situação (29/11)

| Elemento | Feito | Falta / bloqueios |
|---|---|---|
| E1 | data_prep v1, evaluate(), baselines (CV 0,4503 · Kaggle 0,45), análise exploratória, ablação, dicionário final | |
| E2 | DT (defeito e GridSearch: 0,4027), RF por defeito (0,4209), dicionário CD/BM/PE/SK | |
| E3 | Guia de tuning, SVM (RBF balanced 0,4435; OOF 0,4378), MLP num fold (0,4454), dicionário | |
| E4 | Caracterização, matriz de confusão, anomalias do baseline, esqueleto do relatório, dicionário | |

---

## Histórico

| Data | Decisão | Alteração |
|---|---|---|
| 29/11 | D1–D7 | Primeira versão (propostas) |
| 29/11 | D1–D7 | Decididas pelo E1 com as opções recomendadas; a validar pelo grupo até 30/11 |
| 27/12 | D10 | Modelo final passa a MLP ordinal + XGBoost + RF, com suavização (teste final na seed 99) |
