# Decisões do grupo — DAA 2026/27

Registo das decisões que afetam os dados, a validação e a análise. Cada decisão tem a proposta,
a evidência e o que ficou decidido. É a lista de tarefas do `data_prep.py` v2 (E1, 3/12) e serve
de base às secções de preparação e de anomalias do relatório.

---

## Reunião de 29/11 (preparação do checkpoint)

Presentes: E1 ☐ · E2 ☐ · E3 ☐ · E4 ☐

### D1. Variáveis que substituem a idade

**Proposta (E1):** ficam no modelo do Kaggle (são legítimas e ajudam o score) e saem da versão
usada na análise de anomalias. A IN47 sai da lista.

**Evidência**
- Ablação com LR v1 (`notebooks/E1_03_proxies_idade.py`): retirar as 7 custa −0,026
  (0,4503 → 0,4242). A que pesa mais é a HH_ACT (−0,013); a IN4 não custa nada (+0,0003).
- IN47 (idade em que começou a fumar): mediana 15–18 em todas as classes, Spearman 0,02 (E1, E2).
  Quase não revela a idade.
- Lista proposta: IN24, IN4, IN45, MAINSTAT, MARSTALEGAL, HH_ACT, IN3 (anos desde que regressou
  a Portugal; Spearman 0,44).

**Decisão:** ______________________________________________

### D2. Perguntas que só foram feitas a certas idades (filtros do questionário)

**Proposta (E1):** mesma regra da D1. Ficam no modelo do Kaggle; na versão para as anomalias
retiram-se estas colunas (e os respetivos indicadores `_NA`).

**Evidência**
- **Só 55+:** PC1A–PC1E, HA1A–HA1G, IN15 (13 colunas). "Não aplicável" em 100% dos casos abaixo
  dos 55 e em 0% a partir dos 55.
- **Só mulheres até 55:** NT1–NT3, IN20–IN28 (12 colunas; E1 e E3). Numa mulher, "Não aplicável"
  indica mais de 55.
- **Sinal no baseline:** a F1 da LR é máxima precisamente em torno da fronteira dos 55
  (50–54: 0,64 · 55–59: 0,65 · 60–64: 0,62) face a 0,28–0,38 nos grupos 25–49. O modelo usa o
  filtro para separar 50–54 de 55–59.
- Consequência para as anomalias: nenhum caso consegue atravessar a fronteira dos 55 se estas
  colunas ficarem.

**Decisão:** ______________________________________________

### D3. Variáveis com faixas etárias por protocolo médico (não são filtros)

**Proposta (E1):** ficam em todas as versões. São comportamentos de saúde reais (a pessoa fez ou
não fez), mas têm de ser referidas na interpretação das anomalias.

**Evidência (E3):** PA1 = vacina da gripe (gratuita a partir dos 65; vacinados sobem de 3% para
54%), PA5/PA6 = rastreio colorretal (50–74), PA7 = mamografia (50–69).

**Decisão:** ______________________________________________

### D4. Limiar de anomalia

**Proposta (E4):** distância |previsto − real| ≥ 3 grupos = anomalia; ≥ 4 = anomalia severa.
Calculada só sobre OOF e apresentada como distância em grupos, nunca em anos.

**Evidência (LR v1):** 513 casos (4,7%) com ≥ 3 grupos, 166 com ≥ 4. SVM RBF: 548 e 196.

**Decisão:** ______________________________________________

### D5. Conteúdo do `data_prep.py` v2 (E1, quinta-feira, 3/12)

| # | Alteração | Origem | Decisão |
|---|---|---|---|
| a | Mapas ordinais da coluna "Mapa ordinal proposto" de `dicionario/dicionario_final.csv` (156 variáveis). As nominais (ex.: IN43, segundo o E2) ficam em one-hot | todos | ☐ |
| b | Código "NR" (IN19, PA5, SK5) → "Sem resposta" | E1 | ☐ |
| c | PA1: datas AAAAMM ("201910") → categoria "nos últimos 12 meses" | E1, E3 | ☐ |
| d | Retirar AC_IN1 (derivada da AC2) e IN62 (99,0% "Não aplicável") | E3, E1 | ☐ |
| e | IN55–IN59: ficam numéricas, sem cortar os extremos | E1 | ☐ |
| f | IN24: casos impossíveis (ex.: 15–17 anos com gravidez em 2003) ficam como estão; o E4 avalia nas anomalias | E1 | ☐ |
| g | Opção `load_xy(modo="anomalias")`, que aplica a D1 e a D2, para ninguém retirar colunas à mão | E1 | ☐ |

**Notas:** AW1 ("Não aplicável" = não tem emprego) e PA7_NAC/PA8_NAC ("Não aplicável" = homem)
são redundantes com MAINSTAT e SEX, mas não fazem mal: ficam, salvo decisão em contrário.

### D6. Formato do checkpoint

**Proposta:** mostrar o repositório: `CHECKPOINT.md` (resumo com figuras), `REGISTO.md`
(todos os resultados) e `dicionario/dicionario_final.csv`. Ordem: E1 → E2 → E3 → E4, com o
E4 a coordenar e a fechar com o plano.

**Decisão:** ______________________________________________

### Ponto de situação

| Elemento | Feito | Falta / bloqueios |
|---|---|---|
| E1 | data_prep v1, evaluate(), baselines, 1.ª submissão, análise exploratória, ablação, dicionário final | Score do Kaggle no registo |
| E2 | DT (defeito e GridSearch), RF (defeito), dicionário CD/BM/PE/SK | |
| E3 | Guia de tuning, SVM (tempos e OOF), MLP num fold, dicionário | |
| E4 | Caracterização, matriz de confusão, anomalias do baseline, esqueleto do relatório, dicionário | |
