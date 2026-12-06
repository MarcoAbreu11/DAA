# Hipóteses de Feature Engineering (E4 → E2)

Com base na caracterização estatística inicial dos grupos etários (`notebooks/E4_02_caracterizacao.py` e `figures/E4_testes_caracterizacao.csv`), propõem-se 5 novos agregados linha a linha (sem *data leakage*) para testar na ablação sobre a `v2`.

## 1. Índice de Limitações Sensoriais e Motoras (`FE_PL_SCORE` e `FE_N_LIMITACOES`)
* **Bloco:** `PL1` a `PL9_tot`
* **Evidência estatística:** `PL7` ($V = 0{,}2920$), `PL6` ($V = 0{,}2821$), `PL1` ($V = 0{,}2406$), `PL9_tot` ($V = 0{,}2239$) e `PL5` ($V = 0{,}2106$) estão entre os 16 preditores mais fortes do questionário.
* **Proposta de construção:**
  * `FE_PL_SCORE`: soma das escalas ordinais de dificuldade de `PL1` a `PL9_tot` (após conversão numérica na `v2`).
  * `FE_N_LIMITACOES`: contagem de funções em que o indivíduo reporta `"Alguma dificuldade"` ou superior.
  * *Nota:* Não misturar `PC1*` nem `HA1*` neste índice geral, pois são filtradas por idade ($\ge 55$ anos) e saem no modo `anomalias`.

## 2. Índice Composto de Saúde Geral e Dor (`FE_SAUDE_COMP` e `FE_DOR_SCORE`)
* **Blocos:** `HS1–HS3` e `PN1–PN2`
* **Evidência estatística:** `HS2` ($V = 0{,}4406$), `HS3` ($V = 0{,}3170$) e `HS1` ($V = 0{,}2915$) surgem no Top 5 global de associação com a idade.
* **Proposta de construção:**
  * `FE_SAUDE_COMP`: combinação ordinal de `HS1` (saúde autopercecionada invertida: `Muito bom = 0` a `Mau = 3`) + `HS2` (doença prolongada: `0/1`) + `HS3` (limitação nas atividades diárias: `0` a `2`).
  * `FE_DOR_SCORE`: produto ou soma de `PN1` (intensidade da dor, `0–3`) com `PN2` (interferência no dia a dia, `0–3`).

## 3. Score de Padrão Alimentar (`FE_DIETA_IN` e `FE_DIETA_DH`)
* **Bloco:** `DH1–IN71` (incluindo `IN29–IN42`, que estavam posicionadas junto ao bloco `PE`)
* **Evidência estatística:** `IN38` ($V = 0{,}2714$), `IN31` ($V = 0{,}2177$) e `IN41` ($V = 0{,}2016$) apresentam associação com a idade superior à escolaridade (`HATLEVEL`) e ao rendimento (`HHINCOME`).
* **Proposta de construção:**
  * `FE_DIETA_IN`: soma/contagem dos indicadores alimentares binários `IN30–IN42` (tolerando valores em falta com `min_count`).
  * `FE_DIETA_DH`: média ordinal da frequência de consumo regular em `DH1`, `DH3`, `DH5`, `DH6` e `IN71`.

## 4. Carga de Sintomas Depressivos (`FE_PHQ8_SCORE`)
* **Bloco:** `MH1A–MH1H`
* **Evidência:** As 8 variáveis correspondem à escala clínica PHQ-8 (`Nunca = 0` a `Quase todos os dias = 3`).
* **Proposta de construção:** Soma das 8 colunas (`0` a `24`, com `min_count=6`), condensando 8 colunas ordinais num indicador único de sintomatologia depressiva, análogo ao `FE_N_DOENCAS`.

## 5. Isolamento Social (`FE_ISOLAMENTO_SOCIAL`) e Consumo de Álcool (`FE_ALCOOL_SCORE`)
* **Blocos:** `SS1–SS3` e `AL1–AL6`
* **Evidência:** Blocos previstos no plano de *feature engineering* ainda ausentes da `src/features.py` v1.
* **Proposta de construção:**
  * `FE_ISOLAMENTO_SOCIAL`: combinação ordinal invertida de `SS1` (n.º de pessoas próximas), `SS2` (interesse dos outros) e `SS3` (facilidade de ajuda dos vizinhos).
  * `FE_ALCOOL_SCORE`: interação entre frequência de consumo (`AL1`) e frequência de episódios de consumo excessivo (`AL6`), distinguindo consumo regular moderado (mais comum em faixas mais velhas) de *binge drinking* (mais típico de jovens adultos).
