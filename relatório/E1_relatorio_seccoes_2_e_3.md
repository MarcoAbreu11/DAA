# 2. Dados, análise exploratória e caracterização base

## 2.1 Os dados e a variável-alvo

O conjunto de treino tem 10 962 pessoas e 236 variáveis explicativas, além do alvo. O conjunto de teste tem 3 655 pessoas e as mesmas 236 variáveis. Cada linha corresponde a um respondente do inquérito e cada pessoa do treino pertence a um agregado familiar diferente. Nenhum agregado do teste aparece no treino, pelo que não há risco de fuga de informação entre pessoas da mesma casa.

O alvo, AGE_RANGE, divide a idade em 16 grupos ordenados. As classes são desequilibradas (Figura 1): a maior, dos 60 aos 64 anos, tem 1 062 pessoas, e a menor, dos 18 aos 19, tem 172, cerca de seis vezes menos. Os dois primeiros grupos são também mais estreitos do que os restantes (três e dois anos, em vez de cinco), o que ajuda a explicar a sua dimensão. Este desequilíbrio justifica o uso do Macro F1, que dá o mesmo peso a todas as classes, e a estratificação da validação cruzada (secção 3.2).

![Distribuição dos grupos etários](../figures/E1_alvo.png)

**Figura 1.** Número de pessoas por grupo etário no conjunto de treino.

## 2.2 Códigos especiais e limpeza

O questionário usa dois códigos que parecem valores em falta, mas têm significados diferentes. Distingui-los foi a decisão mais importante da preparação dos dados.

**Tabela 1.** Códigos especiais no conjunto de treino.

| Código | Significado | Peso nas células | Tratamento |
|---|---|---|---|
| “Não aplicável” | A pergunta não foi feita àquela pessoa | 27,5% (109 variáveis) | Mantido como informação |
| “Sem resposta” / “NR” | A pessoa não respondeu | 0,7% | Valor em falta, imputado |

O “Não aplicável” resulta da estrutura do questionário. Por exemplo, só se pergunta a idade em que deixou de fumar a quem é ex-fumador. Imputar estas células inventaria respostas a perguntas que não foram feitas, e apagaria informação útil. Os valores verdadeiramente em falta são, pelo contrário, muito raros.

Foram ainda corrigidos quatro casos particulares:

- Os valores de topo em texto passaram a números (por exemplo, “>=7” passou a 7).
- As durações em formato HHMM (PE7 e PE9) passaram a minutos.
- As datas da última vacina da gripe (PA1) foram agrupadas numa única categoria, “vacinado nos últimos 12 meses”.
- As 5 602 células vazias da IN16 passaram a “Não aplicável”, por corresponderem a quem não foi ao dentista.

Foram retiradas 12 variáveis. Dez saíram por decisão: os identificadores, as constantes, a data da entrevista, as variáveis regionais redundantes, uma variável calculada a partir de outra (AC_IN1) e uma com 99% de “Não aplicável” (IN62). As outras duas (AC1A e IN13) saíram por terem o mesmo valor em pelo menos 99% das pessoas.

Os outliers foram analisados pela regra do intervalo interquartil e não foram removidos. Nas variáveis com mais casos assinalados, como os dias por semana de desporto (PE6, 17%), os valores são respostas possíveis: a regra assinala-os porque a maioria das pessoas responde zero. Algumas variáveis têm extremos mais difíceis de interpretar, como a IN55, com mediana 50 e máximo 7 000. Como a unidade não está documentada, corrigi-los seria arbitrário.

## 2.3 Relação das variáveis com a idade

A associação com o grupo etário foi medida com o coeficiente de Spearman nas variáveis numéricas e ordinais, e com o teste do qui-quadrado e o V de Cramér nas categóricas. As 194 variáveis categóricas testadas têm todas p < 0,05. Com quase 11 mil pessoas, até associações fracas são estatisticamente significativas, e por isso a comparação entre variáveis baseou-se no V de Cramér, que mede a intensidade da associação.

**Tabela 2.** Variáveis com associação forte à idade, excluindo as perguntas feitas só a certas idades.

| Variável | Medida | Leitura |
|---|---|---|
| HH_ACT (pessoas ativas no agregado)* | Spearman −0,66 | Diminui com a idade |
| HATLEVEL (escolaridade) | Spearman −0,55 | Os mais velhos têm menos escolaridade |
| HS1 (saúde autoavaliada) | Spearman −0,54 | A perceção de saúde piora com a idade |
| PL7 (dificuldade funcional) | Spearman +0,43 | As dificuldades aumentam |
| MAINSTAT (situação de trabalho) | V de Cramér 0,42 | Estudantes nos mais novos, reformados nos mais velhos |
| CD1G (artroses) | V de Cramér 0,34 | De 2% aos 15–17 anos para 64% aos 85 ou mais |
| CD1E (hipertensão) | V de Cramér 0,33 | De 1% aos 15–17 anos para 60% aos 85 ou mais |

\* Significado inferido a partir dos valores, por não constar da descrição dos dados.

A saúde é um dos sinais mais claros. A percentagem de pessoas que avaliam a sua saúde como boa ou muito boa desce de 91% aos 15–17 anos para 42% aos 55–59 e para 13% aos 85 ou mais. A escolaridade reflete sobretudo uma diferença entre gerações, e não um efeito do envelhecimento.

Nem todas as relações são lineares. O IMC mediano sobe de 21,6 aos 15–17 anos para 27,1 aos 70–74, e depois desce para 25,5 no grupo dos 85 ou mais (Figura 2). As caixas sobrepõem-se muito entre grupos vizinhos, o que mostra que o IMC, por si só, distingue mal as idades.

![IMC por grupo etário](../figures/E1_box_IMC.png)

**Figura 2.** Distribuição do IMC por grupo etário (sem valores extremos).

Há também variáveis redundantes entre si, sobretudo dentro do mesmo tema. É o caso de duas perguntas sobre dificuldades funcionais (PL6 e IN9, correlação de 0,87) e das datas das últimas medições do colesterol e da glicemia (PA3 e PA4, 0,87). Não foram retiradas nesta fase: os modelos usados toleram a redundância e o filtro por correlação testado mais tarde não trouxe ganhos (secção 4).

## 2.4 Variáveis que revelam a idade

A análise mostrou que uma parte das variáveis revela a idade sem descrever o perfil de saúde da pessoa. Dividem-se em dois grupos:

- **Sete variáveis que substituem a idade:** o ano da última gravidez (IN24, Spearman −0,81), os anos a viver em Portugal (IN4) ou desde o regresso ao país (IN3), a idade em que deixou de fumar (IN45), a situação de trabalho (MAINSTAT), o estado civil (MARSTALEGAL) e o número de pessoas ativas no agregado (HH_ACT).
- **Vinte e cinco perguntas filtradas pela idade:** as dificuldades nos cuidados pessoais (PC1A a PC1E e IN15) e nas tarefas domésticas (HA1A a HA1G) só foram perguntadas a partir dos 55 anos. As perguntas NT1 a NT3 e IN20 a IN28 só foram feitas a mulheres até essa idade. Basta saber se a pergunta foi feita para saber de que lado dos 55 anos está a pessoa.

Estas variáveis são legítimas para prever a idade, mas prejudicam a deteção de anomalias. Um reformado de 50 anos seria assinalado pela sua situação de trabalho, e não pela sua saúde. Por isso, os dados são preparados em dois modos: o modo “kaggle”, com todas as variáveis, e o modo “anomalias”, sem estas 32. O custo desta separação é apresentado na secção 3.3.

---

# 3. Preparação, validação e baseline

## 3.1 Pré-processamento

O pré-processamento está dividido em duas partes, consoante aprende ou não com os dados.

A primeira aplica apenas regras fixas e corre uma vez, antes da validação. Converte 81 escalas ordenadas em números (por exemplo, de “Nenhuma dificuldade” = 0 a “Não consegue de todo” = 3) e 76 variáveis de resposta Sim/Não em 0 e 1. Nas variáveis convertidas em números, o “Não aplicável” dá origem a um indicador próprio, de 0 ou 1. Nas categóricas, mantém-se como categoria. O mesmo se fez com respostas que não cabem na escala, como “deixou de consumir álcool”. O resultado são 324 variáveis no modo “kaggle” e 262 no modo “anomalias”.

A segunda parte aprende com os dados e está dentro do *pipeline* de cada modelo. Por isso, é ajustada apenas com os dados de treino de cada fold, o que evita fugas de informação:

- **variáveis contínuas:** imputação pela mediana e, nos modelos lineares, SVM e MLP, normalização;
- **variáveis 0/1:** imputação pela moda, sem normalização;
- **variáveis categóricas:** imputação pela moda e codificação one-hot.

A forma como as escalas entram depende do modelo. Com as escalas como números, a Random Forest melhorou de 0,4209 para 0,4317, mas a Regressão Logística desceu de 0,4503 para 0,4327. A Regressão Logística fica obrigada a assumir que cada nível da escala tem o mesmo efeito, enquanto as árvores só precisam da ordem. Optou-se, assim, por usar números nas árvores e one-hot na Regressão Logística, no SVM e na MLP. Com esta opção, a Regressão Logística recuperou para 0,4507.

## 3.2 Validação e métrica

Todos os modelos individuais foram avaliados com o mesmo esquema: validação cruzada estratificada com 5 folds, baralhada e com seed 42. A estratificação mantém a proporção de cada grupo etário em todos os folds, o que é importante quando a menor classe tem 172 pessoas. Como os folds são iguais para todos, os modelos podem ser comparados fold a fold. Essa comparação é necessária quando a diferença entre dois modelos é inferior a 0,01, porque o desvio entre folds é dessa ordem.

Nos ensembles finais compararam-se muitas configurações sobre esta mesma divisão, o que torna o resultado da melhor otimista. Por isso, as candidatas foram confirmadas noutras divisões das mesmas pessoas, e a escolha final fez-se numa divisão nunca usada (seed 99), com a regra de decisão definida antes. É desse teste que vem o valor do modelo final, apresentado na secção 7, que não deve ser comparado diretamente com os valores da seed 42.

A métrica principal é o Macro F1, a mesma da competição. As previsões de cada pessoa são feitas por um modelo que não a viu no treino (previsões *out-of-fold*) e ficam guardadas. São elas que alimentam a análise de erros e a deteção de anomalias. Como as classes são ordenadas, acompanharam-se também a percentagem de previsões a um grupo de distância, no máximo, e a de erros de três ou mais grupos.

Para o desequilíbrio, comparou-se cada modelo com e sem pesos de classe. O efeito depende do modelo: na primeira versão dos dados, os pesos ajudaram a Random Forest (+0,013) e o SVM RBF (+0,020), mas prejudicaram a Regressão Logística (−0,008). A decisão foi, por isso, tomada modelo a modelo.

## 3.3 Baselines e Regressão Logística

Os classificadores Dummy fixam o limite inferior. A Regressão Logística serve de referência para os modelos mais complexos.

**Tabela 3.** Baselines em validação cruzada (média ± desvio entre folds) e score público no Kaggle.

| Modelo | Dados | Macro F1 (CV) | Kaggle |
|---|---|---|---|
| Dummy (classe mais frequente) | v1 | 0,0110 ± 0,0000 | — |
| Dummy (estratificado) | v1 | 0,0611 ± 0,0030 | — |
| Regressão Logística L2, C = 0,1 | v1 | 0,4503 ± 0,0045 | 0,45 |
| Regressão Logística L2, C = 0,1 | v2 | 0,4507 ± 0,0070 | — |
| **Regressão Logística L1, C = 0,3** | v2 | **0,4591 ± 0,0075** | **0,48** |

Na segunda versão dos dados testaram-se cinco valores de C (de 0,01 a 1) com regularização L2, com e sem pesos, e uma configuração com regularização L1. A L1 obteve o melhor resultado e superou a melhor L2 em quatro dos cinco folds. O modelo treinado com todos os dados tem 66% dos pesos a zero e não usa 81 das 773 colunas, pelo que a L1 funciona como uma seleção de variáveis integrada no treino. O resultado é também estável: repetido com três seeds, o Macro F1 variou apenas entre 0,4590 e 0,4592.

A Regressão Logística L1 acerta no grupo exato em 47% dos casos e fica a um grupo de distância, no máximo, em 85%. Os erros de três ou mais grupos são 4,2%. O desempenho varia muito entre classes: o F1 é de 0,81 aos 15–17 anos, onde quase todos são estudantes, e de 0,26 aos 30–34. Sobe para 0,62 a 0,65 entre os 50 e os 64 anos, junto à idade em que mudam os filtros do questionário descritos na secção 2.4.

**Tabela 4.** Custo de retirar as 32 variáveis que revelam a idade (dados v2).

| Modelo | Modo “kaggle” | Modo “anomalias” | Diferença |
|---|---|---|---|
| Regressão Logística L2 | 0,4507 | 0,3731 | −0,078 |
| Regressão Logística L1 | 0,4591 | 0,3769 | −0,082 |
| Random Forest (100 árvores) | 0,4317 | 0,3551 | −0,077 |
| XGBoost (média de 3 seeds) | 0,4748 | 0,3963 | −0,079 |

A perda é semelhante nos quatro modelos, cerca de 0,08 (Tabela 4). Numa experiência anterior, com a primeira versão dos dados, retirar apenas sete variáveis que substituem a idade custou 0,026.[^1] A maior parte da perda parece, portanto, vir das perguntas filtradas: os modelos usavam a estrutura do questionário para estimar a idade. Por esse motivo, as anomalias da secção 9 são calculadas apenas no modo “anomalias”.

[^1]: Nessa experiência, a lista incluía a IN47 (idade em que começou a fumar) em vez da IN3. A IN47 foi depois retirada da lista por quase não se relacionar com a idade (Spearman 0,02).
