# E3 — Preparação do checkpoint (seg 30/11)

**O teu bloco:** "SVM e MLP: resultados e custo" — **2 minutos**, depois do E2 (árvores) e antes do E4 (erros e plano).
**Formato (D7):** mostra-se o repositório: `CHECKPOINT.md`, `REGISTO.md` e o dicionário final.

---

## 1. Guião (≈ 2 min)

> **[SVM — 45 s]**
> "Eu fiquei com o SVM e o MLP. No SVM comparei o kernel linear e o RBF, com e sem pesos de classe, nos mesmos 5 folds de todos, e medi o tempo de cada fold. O melhor foi o **RBF com pesos: 0,444**. Os pesos ajudam o RBF em +0,02, em todos os folds, mas não o linear. Um sinal importante: com C=1, **98% dos pontos de treino eram vetores de suporte**, ou seja, a margem estava larga demais. Por isso fiz já uma primeira grelha de C e gamma: com **C=3 e gamma=0,003 chega a 0,458**, e ganha à LR em 4 dos 5 folds. Custo: cerca de 15 s por fold, uma grelha de 24 combinações em 19 minutos."

> **[MLP — 45 s]**
> "O MLP está em PyTorch, como no PL8: Linear + ReLU, CrossEntropyLoss com pesos por classe, Adam ou SGD. Fi-lo com a interface do sklearn, por isso entra no mesmo pipeline e no mesmo `evaluate()` que os outros modelos. Tem early stopping com 10% do fold de treino, para nunca tocar no fold de avaliação. As curvas mostraram **overfitting à 3.ª ou 4.ª época com Adam**: a loss de treino desce e a de validação sobe. Com regularização — learning rate menor, dropout, weight decay e metade dos neurónios — chega a **0,450 nos 5 folds, empatado com a LR**. Treina em cerca de 5 s por fold."

> **[Resto — 30 s]**
> "Também escrevi o guia de tuning comum: mesmos folds, `f1_macro`, tuning sempre sobre o pipeline completo e orçamento de 1 h por modelo. E fiz o dicionário dos blocos AL, AM, AC, AW, HO, MD, NT, PA e UN. Daí saíram o filtro de idade do bloco NT (D2), os rastreios por protocolo (D3) e duas correções para a v2: as datas da PA1 e a AC_IN1, que é redundante. Próximo passo: depois da v2, a 3/12, grelha fina no SVM e RandomizedSearch no MLP."

**Se só tiveres 1 minuto:** diz os três números (SVM 0,458 afinado e 4/5 folds acima da LR; MLP 0,450, empatado; o overfitting do Adam) e o custo.

---

## 2. Números para saber de cor

Todos em v1, CV comum (StratifiedKFold 5, shuffle, seed 42), Macro F1 média ± desvio.

| Modelo | Macro F1 | Folds acima da LR | Treino/fold |
|---|---|---|---|
| LR (E1, referência) | 0,4503 ± 0,0045 · **Kaggle 0,45** | — | — |
| **SVM RBF C=3, γ=0,003, balanced** (`predict`) | **0,4579 ± 0,0050** | **4/5** | ≈ 15–65 s* |
| SVM RBF C=3, γ=0,003 (OOF com probabilidades) | 0,4482 ± 0,0080 | 2/5 | 57 s |
| SVM RBF C=1, balanced (fase 1) | 0,4435 ± 0,0067 | — | 13 s |
| SVM RBF C=1, sem pesos | 0,4236 ± 0,0104 | — | 14 s |
| SVM linear C=0,03, balanced (grelha) | 0,4533 ± 0,0046 | — | 35 s* |
| SVM linear C=1 | 0,421–0,423 | — | 16–19 s |
| **MLP Adam regularizado, ½ entradas** | **0,4497 ± 0,0042** | 2/5 (empate) | ≈ 5 s (29 s*) |
| MLP Adam regularizado, 1× entradas | 0,4423 ± 0,0068 | — | — |
| MLP SGD, balanced | 0,4415 ± 0,0027 (o mais estável) | — | ≈ 6 s |
| MLP SGD, sem pesos | 0,4334 ± 0,0089 | — | — |
| MLP Adam lr=1e-3 (fase 1, só fold 0) | 0,418–0,423 | — | 5 s |

\* tempos medidos com vários processos em paralelo, por isso inflacionados.

**Outros números úteis**
- MLP: 866 entradas depois do one-hot; camada escondida de 866 (ou 433).
- Grelha do SVM: 24 combinações × 5 folds = 120 fits, 1142 s (19 min) com 8 processos.
- `probability=True` torna o SVM ≈ 5× mais lento (69 s/fold vs 13 s) e custa ≈ 0,006–0,01 de F1.
- Pesos no MLP: classe 1 (18–19 anos) passa de F1 0,18 para 0,38.
- Ablação do bloco NT no SVM: sem NT1–NT3, **Δ = +0,0008** (não custa nada).
- SVM afinado: 46% acerta o grupo, 84% fica a ≤ 1 grupo, 4% erra por ≥ 3.

---

## 3. Conceitos que te podem perguntar

**SVM**
- **Ideia:** encontra a fronteira com a maior margem entre classes. Os **vetores de suporte** são os pontos na margem ou do lado errado; só eles definem a fronteira.
- **C:** custo de errar no treino. C pequeno dá margem larga, mais erros tolerados e mais vetores de suporte (underfitting). C grande dá margem estreita e risco de overfitting. Os 98% de vetores de suporte com C=1 mostravam que C era pequeno demais.
- **Kernel RBF e gamma:** o RBF mede a semelhança entre pontos com exp(−γ‖x−x'‖²). Gamma é o alcance de cada ponto: γ grande dá fronteira muito local (overfitting), γ pequeno dá fronteira suave. `gamma="scale"` = 1 / (n_features × variância de X).
- **Crista C × γ:** na grelha, os bons resultados seguem uma diagonal (C=3/γ=0,003; C=10/γ=0,001; C=30/γ=0,0003). Mais C compensa-se com menos γ. É o comportamento típico do RBF, e o melhor ponto não está na borda da grelha.
- **16 classes:** o `SVC` usa **one-vs-one**, ou seja, 120 classificadores binários, e a classe final sai por votação.
- **Porque é preciso o StandardScaler:** o SVM usa distâncias. Sem normalização, as variáveis com escala grande (minutos de atividade, peso) dominam.
- **`probability=True`:** o SVM não dá probabilidades. O sklearn ajusta uma sigmoide (**Platt scaling**) com uma validação cruzada interna de 5 folds, daí ser ≈ 5× mais lento. O argmax dessas probabilidades nem sempre coincide com o voto do `predict()`, e é daí que vem a diferença 0,458 vs 0,448. **Para o Kaggle usa-se `predict()`**; o OOF com probabilidades serve o soft voting e as anomalias do E4.

**MLP**
- **Arquitetura:** entrada (866) → Linear → ReLU → Linear → 16 saídas. A CrossEntropyLoss aplica o softmax internamente.
- **Neurónios:** a regra do T6 manda usar entre metade e o dobro do n.º de entradas. Com metade (433) generalizou melhor: menos parâmetros, menos overfitting.
- **Pesos de classe:** `CrossEntropyLoss(weight=...)` com pesos "balanced" (n / (16 × n_classe)), calculados só no fold de treino. Errar numa classe pequena custa mais.
- **Adam vs SGD:** o Adam adapta o learning rate de cada parâmetro e converge depressa, por isso com lr=1e-3 decorou o treino em 3–4 épocas. O SGD com momentum é mais lento e mais estável (desvio de 0,0027, o mais baixo de todos).
- **Early stopping:** separa-se 10% do fold de treino (estratificado). Pára-se quando a loss de validação não melhora durante 15 épocas e repõem-se os pesos da melhor época. **O fold de avaliação nunca entra no treino**, por isso não há leakage.
- **Regularização:** dropout de 0,3 (desliga neurónios ao acaso no treino), weight decay de 1e-3 (penalização L2 dos pesos) e lr de 3e-4.
- **Reprodutibilidade:** `torch.manual_seed(42)`; repeti o `evaluate()` duas vezes e deu exatamente o mesmo.

**Protocolo e tuning**
- **Porque 5 folds e não 10:** custo computacional com 16 classes, SVM e MLP. O desvio entre folds já é pequeno (≈ 0,005).
- **Sem leakage:** imputer, scaler e one-hot estão dentro do `Pipeline`, que se reajusta em cada fold, também dentro do GridSearch.
- **`best_score_` é otimista:** foi escolhido entre 24 configurações nos mesmos folds onde é medido. Por isso o número oficial vem de `evaluate()` com os hiperparâmetros fixos, e por isso se repete tudo na v2.
- **Regra D5:** diferenças < 0,01 só contam se o modelo ganhar em ≥ 4 dos 5 folds. O SVM afinado cumpre (4/5); o MLP não (2/5 = empate).

---

## 4. Perguntas prováveis e respostas

| Pergunta | Resposta curta |
|---|---|
| "Porque é que o SVM com probabilidades dá menos?" | O Platt scaling é um modelo à parte por cima do SVM, e o argmax dele nem sempre coincide com o voto OvO. No Kaggle usamos `predict()`. |
| "O 0,458 não é otimista?" | É o melhor de 24 configurações nos mesmos folds, por isso tem algum otimismo. Mas ganha à LR em 4 dos 5 folds, e vamos confirmar na v2 com grelha fina. |
| "Porque não usaram 10 folds?" | Custo: o SVM com probabilidades leva ≈ 70 s por fold, e o desvio entre folds já é ≈ 0,005. Decisão do grupo, igual para todos. |
| "Como lidaram com o desbalanceamento?" | `class_weight="balanced"` no SVM e pesos na CrossEntropyLoss no MLP, comparando sempre com e sem pesos. Ajudam no RBF (+0,02) e no MLP (+0,008), não no linear. |
| "Como sabem que o MLP não está a fazer overfitting?" | Pelas curvas de treino/validação: com Adam lr=1e-3 estava (melhor época 3–4). Regularizado e com early stopping, a validação estabiliza. |
| "O early stopping não é leakage?" | Não: a validação do early stopping são 10% do fold de **treino**; o fold de avaliação nunca é visto. |
| "Porque não usaram o MLPClassifier do sklearn?" | O plano (PL8) pede PyTorch e pesos na loss. Envolvi-o numa classe com `fit`/`predict_proba`, por isso funciona no mesmo `evaluate()`. |
| "O SVM linear não é igual à LR?" | São parecidos (ambos lineares; 0,453 vs 0,450). Muda a função de perda: hinge no SVM, logística na LR. |
| "O que tiraram do dicionário?" | O bloco NT só foi perguntado a mulheres até aos 55 (D2); PA1/PA5–PA7 seguem faixas etárias de protocolo (D3); correções para a v2: datas da PA1, código NR da PA5, AC_IN1 redundante (D6). |
| "Se tirarem o bloco NT, o modelo perde?" | No SVM não: Δ = +0,0008. A informação já está noutras variáveis. |

---

## 5. O teu dicionário e as decisões do grupo

Blocos **AL, AM, AC, AW, HO, MD, NT, PA, UN** (43 variáveis), verificados contra os dados reais.

| Descoberta | Virou |
|---|---|
| NT1–NT3: "Não aplicável" é 100% a partir da classe 10 (filtro de idade do questionário) | **D2**: sai no modo "anomalias", fica no modo "kaggle" |
| PA1 (gripe 65+), PA5/PA6 (colorretal 50–74), PA7 (mamografia 50–69); vacinados de 3% para 54% | **D3**: ficam em todos os modos; o E4 indica a faixa do protocolo |
| PA1 com datas AAAAMM (uma categoria por mês) | **D6c**: passa a "nos últimos 12 meses" |
| PA5 com código "NR" | **D6b**: "Sem resposta" |
| AC_IN1 derivada da AC2 | **D6d**: retirada |
| AW1 n.a. = não trabalha; PA7/PA8 n.a. = homem | Ficam (redundantes com MAINSTAT e SEX, sem prejuízo) |

---

## 6. Próximos passos (para dizer se perguntarem)

| Quando | O quê |
|---|---|
| Depois de qui 3/12 (v2 congelada) | Voltar a correr SVM e MLP sobre a v2 (modo "kaggle") |
| Até dom 13/12 | SVM: grelha fina (C 2–10, γ 0,001–0,005). MLP: RandomizedSearch (lr, neurónios, weight_decay, dropout, 1–2 camadas). Protocolo de desbalanceamento com F1 por classe |
| Sáb 19/12 | Candidatos finais com 3 seeds e modelos guardados |
| Opcional | Soft voting (média das probabilidades OOF de SVM + MLP + RF/XGBoost) — é o que mais pode subir o score |

---

## 7. Atenção antes de apresentar

- **O `CHECKPOINT.md` do grupo mostra os teus números da fase 1** (SVM 0,444; MLP 0,445 só num fold). A grelha do SVM (0,458) e o MLP nos 5 folds (0,450) **só estão no teu computador**, sem commit. Ou fazes push antes e pedes ao E1/E4 para atualizar a tabela, ou apresentas esses dois como "primeiros resultados de tuning" de viva voz.
- Tudo é **v1** e exploratório: os números oficiais para comparar vêm depois da v2 (3/12).
- Não digas "o SVM é o melhor modelo": diz "o SVM afinado ganha à LR em 4 dos 5 folds; confirmamos na v2".
