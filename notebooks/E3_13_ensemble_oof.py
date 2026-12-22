# %% [markdown]
# # E3 — Soft voting: todas as combinações de LR, SVM, MLP e XGBoost a partir das OOF (v2)
# Correr a partir da raiz:  .venv/bin/python -m notebooks.E3_13_ensemble_oof
# Não treina nada: média simples das probabilidades OOF. O XGBoost é a média das 3 seeds do E1.

# %%
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

PROB = [f"prob_{i}" for i in range(16)]
OOF = {"LR": ["E1_lr_l1_saga_C0.3_None_v2"],
       "SVM": ["E3_svm_rbf_C3_g0.003_balanced_v2"],
       "MLP": ["E3_mlp_rs_adam_h0.5x2_lr1e-04_wd7e-03_do0.5_b512_5seeds_v2"],
       "XGB": [f"final_xgb_v2_seed{s}" for s in range(3)]}


def main():
    dados = {k: [pd.read_csv(f"oof/{n}.csv") for n in v] for k, v in OOF.items()}
    ref = dados["LR"][0]
    y, fold = ref.y_true.to_numpy(), ref.fold.to_numpy()
    for v in dados.values():
        assert all((d.y_true == y).all() and (d.fold == fold).all() for d in v)
    P = {k: np.mean([d[PROB].to_numpy() for d in v], axis=0) for k, v in dados.items()}

    linhas = []
    for r in range(1, 5):
        for c in combinations(P, r):
            q = np.mean([P[k] for k in c], axis=0).argmax(1)
            f = [f1_score(y[fold == k], q[fold == k], average="macro") for k in range(5)]
            e = np.abs(q - y)
            linhas.append({"modelos": "+".join(c), "f1_mean": np.mean(f), "f1_std": np.std(f),
                           "acerta": (e == 0).mean(), "erro_ate_1": (e <= 1).mean(),
                           "erro_3_ou_mais": (e >= 3).mean()})
    t = pd.DataFrame(linhas).sort_values("f1_mean", ascending=False).round(4)
    t.to_csv("tuning/E3_ensemble_oof_v2.csv", index=False)
    print(t.to_string(index=False), "\n\nPrevisões iguais entre pares:")
    for a, b in combinations(P, 2):
        print(f"  {a}–{b}: {(P[a].argmax(1) == P[b].argmax(1)).mean():.1%}")


if __name__ == "__main__":
    main()
