# %% [markdown]
# # E1 — Validar o data_prep v2 antes de o congelar (Fase 2, passo 2)
# python -m notebooks.E1_05_validar_v2      (~6 min)
#
# Critério: a v2 não pode piorar os modelos de referência da v1.
#   LR (C=0,1)       v1 = 0,4503
#   RF (pesos)       v1 = 0,4209
# Corre também o modo "anomalias", para medir quanto custa (decisões D1 e D2).

# %%
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
warnings.filterwarnings("ignore")

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.data_prep import load_xy, build_preprocessor, VERSION
from src.evaluate import evaluate

V1 = {"lr": 0.4503, "rf": 0.4209}


def lr(X):
    # scale=True -> escalas em one-hot e colunas 0/1 sem normalizar (decisão D8)
    return Pipeline([("pre", build_preprocessor(X, scale=True)),
                     ("clf", LogisticRegression(C=0.1, max_iter=3000))])


def rf(X):
    # scale=False -> escalas como números (decisão D8)
    return Pipeline([("pre", build_preprocessor(X, scale=False)),
                     ("clf", RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=-1))])


rows = []
for modo in ["kaggle", "anomalias"]:
    X, y, X_test, pid = load_xy(modo=modo)
    suf = "" if modo == "kaggle" else "_anomalias"
    for nome, make, oof in [("lr", lr, f"E1_lr_l2_lbfgs_C0.1_None{suf}_{VERSION}"),
                            ("rf", rf, f"E1_rf_default_balanced{suf}_{VERSION}")]:
        r = evaluate(make(X), X, y, pid, name=oof)
        rows.append({"modelo": nome.upper(), "modo": modo, "macro_f1": round(r["f1_mean"], 4),
                     "desvio": round(r["f1_std"], 4), "v1": V1[nome],
                     "delta_vs_v1": round(r["f1_mean"] - V1[nome], 4) if modo == "kaggle" else None,
                     "erro_ge3": round(r["err_dist"][">=3"], 3)})

# %% Resumo
tab = pd.DataFrame(rows)
print("\n", tab.to_string(index=False))
lr_k = tab.query("modelo == 'LR' and modo == 'kaggle'").macro_f1.item()
print("\nCritério (LR v2 >= LR v1 - 0,005):", "OK, pode congelar" if lr_k >= V1["lr"] - 0.005 else "FALHOU, rever a v2")
