# %% [markdown]
# # E1 — Variáveis que substituem a idade (proposta para a reunião de domingo)
# python -m notebooks.E1_03_proxies_idade
# Mede (1) a associação de cada variável com o alvo e
#      (2) quanto a LR perde quando se retiram, com o CV comum.

# %%
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.data_prep import load_raw, load_xy, build_preprocessor, NA_CODE
from src.evaluate import evaluate

train, _ = load_raw()
X, y, X_test, pid = load_xy()

PROXIES = ["IN24", "IN4", "IN45", "IN47", "MAINSTAT", "MARSTALEGAL", "HH_ACT"]

# %% 1. O que são? Valores mais frequentes e associação com o alvo
for c in PROXIES:
    s = train[c]
    print(f"\n--- {c} | 'Não aplicável': {s.eq(NA_CODE).mean():.0%}")
    print(s.value_counts().head(6).to_string())
    if pd.api.types.is_numeric_dtype(X[c]):
        rho = spearmanr(X[c], y, nan_policy="omit").statistic
        print(f"Spearman com o alvo (só casos com valor): {rho:.3f}")
        print("Média por grupo etário:", X.groupby(y)[c].mean().round(1).to_dict())
    else:
        print(pd.crosstab(X[c], y, normalize="columns").round(2).iloc[:, ::3].to_string())

# %% 2. Ablação: LR com todas vs sem cada proxy vs sem todos
def lr(Xs):
    return Pipeline([("pre", build_preprocessor(Xs, scale=True)),
                     ("clf", LogisticRegression(C=0.1, max_iter=3000))])

def drop(cols):
    return X.drop(columns=[c for c in X.columns if c in cols or c.removesuffix("_NA") in cols])

rows = [("todas", evaluate(lr(X), X, y, pid, "tmp", save=False, verbose=False)["f1_mean"])]
for c in PROXIES:
    Xs = drop([c])
    rows.append((f"sem {c}", evaluate(lr(Xs), Xs, y, pid, "tmp", save=False, verbose=False)["f1_mean"]))
Xs = drop(PROXIES)
r = evaluate(lr(Xs), Xs, y, pid, "E1_lr_sem_proxies_v1", verbose=True)   # guarda OOF para o E4
rows.append(("sem todos os proxies", r["f1_mean"]))

tab = pd.DataFrame(rows, columns=["variante", "macro_f1"])
tab["delta"] = (tab.macro_f1 - tab.macro_f1.iloc[0]).round(4)
print("\n", tab.round(4).to_string(index=False))
