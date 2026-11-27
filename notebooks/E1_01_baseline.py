# %% [markdown]
# # E1 — Baselines (Dummy + Logistic Regression) e 1.ª submissão
# Correr a partir da raiz do repositório:  python -m notebooks.E1_01_baseline
# (ou célula a célula no VS Code, com "Run Cell")

# %%
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
warnings.filterwarnings("ignore", category=UserWarning)

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.data_prep import load_xy, build_preprocessor, VERSION
from src.evaluate import evaluate, make_submission

X, y, X_test, pid = load_xy()
results = []

# %% Dummy — limite inferior (Macro F1 tem de ficar perto de 0)
for strat in ["most_frequent", "stratified"]:
    pipe = Pipeline([("pre", build_preprocessor(X, scale=False)),
                     ("clf", DummyClassifier(strategy=strat, random_state=42))])
    results.append(evaluate(pipe, X, y, pid, name=f"E1_dummy_{strat}_{VERSION}"))

# %% Logistic Regression — com/sem pesos de classe, L2 (lbfgs)
def lr_pipe(**kw):
    return Pipeline([("pre", build_preprocessor(X, scale=True)),
                     ("clf", LogisticRegression(max_iter=3000, **kw))])

for cw in [None, "balanced"]:
    results.append(evaluate(lr_pipe(C=0.1, class_weight=cw), X, y, pid,
                            name=f"E1_lr_l2_C0.1_{cw}_{VERSION}"))

# %% Tabela resumo (copiar para a folha de registo)
tab = pd.DataFrame([{"modelo": r["name"], "f1_mean": round(r["f1_mean"], 4),
                     "f1_std": round(r["f1_std"], 4), "erro>=3": round(r["err_dist"][">=3"], 3),
                     "s/fold": round(r["fit_time_per_fold"], 1)} for r in results])
print(tab.to_string(index=False))

# %% Melhor LR treinada no treino completo -> 1.ª submissão
best = max([r for r in results if "lr" in r["name"]], key=lambda r: r["f1_mean"])
print("Melhor:", best["name"])
cw = None if best["name"].endswith(f"None_{VERSION}") else "balanced"
final = lr_pipe(C=0.1, class_weight=cw).fit(X, y)
make_submission(final, X_test, name=f"E1_lr_l2_C0.1_{cw}_{VERSION}")
