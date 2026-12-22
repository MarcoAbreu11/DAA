# %% [markdown]
# # E3 — MLP PyTorch: RandomizedSearch (v2)
# Correr a partir da raiz:  OMP_NUM_THREADS=2 .venv/bin/python -u -m notebooks.E3_07_mlp_tuning
#
# Ponto de partida (E3_04 na v2): Adam lr=3e-4, wd=1e-3, dropout 0,3, ½ das entradas,
# balanced -> 0,4487 ± 0,0093. SGD balanced 0,4436. Pesos ajudam (+0,007).
# Guia de tuning: ≥ 4 hiperparâmetros -> RandomizedSearch, mesmo CV, scoring f1_macro.
# Duas sub-grelhas (Adam e SGD), porque o intervalo útil de lr é diferente.
# hidden_ratio entre ½ e 2× o n.º de entradas (T6). Pesos de classe fixos em "balanced"
# (o protocolo com/sem pesos já foi feito no E3_04).
# OMP_NUM_THREADS=2 × n_jobs=8 -> 16 núcleos. O resultado oficial vem depois do evaluate()
# (E3_08), porque o número de threads muda ligeiramente as somas em vírgula flutuante.

# %%
import sys, time, warnings
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
warnings.filterwarnings("ignore")

import pandas as pd
from scipy.stats import loguniform
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline

from src.data_prep import load_xy, build_preprocessor, VERSION
from src.evaluate import CV
from src.mlp import TorchMLP

ROOT = Path.cwd()
X, y, X_test, pid = load_xy()

pipe = Pipeline([("pre", build_preprocessor(X, scale=True)),
                 ("clf", TorchMLP(class_weight="balanced"))])

comum = {"clf__hidden_ratio": [0.5, 0.75, 1.0, 1.5, 2.0],
         "clf__n_layers": [1, 2],
         "clf__dropout": [0.0, 0.2, 0.3, 0.4, 0.5],
         "clf__weight_decay": loguniform(1e-5, 1e-2),
         "clf__batch_size": [128, 256, 512]}
espaco = [
    {**comum, "clf__optimizer": ["adam"], "clf__lr": loguniform(1e-4, 3e-3)},
    {**comum, "clf__optimizer": ["sgd"], "clf__lr": loguniform(3e-3, 5e-2)},
]

# %%
rs = RandomizedSearchCV(pipe, espaco, n_iter=60, scoring="f1_macro", cv=CV, n_jobs=8,
                        random_state=42, verbose=1)
t0 = time.time()
rs.fit(X, y)
print(f"RandomizedSearch: {time.time() - t0:.0f}s | melhor {rs.best_score_:.4f}")
print(rs.best_params_)

res = pd.DataFrame(rs.cv_results_)
res.to_csv(ROOT / "tuning" / f"E3_mlp_rs_{VERSION}.csv", index=False)
cols = [c for c in res.columns if c.startswith("param_")] + ["mean_test_score", "std_test_score",
                                                             "mean_fit_time"]
tab = res[cols].rename(columns=lambda c: c.replace("param_clf__", "")).sort_values(
    "mean_test_score", ascending=False)
print(tab.head(15).round(5).to_string(index=False))

# %% Sensibilidade: média do score por valor de cada hiperparâmetro discreto
for h in ["optimizer", "hidden_ratio", "n_layers", "dropout", "batch_size"]:
    print(tab.groupby(h).mean_test_score.agg(["mean", "max", "count"]).round(4), "\n")
