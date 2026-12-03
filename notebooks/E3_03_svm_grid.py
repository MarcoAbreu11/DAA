# %% [markdown]
# # E3 — SVM: grelha grosseira (v1, exploratória) + ablação do bloco NT
# Correr a partir da raiz:  .venv/bin/python -u -m notebooks.E3_03_svm_grid
#
# Fase 1 mostrou: RBF C=1 balanced = 0,4435 com ≈98% dos pontos como vetores de suporte
# (margem larga demais) -> explorar C maiores e vários gamma. No linear, a LR do E1 foi
# melhor com C=0,1, por isso testam-se C pequenos.
# probability=False (tuning). Repetir na v2 (3/12); depois grelha fina à volta do melhor.

# %%
import sys, time, warnings
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
warnings.filterwarnings("ignore")

import pandas as pd
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.data_prep import load_xy, build_preprocessor, VERSION
from src.evaluate import CV

ROOT = Path.cwd()
X, y, X_test, pid = load_xy()


def svm_pipe(X_, **kw):
    return Pipeline([("pre", build_preprocessor(X_, scale=True)),
                     ("clf", SVC(cache_size=500, **kw))])


# %% Grelha grosseira (logarítmica)
grelha = [
    {"clf__kernel": ["rbf"], "clf__C": [1, 3, 10, 30],
     "clf__gamma": ["scale", 3e-4, 1e-3, 3e-3], "clf__class_weight": ["balanced"]},
    {"clf__kernel": ["linear"], "clf__C": [0.003, 0.01, 0.03, 0.1],
     "clf__class_weight": [None, "balanced"]},
]
gs = GridSearchCV(svm_pipe(X), grelha, scoring="f1_macro", cv=CV, n_jobs=8, verbose=1)
t0 = time.time()
gs.fit(X, y)
print(f"Grelha: {time.time() - t0:.0f}s | melhor {gs.best_score_:.4f} {gs.best_params_}")

res = pd.DataFrame(gs.cv_results_)
(ROOT / "tuning").mkdir(exist_ok=True)
res.to_csv(ROOT / "tuning" / f"E3_svm_gs_coarse_{VERSION}.csv", index=False)
cols = ["param_clf__kernel", "param_clf__C", "param_clf__gamma", "param_clf__class_weight",
        "mean_test_score", "std_test_score", "mean_fit_time"]
print(res[cols].sort_values("mean_test_score", ascending=False).round(4).to_string(index=False))

# Mapa C × gamma do RBF (para ver se o melhor está na borda)
rbf = res[res.param_clf__kernel == "rbf"]
print(rbf.pivot_table(index="param_clf__C", columns=rbf.param_clf__gamma.astype(str),
                      values="mean_test_score").round(4))

# %% Ablação do bloco NT (filtro de idade do questionário) no melhor SVM
best = {k.replace("clf__", ""): v for k, v in gs.best_params_.items()}
nt = [c for c in X.columns if c.startswith("NT")]
Xs = X.drop(columns=nt)
s = cross_val_score(svm_pipe(Xs, **best), Xs, y, cv=CV, scoring="f1_macro", n_jobs=5)
print(f"\nSem {nt}: {s.mean():.4f} ± {s.std():.4f}  (Δ = {s.mean() - gs.best_score_:+.4f})")
