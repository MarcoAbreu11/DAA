# %% [markdown]
# # E3 — SVM (fase 1): kernels linear e RBF com o tempo por fold medido
# Correr a partir da raiz do repositório:  .venv/bin/python -m notebooks.E3_01_svm
# (ou célula a célula no VS Code, com "Run Cell")
#
# Objetivo da fase 1: saber quanto custa cada fit antes de desenhar a grelha de tuning
# (orçamento ≈ 1 h por ronda, ver docs/E3_guia_tuning.md).
# - Medição com probability=False (é o que se usa no tuning). F1 calculado com predict().
# - No fim, o melhor kernel corre com probability=True pelo evaluate() comum, para gerar o OOF.

# %%
import sys, time, warnings
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.data_prep import load_xy, build_preprocessor, VERSION
from src.evaluate import CV, evaluate

ROOT = Path.cwd()
X, y, X_test, pid = load_xy()


def svm_pipe(**kw):
    return Pipeline([("pre", build_preprocessor(X, scale=True)),
                     ("clf", SVC(cache_size=1000, random_state=42, **kw))])


def cv_timed(pipe, name):
    """CV comum, sem probabilidades: Macro F1 e tempos (fit / predict) por fold."""
    rows = []
    for k, (tr, va) in enumerate(CV.split(X, y)):
        m = clone(pipe)
        t0 = time.time(); m.fit(X.iloc[tr], y[tr]); t_fit = time.time() - t0
        t0 = time.time(); p = m.predict(X.iloc[va]); t_pred = time.time() - t0
        rows.append({"config": name, "fold": k, "f1_macro": f1_score(y[va], p, average="macro"),
                     "fit_s": t_fit, "predict_s": t_pred,
                     "n_sv": int(m.named_steps["clf"].n_support_.sum())})
        print(f"  {name} fold {k}: F1 {rows[-1]['f1_macro']:.4f} | fit {t_fit:.1f}s | "
              f"predict {t_pred:.1f}s | SVs {rows[-1]['n_sv']}")
    return rows


# %% Tempo por fold: linear vs RBF, com e sem pesos (C=1, gamma="scale" = valores por defeito)
configs = {
    f"linear_C1_{cw}": dict(kernel="linear", C=1.0, class_weight=cw) for cw in [None, "balanced"]
} | {
    f"rbf_C1_{cw}": dict(kernel="rbf", C=1.0, gamma="scale", class_weight=cw) for cw in [None, "balanced"]
}

rows = []
for name, kw in configs.items():
    rows += cv_timed(svm_pipe(**kw), name)

tempos = pd.DataFrame(rows)
(ROOT / "figures").mkdir(exist_ok=True)
tempos.to_csv(ROOT / "figures" / "E3_svm_tempos_fold.csv", index=False)

resumo = tempos.groupby("config").agg(
    f1_mean=("f1_macro", "mean"), f1_std=("f1_macro", "std"),
    fit_s=("fit_s", "mean"), predict_s=("predict_s", "mean"), n_sv=("n_sv", "mean")).round(4)
print(resumo.sort_values("f1_mean", ascending=False).to_string())

# %% Estimativa do orçamento de tuning (5 folds por combinação, n_jobs = n.º de cores)
import os
n_cores = os.cpu_count()
for name, r in resumo.iterrows():
    per_combo = 5 * r.fit_s
    print(f"{name}: {per_combo:.0f}s por combinação -> cabem ≈ "
          f"{int(3600 * n_cores / per_combo)} combinações em 1 h com {n_cores} cores")

# %% OOF do melhor kernel (probability=True, ≈ 5× mais lento por causa do Platt scaling interno)
best = resumo.f1_mean.idxmax()
kw = configs[best]
t0 = time.time()
res = evaluate(svm_pipe(probability=True, **kw), X, y, pid, name=f"E3_svm_{best}_{VERSION}")
print(f"OOF com probability=True: {time.time() - t0:.0f}s no total")
# Nota: o argmax de predict_proba pode diferir ligeiramente de predict() (Platt scaling),
# por isso o F1 do evaluate() pode não coincidir com o da tabela acima.
