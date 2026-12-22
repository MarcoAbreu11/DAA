# %% [markdown]
# # E3 — SVM: OOF do melhor RBF da grelha (probability=True)
# Correr a partir da raiz, depois do E3_03:  .venv/bin/python -u -m notebooks.E3_05_svm_oof
#
# Lê a grelha grosseira da versão atual (tuning/E3_svm_gs_coarse_<VERSION>.csv), escolhe o
# melhor RBF e corre-o pelo evaluate() comum com probability=True, para gravar o OOF.
# O F1 do OOF (argmax do Platt scaling) fica ≈ 0,01 abaixo do predict() da grelha (v1).

# %%
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
warnings.filterwarnings("ignore")

import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.data_prep import load_xy, build_preprocessor, VERSION
from src.evaluate import evaluate

ROOT = Path.cwd()
X, y, X_test, pid = load_xy()

gs = pd.read_csv(ROOT / "tuning" / f"E3_svm_gs_coarse_{VERSION}.csv")
best = gs[gs.param_clf__kernel == "rbf"].sort_values("mean_test_score", ascending=False).iloc[0]
C, gamma = float(best.param_clf__C), best.param_clf__gamma
gamma = gamma if gamma == "scale" else float(gamma)
print(f"Melhor RBF ({VERSION}): C={C:g}, gamma={gamma}, predict() {best.mean_test_score:.4f} ± {best.std_test_score:.4f}")

# %%
pipe = Pipeline([("pre", build_preprocessor(X, scale=True)),
                 ("clf", SVC(kernel="rbf", C=C, gamma=gamma, class_weight="balanced",
                             probability=True, cache_size=500, random_state=42))])
g = gamma if gamma == "scale" else f"{gamma:g}"
r = evaluate(pipe, X, y, pid, name=f"E3_svm_rbf_C{C:g}_g{g}_balanced_{VERSION}")
print(f"Platt vs predict(): {r['f1_mean'] - best.mean_test_score:+.4f}")
