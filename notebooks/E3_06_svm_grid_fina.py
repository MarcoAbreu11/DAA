# %% [markdown]
# # E3 — SVM: grelha fina à volta do melhor RBF + variantes das escalas ordenadas
# Correr a partir da raiz:  .venv/bin/python -u -m notebooks.E3_06_svm_grid_fina
#
# Grelha grosseira v2 (E3_03): melhor RBF C=3, gamma=0,003 -> 0,4653 ± 0,0051, mas
# gamma=0,003 era o maior valor testado (borda da grelha) e há uma crista diagonal C·gamma.
# 1) Grelha fina: C ∈ {1,5; 2; 3; 5} × gamma ∈ {0,002; 0,003; 0,005; 0,008}, balanced.
# 2) Melhor (C, gamma) com as escalas ordenadas em "num" e "both" (o defeito com scale=True
#    é "onehot"). O ColumnTransformer é construído a partir de X, por isso o `ordinal` não
#    entra na grelha: compara-se à parte, com o mesmo CV.
# 3) Se o melhor mudar face à grelha grosseira, OOF com probability=True pelo evaluate().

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
from src.evaluate import CV, evaluate

ROOT = Path.cwd()
X, y, X_test, pid = load_xy()


def svm_pipe(ordinal=None, **kw):
    return Pipeline([("pre", build_preprocessor(X, scale=True, ordinal=ordinal)),
                     ("clf", SVC(kernel="rbf", class_weight="balanced", cache_size=500, **kw))])


# %% 1) Grelha fina
grelha = {"clf__C": [1.5, 2, 3, 5], "clf__gamma": [0.002, 0.003, 0.005, 0.008]}
gs = GridSearchCV(svm_pipe(), grelha, scoring="f1_macro", cv=CV, n_jobs=8, verbose=1)
t0 = time.time()
gs.fit(X, y)
print(f"Grelha fina: {time.time() - t0:.0f}s | melhor {gs.best_score_:.4f} {gs.best_params_}")

res = pd.DataFrame(gs.cv_results_)
res.to_csv(ROOT / "tuning" / f"E3_svm_gs_fina_{VERSION}.csv", index=False)
print(res.pivot_table(index="param_clf__C", columns="param_clf__gamma",
                      values="mean_test_score").round(4))
print(res.pivot_table(index="param_clf__C", columns="param_clf__gamma",
                      values="std_test_score").round(4))
top = res.sort_values("mean_test_score", ascending=False).head(5)
print(top[["param_clf__C", "param_clf__gamma", "mean_test_score", "std_test_score",
           "mean_fit_time"]].round(4).to_string(index=False))

# %% 2) Escalas ordenadas: "onehot" (defeito) vs "num" vs "both", no melhor (C, gamma)
C, gamma = gs.best_params_["clf__C"], gs.best_params_["clf__gamma"]
ords = [{"ordinal": "onehot", "f1": gs.best_score_, "std": res.std_test_score[gs.best_index_]}]
for o in ["num", "both"]:
    s = cross_val_score(svm_pipe(ordinal=o, C=C, gamma=gamma), X, y, cv=CV,
                        scoring="f1_macro", n_jobs=5)
    ords.append({"ordinal": o, "f1": s.mean(), "std": s.std()})
    print(f"ordinal={o}: {s.mean():.4f} ± {s.std():.4f}  folds {s.round(4).tolist()}")
ords = pd.DataFrame(ords).round(4)
ords.to_csv(ROOT / "tuning" / f"E3_svm_ordinal_{VERSION}.csv", index=False)
print(ords.to_string(index=False))

# %% 3) OOF (probability=True) se o melhor mudou face à grelha grosseira (C=3, gamma=0,003)
best_ord = ords.sort_values("f1", ascending=False).ordinal.iloc[0]
if (C, gamma, best_ord) != (3, 0.003, "onehot"):
    suf = "" if best_ord == "onehot" else f"_ord{best_ord}"
    pipe = svm_pipe(ordinal=best_ord, C=C, gamma=gamma)
    pipe.set_params(clf__probability=True, clf__random_state=42)
    evaluate(pipe, X, y, pid, name=f"E3_svm_rbf_C{C:g}_g{gamma:g}_balanced{suf}_{VERSION}")
else:
    print("Melhor igual ao da grelha grosseira: o OOF E3_svm_rbf_C3_g0.003_balanced_v2 mantém-se.")
