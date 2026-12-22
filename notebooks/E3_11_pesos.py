# %% [markdown]
# # E3 — SVM e MLP afinados, com e sem pesos de classe (v2)
# Correr a partir da raiz:  OMP_NUM_THREADS=1 .venv/bin/python -u -m notebooks.E3_11_pesos
#
# Fecha o protocolo do desbalanceamento com os hiperparâmetros finais. Só muda o class_weight.
# Ressalva: os hiperparâmetros foram afinados com pesos, o que favorece essa versão.
# SVM com predict() (sem Platt); MLP com uma rede (seed 42). Um processo por fold.

# %%
import sys, time, warnings
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.data_prep import load_xy, build_preprocessor, VERSION
from src.evaluate import CV

MLP = dict(hidden_ratio=0.5, n_layers=2, dropout=0.5, optimizer="adam", lr=0.00012476394272569445,
           weight_decay=0.006708188643346287, batch_size=512, random_state=42)


def corre(X, y, modelo, pesos, k, tr, va):
    import torch
    from src.mlp import TorchMLP
    torch.set_num_threads(1)
    clf = (SVC(C=5, gamma=0.003, class_weight=pesos, cache_size=500) if modelo == "SVM"
           else TorchMLP(class_weight=pesos, **MLP))
    pipe = Pipeline([("pre", build_preprocessor(X, scale=True)), ("clf", clf)])
    t0 = time.time()
    pipe.fit(X.iloc[tr], y[tr])
    s = time.time() - t0
    p = pipe.predict(X.iloc[va])
    classes = f1_score(y[va], p, average=None, labels=range(16))
    return {"modelo": modelo, "pesos": pesos or "não", "fold": k,
            "f1": f1_score(y[va], p, average="macro"), "s_fit": s,
            **{f"f1_classe{c}": v for c, v in enumerate(classes)}}


def main():
    X, y, _, _ = load_xy(verbose=False)
    y = np.asarray(y)
    d = pd.DataFrame(Parallel(10)(
        delayed(corre)(X, y, m, w, k, tr, va)
        for m in ("MLP", "SVM") for w in ("balanced", None)
        for k, (tr, va) in enumerate(CV.split(X, y))))
    d.to_csv(Path.cwd() / "tuning" / f"E3_pesos_{VERSION}.csv", index=False)
    t = d.pivot(index="fold", columns=["modelo", "pesos"], values="f1")
    print(pd.DataFrame({"media": t.mean(), "desvio": t.std(ddof=0)}).round(4))
    for m in ("SVM", "MLP"):
        dif = t[m]["balanced"] - t[m]["não"]
        print(f"{m}: Δ pesos = {dif.mean():+.4f}, ganha em {(dif > 0).sum()}/5 folds")


if __name__ == "__main__":
    main()
