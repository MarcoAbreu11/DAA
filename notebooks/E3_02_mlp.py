# %% [markdown]
# # E3 — MLP em PyTorch (fase 1): versão mínima a correr num fold
# Correr a partir da raiz do repositório:  .venv/bin/python -m notebooks.E3_02_mlp
#
# - Fold 0 do CV comum. O pré-processador ajusta-se só no fold de treino.
# - Linear + ReLU, CrossEntropyLoss(weight=...), Adam (PL8). 1 camada com tantos neurónios
#   como entradas (T6: entre metade e o dobro).
# - Early stopping pela loss de validação, com 10% do fold de TREINO (src/mlp.py).
# - Curvas treino/validação para diagnosticar under/overfitting (T6).

# %%
import sys, time, warnings
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
warnings.filterwarnings("ignore", category=UserWarning)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline

from src.data_prep import load_xy, build_preprocessor, VERSION
from src.evaluate import CV
from src.mlp import TorchMLP

torch.set_num_threads(8)
ROOT = Path.cwd()
X, y, X_test, pid = load_xy()
tr, va = next(iter(CV.split(X, y)))         # fold 0 — o mesmo para todos


def mlp_pipe(**kw):
    return Pipeline([("pre", build_preprocessor(X, scale=True)), ("clf", TorchMLP(**kw))])


# %% Com e sem pesos na loss, e Adam vs SGD (só para ver que ambos treinam)
configs = {
    "adam_balanced": dict(optimizer="adam", lr=1e-3, class_weight="balanced"),
    "adam_None":     dict(optimizer="adam", lr=1e-3, class_weight=None),
    "sgd_balanced":  dict(optimizer="sgd",  lr=1e-2, class_weight="balanced"),
}
rows, fitted = [], {}
for name, kw in configs.items():
    m = mlp_pipe(**kw)
    t0 = time.time(); m.fit(X.iloc[tr], y[tr]); t_fit = time.time() - t0
    clf = m.named_steps["clf"]
    p = m.predict(X.iloc[va])
    rows.append({"config": name, "f1_macro_fold0": f1_score(y[va], p, average="macro"),
                 "fit_s": t_fit, "n_in": clf.model_[0].in_features, "hidden": clf.model_[0].out_features,
                 "epocas": clf.n_epochs_, "melhor_epoca": clf.best_epoch_,
                 "val_loss_min": min(clf.history_["val_loss"]),
                 "erro>=3": float(np.mean(np.abs(p - y[va]) >= 3))})
    fitted[name] = clf
    print(rows[-1])

tab = pd.DataFrame(rows).round(4)
print(tab.to_string(index=False))
(ROOT / "figures").mkdir(exist_ok=True)
tab.to_csv(ROOT / "figures" / "E3_mlp_fold0.csv", index=False)

# %% Curvas de treino/validação
fig, axes = plt.subplots(1, len(fitted), figsize=(5 * len(fitted), 3.5), sharey=True)
for ax, (name, clf) in zip(np.atleast_1d(axes), fitted.items()):
    ax.plot(clf.history_["train_loss"], label="treino")
    ax.plot(clf.history_["val_loss"], label="validação (10% do treino)")
    ax.axvline(clf.best_epoch_, ls="--", c="grey", lw=1)
    ax.set_title(name); ax.set_xlabel("época"); ax.set_ylabel("CrossEntropy")
    ax.legend()
fig.tight_layout()
fig.savefig(ROOT / "figures" / "E3_mlp_curvas_fold0.png", dpi=120)
print("Curvas gravadas em figures/E3_mlp_curvas_fold0.png")

# %% Próximo passo (fase 2): os 5 folds + OOF pelo evaluate() comum
# from src.evaluate import evaluate
# evaluate(mlp_pipe(**configs["adam_balanced"]), X, y, pid, name=f"E3_mlp_adam_balanced_{VERSION}")
