# %% [markdown]
# # E3 — MLP PyTorch nos 5 folds (v1, exploratória) com OOF
# Correr a partir da raiz:  .venv/bin/python -u -m notebooks.E3_04_mlp_cv
#
# Fase 1 (só o fold 0): Adam lr=1e-3 entra em overfitting à 3.ª–4.ª época; SGD é mais estável.
# Aqui: SGD com e sem pesos e Adam com regularização (lr menor, dropout, weight_decay
# maior, camada mais estreita), todos pelo evaluate() comum.

# %%
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
warnings.filterwarnings("ignore", category=UserWarning)

import pandas as pd
import torch
from sklearn.pipeline import Pipeline

from src.data_prep import load_xy, build_preprocessor, VERSION
from src.evaluate import evaluate
from src.mlp import TorchMLP

torch.set_num_threads(8)
ROOT = Path.cwd()
X, y, X_test, pid = load_xy()


def mlp_pipe(**kw):
    return Pipeline([("pre", build_preprocessor(X, scale=True)), ("clf", TorchMLP(**kw))])


configs = {
    "sgd_balanced":    dict(optimizer="sgd", lr=1e-2, class_weight="balanced"),
    "sgd_None":        dict(optimizer="sgd", lr=1e-2, class_weight=None),
    "adam_reg":        dict(optimizer="adam", lr=3e-4, weight_decay=1e-3, dropout=0.3,
                            class_weight="balanced"),
    "adam_reg_h0.5":   dict(optimizer="adam", lr=3e-4, weight_decay=1e-3, dropout=0.3,
                            hidden_ratio=0.5, class_weight="balanced"),
}

rows = []
for name, kw in configs.items():
    r = evaluate(mlp_pipe(**kw), X, y, pid, name=f"E3_mlp_{name}_{VERSION}")
    rows.append({"config": name, "f1_mean": r["f1_mean"], "f1_std": r["f1_std"],
                 "erro>=3": r["err_dist"][">=3"], "s/fold": r["fit_time_per_fold"]})

tab = pd.DataFrame(rows).round(4).sort_values("f1_mean", ascending=False)
print(tab.to_string(index=False))
(ROOT / "tuning").mkdir(exist_ok=True)
tab.to_csv(ROOT / "tuning" / f"E3_mlp_cv_{VERSION}.csv", index=False)
