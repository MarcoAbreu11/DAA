# %% [markdown]
# # E3 — MLP: melhor configuração do RandomizedSearch -> OOF, curvas, 3 seeds, média de seeds
# Correr a partir da raiz, depois do E3_07:  .venv/bin/python -u -m notebooks.E3_08_mlp_final
#
# 1) OOF oficial pelo evaluate() (seed 42).
# 2) Curvas treino/validação no fold 0 (diagnóstico de under/overfitting, T6).
# 3) Robustez: seeds 42, 43, 44 (Macro F1 de cada uma, sem gravar OOF).
# 4) Média das probabilidades de 5 redes (n_seeds=5): reduz a variância entre seeds.

# %%
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.pipeline import Pipeline

from src.data_prep import load_xy, build_preprocessor, VERSION
from src.evaluate import CV, evaluate
from src.mlp import TorchMLP

torch.set_num_threads(8)
ROOT = Path.cwd()
X, y, X_test, pid = load_xy()
y = np.asarray(y)

rs = pd.read_csv(ROOT / "tuning" / f"E3_mlp_rs_{VERSION}.csv")
top = rs.sort_values("mean_test_score", ascending=False).iloc[0]
tipos = {"optimizer": str, "lr": float, "weight_decay": float, "dropout": float,
         "hidden_ratio": float, "n_layers": int, "batch_size": int}
best = {k: f(top[f"param_clf__{k}"]) for k, f in tipos.items()}
print(f"Melhor do RandomizedSearch: {top.mean_test_score:.4f} ± {top.std_test_score:.4f}\n{best}")


def mlp_pipe(**kw):
    return Pipeline([("pre", build_preprocessor(X, scale=True)),
                     ("clf", TorchMLP(class_weight="balanced", **best, **kw))])


tag = (f"{best['optimizer']}_h{best['hidden_ratio']:g}x{best['n_layers']}"
       f"_lr{best['lr']:.0e}_wd{best['weight_decay']:.0e}_do{best['dropout']:g}_b{best['batch_size']}")

# %% 1) OOF oficial
r = evaluate(mlp_pipe(), X, y, pid, name=f"E3_mlp_rs_{tag}_{VERSION}")

# %% 2) Curvas no fold 0
tr, va = next(CV.split(X, y))
clf = mlp_pipe().fit(X.iloc[tr], y[tr])[-1]
fig, ax = plt.subplots(figsize=(6, 3.8))
ax.plot(clf.history_["train_loss"], label="treino")
ax.plot(clf.history_["val_loss"], label="validação (10% do treino)")
ax.axvline(clf.best_epoch_, ls="--", c="grey", label=f"melhor época ({clf.best_epoch_})")
ax.set_xlabel("época"); ax.set_ylabel("CrossEntropy (com pesos)")
ax.set_title(f"MLP afinado, fold 0 ({VERSION})"); ax.legend()
fig.tight_layout()
fig.savefig(ROOT / "figures" / f"E3_mlp_curvas_best_{VERSION}.png", dpi=120)
print(f"Curvas: melhor época {clf.best_epoch_} de {clf.n_epochs_}")

# %% 3) Três seeds
seeds = []
for s in [42, 43, 44]:
    rr = evaluate(mlp_pipe(random_state=s), X, y, pid, name="", save=False, verbose=False)
    seeds.append({"seed": s, "f1_mean": rr["f1_mean"], "f1_std": rr["f1_std"]})
seeds = pd.DataFrame(seeds)
print(seeds.round(4).to_string(index=False))
print(f"Entre seeds: {seeds.f1_mean.mean():.4f} ± {seeds.f1_mean.std(ddof=0):.4f}")

# %% 4) Média de 5 redes
r5 = evaluate(mlp_pipe(n_seeds=5), X, y, pid, name=f"E3_mlp_rs_{tag}_5seeds_{VERSION}")

out = pd.DataFrame([{"variante": "1 rede (seed 42)", "f1_mean": r["f1_mean"], "f1_std": r["f1_std"],
                     "s/fold": r["fit_time_per_fold"]},
                    {"variante": "média de 5 redes", "f1_mean": r5["f1_mean"], "f1_std": r5["f1_std"],
                     "s/fold": r5["fit_time_per_fold"]}]).round(4)
print(out.to_string(index=False))
pd.concat([out, seeds.assign(variante=lambda d: "seed " + d.seed.astype(str)).drop(columns="seed")]
          ).to_csv(ROOT / "tuning" / f"E3_mlp_final_{VERSION}.csv", index=False)
