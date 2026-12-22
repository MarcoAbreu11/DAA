# %% [markdown]
# # E3 — XGBoost afinado: confirmação com 3 seeds e ensemble com o MLP (v2)
# Correr a partir da raiz, depois do E3_09:  .venv/bin/python -u -m notebooks.E3_10_xgb_final
#
# As 3 melhores configurações da pesquisa e a de partida, com evaluate() e as seeds 0, 1 e 2
# (a pesquisa usou a 42). Todas correm no mesmo ambiente, para a comparação ser justa.
# Só ficam em oof/ as previsões da configuração escolhida (melhor média das 3 seeds).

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
from xgboost import XGBClassifier

from src.data_prep import load_xy, build_preprocessor, VERSION
from src.evaluate import evaluate

ROOT = Path.cwd()
SEEDS, N_TOP = (0, 1, 2), 3
N_JOBS, THREADS = 6, 2
MLP = "E3_mlp_rs_adam_h0.5x2_lr1e-04_wd7e-03_do0.5_b512_5seeds_v2"
PARAMS = ["learning_rate", "max_depth", "subsample", "colsample_bytree", "min_child_weight",
          "reg_lambda", "n_estimators"]
PROB = [f"prob_{i}" for i in range(16)]


def nome(cfg, seed):
    return f"E3_xgb_rs_c{cfg}_{VERSION}_seed{seed}"


def corre(X, y, pid, linha, seed):
    kw = {p: linha[p] for p in PARAMS}
    kw["max_depth"], kw["n_estimators"] = int(kw["max_depth"]), int(kw["n_estimators"])
    pipe = Pipeline([("pre", build_preprocessor(X, scale=False)),
                     ("clf", XGBClassifier(tree_method="hist", random_state=seed,
                                           n_jobs=THREADS, **kw))])
    return evaluate(pipe, X, y, pid, name=nome(int(linha["config"]), seed), verbose=False,
                    sample_weight_step="clf" if linha["balanced"] else None)


def main():
    X, y, _, pid = load_xy(verbose=False)
    y = np.asarray(y)
    t = pd.read_csv(ROOT / "tuning" / f"E3_xgb_rs_{VERSION}.csv")
    t = t[t.n_folds == 5].sort_values("f1_mean", ascending=False)
    base = t[t.config == 0].iloc[0].copy()
    base["n_estimators"] = 300                      # a configuração original do E2
    linhas = [base] + [r for _, r in t[t.config != 0].head(N_TOP).iterrows()]

    t0 = time.time()
    pares = [(l, s) for l in linhas for s in SEEDS]
    R = Parallel(N_JOBS)(delayed(corre)(X, y, pid, l, s) for l, s in pares)
    print(f"{len(pares)} avaliações em {time.time() - t0:.0f} s\n")

    mlp = pd.read_csv(ROOT / "oof" / f"{MLP}.csv")
    fold, Pm = mlp.fold.to_numpy(), mlp[PROB].to_numpy()
    assert (mlp.y_true.to_numpy() == y).all()

    def folds(p):
        q = p.argmax(1)
        return np.array([f1_score(y[fold == k], q[fold == k], average="macro") for k in range(5)])

    out, F = [], {}
    for n, l in enumerate(linhas):
        c = int(l["config"])
        rs = R[n * len(SEEDS):(n + 1) * len(SEEDS)]
        P = np.mean([pd.read_csv(ROOT / "oof" / f"{nome(c, s)}.csv")[PROB].to_numpy() for s in SEEDS], 0)
        F[c] = {"xgb": np.mean([r["f1_folds"] for r in rs], 0), "ens": folds((P + Pm) / 2)}
        s = [r["f1_mean"] for r in rs]
        out.append({"config": c, **{p: l[p] for p in PARAMS}, "balanced": l["balanced"],
                    **{f"seed{k}": v for k, v in zip(SEEDS, s)}, "f1_seeds": np.mean(s),
                    "std_folds": np.mean([r["f1_std"] for r in rs]),
                    "ganha_base": f"{(F[c]['xgb'] > F[0]['xgb']).sum()}/5",
                    "xgb_3seeds": folds(P).mean(), "ens_mlp": F[c]["ens"].mean(),
                    "ens_std": F[c]["ens"].std(),
                    "ens_ganha_base": f"{(F[c]['ens'] > F[0]['ens']).sum()}/5",
                    "s_fold": np.mean([r["fit_time_per_fold"] for r in rs])})
    d = pd.DataFrame(out)
    d.to_csv(ROOT / "tuning" / f"E3_xgb_final_{VERSION}.csv", index=False)
    print(d.round(4).T.to_string())

    melhor = int(d.loc[d.f1_seeds.idxmax(), "config"])
    print(f"\nEscolhida: configuração {melhor}")
    for l in linhas:                                # limpa as OOF que este script criou e não ficam
        if int(l["config"]) != melhor:
            for s in SEEDS:
                (ROOT / "oof" / f"{nome(int(l['config']), s)}.csv").unlink()


if __name__ == "__main__":
    main()
