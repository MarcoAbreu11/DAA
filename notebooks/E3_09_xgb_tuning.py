# %% [markdown]
# # E3 — XGBoost: pesquisa aleatória em duas fases (v2)
# Correr a partir da raiz:  .venv/bin/python -u -m notebooks.E3_09_xgb_tuning
#
# Ponto de partida (E2): 300 árvores, lr=0,05, prof. 4, subsample=0,8, colsample=0,3 -> 0,4745
# (média de 3 seeds). É a configuração 0 desta pesquisa, para comparar no mesmo ambiente.
#
# Fase 1: todas as configurações nos folds 0 e 1 do CV comum.
# Fase 2: as 20 melhores (e a de partida) nos 5 folds.
# O n.º de árvores não é sorteado: o macro F1 é medido de 50 em 50 árvores e escolhe-se o melhor
# valor da média dos folds. A pesquisa usa a seed 42; a confirmação (E3_10) usa as seeds 0, 1 e 2.
# O pré-processamento é ajustado em cada fold de treino, uma vez, e reutilizado.

# %%
import sys, time, warnings
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import loguniform, randint, uniform
from sklearn.metrics import f1_score
from sklearn.model_selection import ParameterSampler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from src.data_prep import load_xy, build_preprocessor, VERSION
from src.evaluate import CV

ROOT = Path.cwd()
OUT = ROOT / "tuning" / f"E3_xgb_rs_{VERSION}.csv"
N_ITER, N_FASE2, MAX_ARVORES, PASSO, SEED = 60, 20, 1000, 50, 42
N_JOBS, THREADS = 8, 2          # 8 × 2 = 16 núcleos

BASE = dict(learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.3,
            min_child_weight=1.0, reg_lambda=1.0, balanced=False)
ESPACO = dict(learning_rate=loguniform(0.02, 0.15), max_depth=randint(2, 7),
              subsample=uniform(0.5, 0.5), colsample_bytree=loguniform(0.05, 0.8),
              min_child_weight=loguniform(1, 30), reg_lambda=loguniform(0.1, 30),
              balanced=[False, True])


def prepara(X, y, tr, va):
    pre = build_preprocessor(X, scale=False)
    A = np.asarray(pre.fit_transform(X.iloc[tr], y[tr]), dtype=np.float32)
    return A, y[tr], np.asarray(pre.transform(X.iloc[va]), dtype=np.float32), y[va]


def curva(dados, cfg):
    """Macro F1 na validação de 50 em 50 árvores (repete o último valor se parar mais cedo)."""
    A, ya, B, yb = dados
    kw = dict(cfg)
    peso = compute_sample_weight("balanced", ya) if kw.pop("balanced") else None
    t0 = time.time()
    m = XGBClassifier(n_estimators=MAX_ARVORES, tree_method="hist", eval_metric="mlogloss",
                      early_stopping_rounds=100, random_state=SEED, n_jobs=THREADS, **kw)
    m.fit(A, ya, sample_weight=peso, eval_set=[(B, yb)], verbose=False)
    feitas, f1 = m.get_booster().num_boosted_rounds(), []
    for n in range(PASSO, MAX_ARVORES + 1, PASSO):
        f1.append(f1_score(yb, m.predict(B, iteration_range=(0, n)), average="macro")
                  if n <= feitas else f1[-1])
    return np.array(f1), time.time() - t0


def main():
    X, y, _, _ = load_xy()
    y = np.asarray(y)
    folds = Parallel(5)(delayed(prepara)(X, y, tr, va) for tr, va in CV.split(X, y))
    cfgs = [BASE] + list(ParameterSampler(ESPACO, N_ITER, random_state=SEED))
    res = {}

    def corre(pares):
        saida = Parallel(N_JOBS, verbose=5)(delayed(curva)(folds[k], cfgs[i]) for i, k in pares)
        res.update(dict(zip(pares, saida)))

    def tabela(ids, ks):
        linhas = []
        for i in ids:
            C = np.array([res[i, k][0] for k in ks])
            j = C.mean(0).argmax()
            linhas.append({"config": i, **cfgs[i], "n_estimators": (j + 1) * PASSO,
                           "f1_mean": C[:, j].mean(), "f1_std": C[:, j].std(), "n_folds": len(ks),
                           **{f"fold{k}": C[n, j] for n, k in enumerate(ks)},
                           "s_fold": np.mean([res[i, k][1] for k in ks])})
        return pd.DataFrame(linhas).sort_values("f1_mean", ascending=False)

    t0 = time.time()
    corre([(i, k) for i in range(len(cfgs)) for k in (0, 1)])
    f1 = tabela(range(len(cfgs)), (0, 1))
    f1.to_csv(OUT, index=False)
    print(f"Fase 1: {time.time() - t0:.0f} s\n", f1.head(10).round(4).to_string(index=False), flush=True)

    top = sorted(set(f1.config.head(N_FASE2)) | {0})
    corre([(i, k) for i in top for k in (2, 3, 4)])
    f2 = tabela(top, range(5))
    pd.concat([f2, f1[~f1.config.isin(top)]]).to_csv(OUT, index=False)
    print(f"Fases 1+2: {time.time() - t0:.0f} s\n", f2.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
