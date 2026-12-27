# %% [markdown]
# # E3 — Teste final: entra o MLP ordinal? (v2, divisão nova, seed 99)
# Correr a partir da raiz:  .venv/bin/python -m notebooks.E3_16_teste_final_seed99
#
# A (baseline):  0,3 MLP atual   + 0,4 XGB + 0,3 RF, suavização de 30%
# B (candidato): 0,3 MLP ordinal + 0,4 XGB + 0,3 RF, suavização de 30%
#
# Regra (definida pelo grupo antes de correr): B entra se Δ > 0 e ≥ 4/5 folds, ou Δ > 0,0040 e
# ≥ 3/5 folds, face a A. Se não passar, fica A. Depois disto não há mais testes.
#
# Tudo congelado: hiperparâmetros de src/train_final.py, 5 redes (seeds 42–46), 3 XGB e 3 RF (seeds
# 0, 1, 2), pesos e fração. O XGB e a RF são as mesmas previsões em A e B: só muda o MLP.
# Corre uma só vez: se oof/seed99/ já existir, não treina e só refaz a tabela.
#
# Resultado: A 0,4979, B 0,5055; Δ = +0,0076, 5/5 folds. Entra B.

# %%
import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from src.data_prep import build_preprocessor, load_xy
from src.mlp import TorchMLPOrdinal
from src.suavizacao import suavizar
from src.train_final import CANDIDATOS

SEED_CV = 99
PASTA = f"oof/seed{SEED_CV}"
PESOS = {"mlp": 0.3, "XGB": 0.4, "RF": 0.3}
SEEDS_ARVORES = (0, 1, 2)
SEED_MLP = 42                    # 5 redes: 42–46


def mlp_ordinal(X, seed):
    """O mesmo pipeline e os mesmos parâmetros do MLP atual, com a versão ordinal da rede."""
    params = CANDIDATOS["mlp"][0](X, seed).named_steps["clf"].get_params()
    return Pipeline([("pre", build_preprocessor(X, scale=True)), ("clf", TorchMLPOrdinal(**params))])


def tarefas():
    """(modelo, função que cria o pipeline, seed)"""
    t = [("MLP", CANDIDATOS["mlp"][0], SEED_MLP), ("MLP_ordinal", mlp_ordinal, SEED_MLP)]
    t += [("XGB", CANDIDATOS["xgb"][0], s) for s in SEEDS_ARVORES]
    return t + [("RF", CANDIDATOS["rf"][0], s) for s in SEEDS_ARVORES]


def prever(criar, seed, X, y, tr, va, threads):
    """Treina no fold de treino e devolve as probabilidades no fold de validação."""
    import torch
    torch.set_num_threads(threads)
    pipe = criar(X, seed)
    if "n_jobs" in pipe.named_steps["clf"].get_params():
        pipe.set_params(clf__n_jobs=threads)
    pipe.fit(X.iloc[tr], y[tr])
    assert (pipe.classes_ == np.arange(16)).all()
    return pipe.predict_proba(X.iloc[va])


def treinar(X, y, seed_cv, folds=range(5), n_jobs=6, threads=2):
    """OOF de cada modelo (média das seeds) na divisão seed_cv."""
    divs = list(StratifiedKFold(5, shuffle=True, random_state=seed_cv).split(X, y))
    tar = [(m, f, s, k) for m, f, s in tarefas() for k in folds]
    res = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(prever)(f, s, X, y, *divs[k], threads) for _, f, s, k in tar)
    n_seeds = pd.Series([m for m, _, _ in tarefas()]).value_counts()
    oof = {m: np.zeros((len(y), 16)) for m in n_seeds.index}
    for (m, _, _, k), p in zip(tar, res):
        oof[m][divs[k][1]] += p / n_seeds[m]
    return oof


def comparar(oof, y, seed_cv):
    """Macro F1 de A e de B em cada fold."""
    pred = {n: suavizar(PESOS["mlp"] * oof[m] + PESOS["XGB"] * oof["XGB"]
                        + PESOS["RF"] * oof["RF"]).argmax(1)
            for n, m in (("A", "MLP"), ("B", "MLP_ordinal"))}
    linhas = []
    for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed_cv).split(y, y)):
        linhas.append({"fold": k, **{n: f1_score(y[va], p[va], average="macro")
                                     for n, p in pred.items()}})
    d = pd.DataFrame(linhas)
    d["delta"] = d.B - d.A
    return d, pred


# %%
if __name__ == "__main__":
    X, y, _, _ = load_xy(verbose=False)
    if os.path.exists(PASTA):
        print(f"{PASTA}/ já existe: não treina de novo.")
    else:
        novo = treinar(X, y, SEED_CV)
        os.makedirs(PASTA)
        for m, p in novo.items():
            np.save(f"{PASTA}/{m}.npy", p.astype(np.float32))
    oof = {m: np.load(f"{PASTA}/{m}.npy") for m in ("MLP", "MLP_ordinal", "XGB", "RF")}

    tab, pred = comparar(oof, y, SEED_CV)
    print(tab.round(4).to_string(index=False))
    delta, ganha = tab.delta.mean(), int((tab.delta > 0).sum())
    for n in "AB":
        erro = np.abs(pred[n] - y)
        print(f"{n}: {tab[n].mean():.4f} ± {tab[n].std(ddof=0):.4f} | acerta {(erro == 0).mean():.1%} | "
              f"≤ 1 grupo {(erro <= 1).mean():.1%} | ≥ 3 grupos {(erro >= 3).mean():.1%}")
    passa = (delta > 0 and ganha >= 4) or (delta > 0.0040 and ganha >= 3)
    print(f"Δ = {delta:+.4f}, {ganha}/5 folds -> {'B entra' if passa else 'fica A'}")
    tab.round(4).to_csv("tuning/E3_teste_final_seed99_v2.csv", index=False)
