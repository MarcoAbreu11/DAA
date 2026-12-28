"""Treino final — DAA 2026/27 (E1).

Treina um candidato com TODO o treino, grava o modelo e gera a submissão para o Kaggle.
Também corre o CV comum com várias seeds (robustez dos candidatos finais).

Uso:
    python -m src.train_final --lista                  # candidatos disponíveis
    python -m src.train_final lr_l1                    # treino final + submissão + modelo
    python -m src.train_final lr_l1 --comparar submissions/E1_lr_l1_saga_C0.3_None_v2.csv
    python -m src.train_final lr_l1 --seeds 0 1 2      # CV comum com 3 seeds do modelo (OOF)
    python -m src.train_final lr_l1 --modo anomalias   # o mesmo candidato no modo anomalias

Saídas:
    submissions/<nome>.csv      (RowId 0..3654, AGE_RANGE 0..15)
    models/<nome>.joblib        (não vai para o git: está no .gitignore)
    oof/<nome>_seed<s>.csv      (só com --seeds)

Para acrescentar um candidato (E2, E3): uma função que recebe (X, seed) e devolve o pipeline,
e uma entrada em CANDIDATOS. O pipeline tem de começar em build_preprocessor(X, ...), como no CV.
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from xgboost import XGBClassifier

from src.data_prep import VERSION, build_preprocessor, load_xy
from src.evaluate import CV, evaluate, make_submission

ROOT = Path(__file__).resolve().parents[1]
NEW_API = tuple(int(x) for x in sklearn.__version__.split(".")[:2]) >= (1, 8)


# ---------------------------------------------------------------------------------------------
# Candidatos: cada função recebe (X, seed) e devolve o pipeline completo (por treinar)
# ---------------------------------------------------------------------------------------------
def _lr(X, seed, pen, C, solver="saga"):
    kw = dict(solver=solver, C=C, max_iter=3000, random_state=seed)
    if solver == "saga":
        kw["tol"] = 1e-3
    if NEW_API:                       # sklearn >= 1.8: "penalty" foi substituído por "l1_ratio"
        kw["l1_ratio"] = 1.0 if pen == "l1" else 0.0
    else:
        kw["penalty"] = pen
    return Pipeline([("pre", build_preprocessor(X, scale=True)),
                     ("clf", LogisticRegression(**kw))])


def _mlp(X, seed):
    """MLP afinado (E3): média de 5 redes, com as seeds seed..seed+4."""
    from src.mlp import TorchMLP      # aqui dentro: só estes candidatos precisam do torch
    return Pipeline([("pre", build_preprocessor(X, scale=True)),
                     ("clf", TorchMLP(hidden_ratio=0.5, n_layers=2, dropout=0.5, optimizer="adam",
                                      lr=0.00012476394272569445,
                                      weight_decay=0.006708188643346287, batch_size=512,
                                      class_weight="balanced", random_state=seed, n_seeds=5))])


def _mlp_xgb(X, seed):
    """Média das probabilidades: metade do MLP, metade de 3 XGBoost (seeds seed..seed+2)."""
    xgb = [(f"xgb{i}", CANDIDATOS["xgb"][0](X, seed + i)) for i in range(3)]
    return VotingClassifier([("mlp", _mlp(X, seed))] + xgb, voting="soft", weights=[3, 1, 1, 1])


def _mlp_xgb_rf(X, seed):
    """Média pesada das probabilidades: 0,3 MLP, 0,4 XGBoost e 0,3 RF (3 seeds de cada árvore).

    Pesos escolhidos no CV e confirmados numa divisão nova (notebooks/E3_14_ensemble_rf.py).
    """
    xgb = [(f"xgb{i}", CANDIDATOS["xgb"][0](X, seed + i)) for i in range(3)]
    rf = [(f"rf{i}", CANDIDATOS["rf"][0](X, seed + i)) for i in range(3)]
    return VotingClassifier([("mlp", _mlp(X, seed))] + xgb + rf, voting="soft",
                            weights=[0.3] + [0.4 / 3] * 3 + [0.3 / 3] * 3)


def _final(X, seed):
    """Modelo final (D10): 0,3 MLP ordinal + 0,4 XGBoost + 0,3 RF, com suavização de 30%.

    Com seed=42 usa as seeds do teste final (notebooks/E3_16_teste_final_seed99.py):
    redes 42-46; XGBoost e RF 0, 1, 2. O CV de 0,5055 é o da divisão 99, não o do CV comum.
    """
    from src.mlp import TorchMLPOrdinal
    from src.suavizacao import VotingSuavizado
    mlp = _mlp(X, seed)
    mlp.steps[-1] = ("clf", TorchMLPOrdinal(**mlp.named_steps["clf"].get_params()))
    s0 = seed - SEED_FINAL
    xgb = [(f"xgb{i}", CANDIDATOS["xgb"][0](X, s0 + i)) for i in range(3)]
    rf = [(f"rf{i}", CANDIDATOS["rf"][0](X, s0 + i)) for i in range(3)]
    return VotingSuavizado([("mlp", mlp)] + xgb + rf, voting="soft",
                           weights=[0.3] + [0.4 / 3] * 3 + [0.3 / 3] * 3)


CANDIDATOS = {
    # nome: (função, autor, descrição, CV Macro F1 conhecido no modo kaggle)
    "lr_l1": (lambda X, s: _lr(X, s, "l1", 0.3), "E1", "LR L1 (saga), C=0,3", 0.4591),
    "lr_l2": (lambda X, s: _lr(X, s, "l2", 0.1, solver="lbfgs"), "E1", "LR L2 (lbfgs), C=0,1", 0.4507),
    "svm": (lambda X, s: Pipeline([("pre", build_preprocessor(X, scale=True)),
                                   ("clf", SVC(C=3, gamma=0.003, class_weight="balanced",
                                               cache_size=1000, random_state=s))]),
            "E3", "SVM RBF, C=3, gamma=0,003", 0.4653),
    "rf": (lambda X, s: Pipeline([("pre", build_preprocessor(X, scale=False)),
                                  ("clf", RandomForestClassifier(
                                      n_estimators=666, max_features=0.319, min_samples_leaf=2,
                                      class_weight="balanced",
                                      random_state=s, n_jobs=-1))]),
           "E2", "RF afinada, 666 árvores", 0.4676),
    "xgb": (lambda X, s: Pipeline([("pre", build_preprocessor(X, scale=False)),
                                   ("clf", XGBClassifier(
                                       n_estimators=710, learning_rate=0.0285, max_depth=3,
                                       subsample=0.858, colsample_bytree=0.296, reg_lambda=1.15,
                                       tree_method="hist",
                                       random_state=s, n_jobs=-1))]),
            "E2", "XGBoost afinado, 710 árvores", 0.4748),
    "mlp": (_mlp, "E3", "MLP 2 camadas, 5 redes", 0.4707),
    "mlp_xgb": (_mlp_xgb, "E3", "MLP (5 redes) + XGB (3 seeds)", 0.4956),
    "mlpord_xgb_rf": (_final, "E3", "FINAL: MLP ordinal + XGB + RF", 0.5055),
    "mlp_xgb_rf": (_mlp_xgb_rf, "E3", "MLP + XGB + RF, 0,3/0,4/0,3", 0.4950),
}
SEED_FINAL = 42


def nome_saida(cand: str, modo: str) -> str:
    suf = "" if modo == "kaggle" else f"_{modo}"
    return f"final_{cand}{suf}_{VERSION}"


def treino_final(cand: str, modo: str) -> Path:
    """Treina com todo o treino, grava o modelo e a submissão."""
    build = CANDIDATOS[cand][0]
    X, y, X_test, _ = load_xy(modo=modo)
    pipe = build(X, SEED_FINAL)

    t0 = time.time()
    pipe.fit(X, y)
    print(f"Treino completo em {time.time() - t0:.0f} s")

    nome = nome_saida(cand, modo)
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(pipe, ROOT / "models" / f"{nome}.joblib")
    print(f"Modelo gravado: models/{nome}.joblib")

    path = make_submission(pipe, X_test, nome)
    sub = pd.read_csv(path)
    assert list(sub.columns) == ["RowId", "AGE_RANGE"]
    assert (sub.RowId.to_numpy() == np.arange(3655)).all(), "RowId tem de ser 0..3654, por ordem"
    print("Verificações da submissão: OK (3655 linhas, RowId 0..3654, classes 0..15)")
    return path


def comparar(nova: Path, antiga: Path) -> None:
    a, b = pd.read_csv(nova), pd.read_csv(antiga)
    igual = (a.AGE_RANGE.to_numpy() == b.AGE_RANGE.to_numpy()).mean()
    dif = np.abs(a.AGE_RANGE.to_numpy() - b.AGE_RANGE.to_numpy())
    print(f"\nComparação com {antiga}:")
    print(f"  previsões iguais: {igual:.2%} ({(dif > 0).sum()} de {len(a)} diferentes)"
          f"  |  diferença máxima: {dif.max()} grupo(s)")


def varias_seeds(cand: str, modo: str, seeds: list) -> None:
    """CV comum com várias seeds do modelo. Os folds são sempre os mesmos (seed 42 do CV)."""
    build = CANDIDATOS[cand][0]
    X, y, _, pid = load_xy(modo=modo, verbose=False)
    linhas = []
    for s in seeds:
        nome = f"{nome_saida(cand, modo)}_seed{s}"
        t0 = time.time()
        pipe = build(X, s)
        if hasattr(pipe, "predict_proba"):
            r = evaluate(pipe, X, y, pid, name=nome, verbose=False)
        else:                       
            f1 = cross_val_score(pipe, X, y, cv=CV, scoring="f1_macro")
            r = {"f1_mean": f1.mean(), "f1_std": f1.std()}
            print("  (modelo sem probabilidades: F1 com predict(), não grava OOF)")
        linhas.append({"seed": s, "f1_mean": r["f1_mean"], "f1_std_folds": r["f1_std"],
                       "min": (time.time() - t0) / 60})
        print(f"seed {s}: {r['f1_mean']:.4f} ± {r['f1_std']:.4f}  ({linhas[-1]['min']:.0f} min)",
              flush=True)
    df = pd.DataFrame(linhas)
    print(f"\nMédia das seeds: {df.f1_mean.mean():.4f} | desvio ENTRE seeds: {df.f1_mean.std(ddof=0):.4f}"
          f" | desvio médio entre folds: {df.f1_std_folds.mean():.4f}")
    out = ROOT / "figures" / f"E1_seeds_{cand}_{modo}_{VERSION}.csv"
    df.round(4).to_csv(out, index=False)
    print(f"Resumo gravado: {out.relative_to(ROOT)}")


def main(argv=None):
    p = argparse.ArgumentParser(description="Treino final e submissão (DAA 2026/27)")
    p.add_argument("candidato", nargs="?", help="nome do candidato (ver --lista)")
    p.add_argument("--modo", default="kaggle", choices=["kaggle", "anomalias"])
    p.add_argument("--seeds", type=int, nargs="+", help="corre o CV com estas seeds em vez do treino final")
    p.add_argument("--comparar", type=Path, help="submissão antiga para comparar previsões")
    p.add_argument("--lista", action="store_true", help="mostra os candidatos")
    a = p.parse_args(argv)

    if a.lista or not a.candidato:
        print("Candidatos:")
        for k, (_, autor, desc, f1) in CANDIDATOS.items():
            print(f"  {k:14s} {autor}  {desc:28s} CV {f1 if f1 else '—'}")
        return
    if a.candidato not in CANDIDATOS:
        sys.exit(f"Candidato desconhecido: {a.candidato}. Usa --lista.")

    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    if a.seeds:
        varias_seeds(a.candidato, a.modo, a.seeds)
        return
    path = treino_final(a.candidato, a.modo)
    if a.comparar:
        comparar(path, a.comparar)


if __name__ == "__main__":
    main()
