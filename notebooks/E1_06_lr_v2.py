# %% [markdown]
# # E1 — Estudo da Regressão Logística sobre o data_prep v2 (Fase 2)
# Pedido pelo plano: solver lbfgs vs saga, penalização L2 vs L1, C e class_weight.
#
#   python -m notebooks.E1_06_lr_v2            # grelha toda (~1h30 com 1 processador)
#   python -m notebooks.E1_06_lr_v2 0 1 2      # só as configurações indicadas (para paralelizar)
#   python -m notebooks.E1_06_lr_v2 final      # escolhe a melhor, gera OOF, submissão e modo anomalias
#
# Cada configuração acrescenta uma linha a figures/E1_lr_v2_grid.csv.
# O saga com L1 é lento (~3,5 min por fold): por isso a grelha L1 é mais curta.

# %%
import sys, time, warnings
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
warnings.filterwarnings("ignore")

import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.data_prep import load_xy, build_preprocessor, VERSION
from src.evaluate import evaluate, make_submission

GRID_CSV = Path("figures/E1_lr_v2_grid.csv")
NEW_API = tuple(int(x) for x in sklearn.__version__.split(".")[:2]) >= (1, 8)


def lr_kwargs(pen: str, solver: str, C: float, cw):
    """L1/L2 de forma compatível com sklearn < 1.8 (penalty=) e >= 1.8 (l1_ratio=)."""
    kw = dict(solver=solver, C=C, class_weight=cw, max_iter=3000)
    if solver == "saga":
        kw["tol"] = 1e-3          # o saga converge devagar; 1e-3 chega para estas diferenças
    if NEW_API:
        kw["l1_ratio"] = 1.0 if pen == "l1" else 0.0
    else:
        kw["penalty"] = pen
    return kw


CONFIGS = (
    [("l2", "lbfgs", C, cw) for C in (0.01, 0.03, 0.1, 0.3, 1.0) for cw in (None, "balanced")]
    + [("l2", "saga", 0.1, None)]                                     # mesmo modelo, outro solver
    + [("l1", "saga", C, None) for C in (0.05, 0.1, 0.2)]
    + [("l1", "saga", C, None) for C in (0.3, 0.5)]               # a L1 ainda subia em C = 0,2
)


def name(pen, solver, C, cw, modo="kaggle"):
    suf = "" if modo == "kaggle" else f"_{modo}"
    return f"E1_lr_{pen}_{solver}_C{C}_{cw}{suf}_{VERSION}"


def pipe(X, pen, solver, C, cw):
    return Pipeline([("pre", build_preprocessor(X, scale=True)),
                     ("clf", LogisticRegression(**lr_kwargs(pen, solver, C, cw)))])


def run(indices):
    X, y, _, pid = load_xy(verbose=False)
    for i in indices:
        pen, solver, C, cw = CONFIGS[i]
        t = time.time()
        r = evaluate(pipe(X, pen, solver, C, cw), X, y, pid, name(pen, solver, C, cw), verbose=False)
        row = {"config": i, "penalidade": pen, "solver": solver, "C": C, "class_weight": str(cw),
               "f1_mean": round(r["f1_mean"], 4), "f1_std": round(r["f1_std"], 4),
               "folds": " ".join(f"{s:.4f}" for s in r["f1_folds"]),
               "erro_le1": round(r["err_dist"]["0"] + r["err_dist"]["1"], 3),
               "erro_ge3": round(r["err_dist"][">=3"], 3), "min": round((time.time() - t) / 60, 1)}
        pd.DataFrame([row]).to_csv(GRID_CSV, mode="a", header=not GRID_CSV.exists(), index=False)
        print(row, flush=True)


def final():
    # keep_default_na=False: senão o pandas lê o texto "None" como valor em falta
    grid = (pd.read_csv(GRID_CSV, keep_default_na=False)
            .drop_duplicates("config", keep="last").sort_values("f1_mean", ascending=False))
    print(grid.drop(columns="folds").to_string(index=False))
    best = grid.iloc[0]
    cw = None if best.class_weight == "None" else best.class_weight
    cfg = (best.penalidade, best.solver, float(best.C), cw)
    print("\nMelhor:", name(*cfg))

    # Submissão com o melhor modelo treinado no treino completo
    X, y, X_test, pid = load_xy(verbose=False)
    make_submission(pipe(X, *cfg).fit(X, y), X_test, name(*cfg))

    # A mesma configuração no modo anomalias, para o E4
    Xa, ya, _, pida = load_xy(modo="anomalias", verbose=False)
    r = evaluate(pipe(Xa, *cfg), Xa, ya, pida, name(*cfg, modo="anomalias"))
    print("Modo anomalias:", round(r["f1_mean"], 4), "±", round(r["f1_std"], 4))


if __name__ == "__main__":
    args = sys.argv[1:]
    if args == ["final"]:
        final()
    else:
        run([int(a) for a in args] if args else range(len(CONFIGS)))
