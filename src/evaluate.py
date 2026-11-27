"""Avaliação comum — DAA 2026/27.

Todos usam o MESMO CV e esta função, para os resultados serem comparáveis.

    from src.evaluate import CV, evaluate, make_submission
    res = evaluate(pipe, X, y, pid, name="E1_lr_v1")
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_sample_weight

ROOT = Path(__file__).resolve().parents[1]
N_CLASSES = 16
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


def evaluate(pipe, X, y, pid, name, sample_weight_step=None, save=True, verbose=True):
    """Treina o pipeline em cada fold do CV comum e grava as previsões OOF.

    sample_weight_step: nome do passo final do pipeline (ex.: "clf") para passar
    sample_weight='balanced' calculado só no fold de treino (útil no XGBoost).
    """
    y = np.asarray(y)
    proba = np.zeros((len(y), N_CLASSES))
    fold_id = np.zeros(len(y), dtype=int)
    scores, times = [], []

    for k, (tr, va) in enumerate(CV.split(X, y)):
        model = clone(pipe)
        fit_kw = {}
        if sample_weight_step:
            fit_kw[f"{sample_weight_step}__sample_weight"] = compute_sample_weight("balanced", y[tr])
        t0 = time.time()
        model.fit(X.iloc[tr], y[tr], **fit_kw)
        times.append(time.time() - t0)

        p = model.predict_proba(X.iloc[va])
        cols = np.asarray(model.classes_, dtype=int)
        proba[np.ix_(va, cols)] = p
        fold_id[va] = k
        scores.append(f1_score(y[va], cols[p.argmax(1)], average="macro"))

    pred = proba.argmax(1)
    err = np.abs(pred - y)
    res = {
        "name": name,
        "f1_mean": float(np.mean(scores)),
        "f1_std": float(np.std(scores)),
        "f1_folds": [round(s, 4) for s in scores],
        "f1_per_class": f1_score(y, pred, average=None, labels=range(N_CLASSES)),
        "err_dist": {"0": np.mean(err == 0), "1": np.mean(err == 1),
                     "2": np.mean(err == 2), ">=3": np.mean(err >= 3)},
        "fit_time_per_fold": float(np.mean(times)),
    }

    if save:
        oof = pd.DataFrame(proba, columns=[f"prob_{i}" for i in range(N_CLASSES)])
        oof.insert(0, "fold", fold_id)
        oof.insert(0, "y_true", y)
        oof.insert(0, "PID", pid)
        (ROOT / "oof").mkdir(exist_ok=True)
        oof.to_csv(ROOT / "oof" / f"{name}.csv", index=False)

    if verbose:
        print(f"\n=== {name} ===")
        print(f"Macro F1: {res['f1_mean']:.4f} ± {res['f1_std']:.4f}   folds {res['f1_folds']}")
        print("F1 por classe:", np.round(res["f1_per_class"], 2))
        print("|prev - real|:", {k: f"{v:.0%}" for k, v in res["err_dist"].items()})
        print(f"tempo de treino por fold: {res['fit_time_per_fold']:.1f}s")
    return res


def make_submission(model, X_test, name):
    """Gera submissions/<name>.csv com RowId = posição da linha no teste."""
    pred = np.asarray(model.predict(X_test)).astype(int)
    sub = pd.DataFrame({"RowId": np.arange(len(X_test)), "AGE_RANGE": pred})
    assert len(sub) == 3655 and sub.AGE_RANGE.between(0, 15).all()
    (ROOT / "submissions").mkdir(exist_ok=True)
    path = ROOT / "submissions" / f"{name}.csv"
    sub.to_csv(path, index=False)
    print(f"Submissão gravada: {path}  | distribuição prevista: {np.bincount(pred, minlength=16)}")
    return path
