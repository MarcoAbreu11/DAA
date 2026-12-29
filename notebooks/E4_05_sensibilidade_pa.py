import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from src.data_prep import load_xy, build_preprocessor

X, y, _, _ = load_xy(modo="anomalias")

# Remover protocolos preventivos dependentes da idade (e derivados)
cols_pa = [c for c in X.columns if any(c.startswith(p) for p in ("PA1", "PA5", "PA6", "PA7"))]
print(f"A remover {len(cols_pa)} colunas PA: {cols_pa}")
X_sem_pa = X.drop(columns=cols_pa)

y_arr = np.asarray(y)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_xgb = np.zeros(len(y_arr), dtype=int)
oof_lr = np.zeros(len(y_arr), dtype=int)

for tr, va in skf.split(X_sem_pa, y_arr):
    # XGBoost
    prep_tree = build_preprocessor(X_sem_pa.iloc[tr], scale=False)
    pipe_xgb = Pipeline([
        ("prep", prep_tree),
        ("clf", XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05,
                              subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1))
    ])
    pipe_xgb.fit(X_sem_pa.iloc[tr], y_arr[tr])
    oof_xgb[va] = pipe_xgb.predict(X_sem_pa.iloc[va])

    # LR L1
    prep_lin = build_preprocessor(X_sem_pa.iloc[tr], scale=True)
    pipe_lr = Pipeline([
        ("prep", prep_lin),
        ("clf", LogisticRegression(penalty="l1", solver="saga", C=0.3, max_iter=1000, random_state=42))
    ])
    pipe_lr.fit(X_sem_pa.iloc[tr], y_arr[tr])
    oof_lr[va] = pipe_lr.predict(X_sem_pa.iloc[va])

d_xgb = np.abs(oof_xgb - y_arr)
d_lr = np.abs(oof_lr - y_arr)

print("\n=== RESULTADOS SEM PA1, PA5–PA7 (modo anomalias) ===")
print(f"XGBoost | Anomalias (d>=3): {(d_xgb >= 3).sum()} ({(d_xgb >= 3).mean()*100:.1f}%) | Severas (d>=4): {(d_xgb >= 4).sum()}")
print(f"LR L1   | Anomalias (d>=3): {(d_lr >= 3).sum()} ({(d_lr >= 3).mean()*100:.1f}%) | Severas (d>=4): {(d_lr >= 4).sum()}")
print(f"Acordo inter-modelos (ambos d>=3): {((d_xgb >= 3) & (d_lr >= 3)).sum()}")
