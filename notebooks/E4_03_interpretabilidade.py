"""Interpretabilidade (PL7) e auditoria de anomalias — DAA 2026/27 (E4).

Execução (a partir da raiz do repositório):
    python notebooks/E4_03_interpretabilidade.py

Usa a Random Forest (v2, modo="anomalias", max_features=0.2) para:
1. Importância por diminuição de impureza (MDI) — top 20 features
2. Permutation importance (Macro F1) — top 20 features (sem deadlock no WSL)
3. SHAP global (TreeExplainer) — resumo de impacto médio |SHAP|
4. SHAP local — explicação de 2 casos anómalos severos (1 'mais velho' e 1 'mais novo')
5. PDP (Partial Dependence Plots) das 4 features mais importantes
6. Importância por ganho (gain) no XGBoost (v2, modo="anomalias") — top 20 features

Também cruza as anomalias do modelo final (XGBoost v2 anomalias) com as da
LR L1 (v2 anomalias) para medir o acordo inter-modelos e a taxa de 'Sem resposta'.
"""
import sys
from pathlib import Path
import warnings

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline

from src.data_prep import load_xy, build_preprocessor, load_raw, SR_CODE

OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)

LABELS = ["15-17", "18-19"] + [f"{a}-{a+4}" for a in range(20, 85, 5)] + ["85+"]
OOF_LR_ANOM = "E1_lr_l1_saga_C0.3_None_anomalias_v2"
OOF_XGB_ANOM = "final_xgb_anomalias_v2_seed0"


def get_feature_names(pre, X):
    """Extrai nomes legíveis das features após o ColumnTransformer."""
    try:
        names = pre.get_feature_names_out()
        return [n.split("__", 1)[-1] for n in names]
    except Exception:
        return [f"f_{i}" for i in range(X.shape[1])]


def auditar_anomalias():
    """Cruza OOF da LR L1 e do XGBoost final no modo 'anomalias' e mede 'Sem resposta'."""
    p_lr = ROOT / "oof" / f"{OOF_LR_ANOM}.csv"
    p_xgb = ROOT / "oof" / f"{OOF_XGB_ANOM}.csv"
    if not (p_lr.exists() and p_xgb.exists()):
        print("[Aviso] OOFs v2 de anomalias não encontrados. A saltar auditoria inter-modelos.")
        return None

    lr = pd.read_csv(p_lr)
    xgb = pd.read_csv(p_xgb)
    p_cols = [f"prob_{i}" for i in range(16)]

    for df in (lr, xgb):
        P = df[p_cols].to_numpy()
        df["pred"] = P.argmax(1)
        df["conf"] = P.max(1)
        df["dist"] = (df["pred"] - df["y_true"]).abs()
        df["dir"] = np.sign(df["pred"] - df["y_true"])

    m = lr[["PID", "y_true", "pred", "conf", "dist", "dir"]].merge(
        xgb[["PID", "pred", "conf", "dist", "dir"]],
        on="PID",
        suffixes=("_lr", "_xgb"),
    )
    m["anom_lr"] = m["dist_lr"] >= 3
    m["anom_xgb"] = m["dist_xgb"] >= 3
    m["em_ambos"] = m["anom_lr"] & m["anom_xgb"]

    raw_train, _ = load_raw(ROOT / "data")
    raw_train["n_sr"] = (raw_train == SR_CODE).sum(axis=1)

    m["PID"] = m["PID"].astype(str)
    raw_train["PID"] = raw_train["PID"].astype(str)
    m = m.merge(raw_train[["PID", "n_sr"]], on="PID", how="left")

    print("\n=== Auditoria de Anomalias (v2, modo='anomalias') ===")
    print(f"Anomalias LR L1 (>=3): {m['anom_lr'].sum()} ({m['anom_lr'].mean()*100:.1f}%)")
    print(f"Anomalias XGB   (>=3): {m['anom_xgb'].sum()} ({m['anom_xgb'].mean()*100:.1f}%)")
    print(f"Acordo (em ambos):     {m['em_ambos'].sum()}")
    print(f"Média 'Sem resposta':  anomalias (ambos) = {m.loc[m['em_ambos'], 'n_sr'].mean():.2f} "
          f"| restantes = {m.loc[~m['em_ambos'], 'n_sr'].mean():.2f}")

    m[m["anom_xgb"] | m["anom_lr"]].sort_values("dist_xgb", ascending=False).to_csv(
        OUT / "E4_anomalias_acordo_v2.csv", index=False
    )
    return m


def importancia_xgboost(X_tr, y_tr):
    """Calcula e grava o Top 20 de importância por ganho (XGBoost, modo='anomalias')."""
    try:
        from xgboost import XGBClassifier
    except ImportError:
        print("[Aviso] Pacote 'xgboost' não instalado. A saltar importância XGBoost.")
        return

    print("\nA treinar XGBoost (v2, modo='anomalias') para comparação de importâncias...")
    pre_xgb = build_preprocessor(X_tr, scale=False)
    pipe_xgb = Pipeline([
        ("pre", pre_xgb),
        ("clf", XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
        )),
    ])
    pipe_xgb.fit(X_tr, y_tr)

    X_tr_t = pipe_xgb.named_steps["pre"].transform(X_tr)
    feat_names = get_feature_names(pipe_xgb.named_steps["pre"], X_tr_t)
    xgb_clf = pipe_xgb.named_steps["clf"]

    imp = pd.Series(xgb_clf.feature_importances_, index=feat_names).sort_values(ascending=False)
    top20 = imp.head(20)
    top20.to_csv(OUT / "E4_xgb_importancia_top20.csv", header=["gain"])

    fig, ax = plt.subplots(figsize=(8, 6))
    top20.iloc[::-1].plot(kind="barh", ax=ax, color="#6b46c1")
    ax.set_title("Top 20 Features — Importância (XGBoost v2, anomalias)")
    ax.set_xlabel("Importância (gain normalizado)")
    plt.tight_layout()
    plt.savefig(OUT / "E4_xgb_importancia_top20.png", dpi=150)
    plt.close()
    print("Gravado: figures/E4_xgb_importancia_top20.png e .csv")
    print(top20.head(10).to_string())


def main():
    print("A carregar dados (v2, modo='anomalias')...")
    X, y, _, pid = load_xy(modo="anomalias")
    pre = build_preprocessor(X, scale=False)

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    tr_idx, va_idx = next(sss.split(X, y))
    X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
    y_tr, y_va = y[tr_idx], y[va_idx]

    pipe = Pipeline([
        ("pre", pre),
        ("clf", RandomForestClassifier(
            n_estimators=200,
            max_features=0.2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )),
    ])
    print("A treinar Random Forest (200 árvores, max_features=0.2, balanced)...")
    pipe.fit(X_tr, y_tr)

    X_va_t = pipe.named_steps["pre"].transform(X_va)
    if hasattr(X_va_t, "toarray"):
        X_va_t = X_va_t.toarray()
    feat_names = get_feature_names(pipe.named_steps["pre"], X_va_t)
    clf = pipe.named_steps["clf"]

    # 1. MDI
    mdi = pd.Series(clf.feature_importances_, index=feat_names).sort_values(ascending=False)
    top20_mdi = mdi.head(20)
    top20_mdi.to_csv(OUT / "E4_mdi_top20.csv", header=["mdi"])

    fig, ax = plt.subplots(figsize=(8, 6))
    top20_mdi.iloc[::-1].plot(kind="barh", ax=ax, color="#2b6cb0")
    ax.set_title("Top 20 Features — MDI (RF v2, max_features=0.2, anomalias)")
    ax.set_xlabel("Importância (diminuição média de impureza)")
    plt.tight_layout()
    plt.savefig(OUT / "E4_mdi_top20.png", dpi=150)
    plt.close()
    print("Gravado: figures/E4_mdi_top20.png e .csv")

    # 2. Permutation Importance
    print("A calcular Permutation Importance (sem deadlock, sobre X_va_t)...")
    clf.n_jobs = 1
    perm = permutation_importance(
        clf, X_va_t, y_va,
        scoring="f1_macro",
        n_repeats=3,
        random_state=42,
        n_jobs=1,
    )
    perm_s = pd.Series(perm.importances_mean, index=feat_names).sort_values(ascending=False)
    top20_perm = perm_s.head(20)
    top20_perm.to_csv(OUT / "E4_perm_top20.csv", header=["perm_f1_macro"])

    fig, ax = plt.subplots(figsize=(8, 6))
    top20_perm.iloc[::-1].plot(kind="barh", ax=ax, color="#c05621")
    ax.set_title("Top 20 Features — Permutation Importance (Macro F1, RF v2 max_features=0.2)")
    ax.set_xlabel("Queda média na Macro F1")
    plt.tight_layout()
    plt.savefig(OUT / "E4_perm_top20.png", dpi=150)
    plt.close()
    print("Gravado: figures/E4_perm_top20.png e .csv")

    # 3. PDP das 4 melhores features numéricas/ordinais
    top4_pdp = [f for f in top20_perm.index if f in X_va.columns and pd.api.types.is_numeric_dtype(X_va[f])][:4]
    if len(top4_pdp) > 0:
        print(f"A gerar PDP para: {top4_pdp} (alvo=classe 10, 60-64 anos)...")
        fig, ax = plt.subplots(figsize=(10, 8))
        PartialDependenceDisplay.from_estimator(
            pipe, X_va, features=top4_pdp, target=10,
            kind="average", ax=ax, grid_resolution=20
        )
        fig.suptitle("PDP — Efeito na probabilidade da classe 60–64 anos (RF v2 max_features=0.2)", y=1.02)
        plt.tight_layout()
        plt.savefig(OUT / "E4_pdp_top4.png", dpi=150, bbox_inches="tight")
        plt.close()
        print("Gravado: figures/E4_pdp_top4.png")

    # 4. SHAP global e local
    try:
        import shap
        print("A calcular SHAP global (amostra de 500 casos de validação)...")
        idx_sample = np.random.RandomState(42).choice(len(X_va_t), size=min(500, len(X_va_t)), replace=False)
        X_shap = X_va_t[idx_sample]

        explainer = shap.TreeExplainer(clf)
        shap_vals = explainer.shap_values(X_shap)

        if isinstance(shap_vals, list):
            mean_abs = np.mean([np.abs(sv).mean(axis=0) for sv in shap_vals], axis=0)
        else:
            mean_abs = np.abs(shap_vals).mean(axis=(0, 2))

        shap_imp = pd.Series(mean_abs, index=feat_names).sort_values(ascending=False).head(20)
        shap_imp.to_csv(OUT / "E4_shap_global_top20.csv", header=["mean_abs_shap"])

        fig, ax = plt.subplots(figsize=(8, 6))
        shap_imp.iloc[::-1].plot(kind="barh", ax=ax, color="#2f855a")
        ax.set_title("Top 20 Features — SHAP Global (RF v2 max_features=0.2, 16 classes)")
        ax.set_xlabel("Impacto médio absoluto (|SHAP|)")
        plt.tight_layout()
        plt.savefig(OUT / "E4_shap_global_top20.png", dpi=150)
        plt.close()
        print("Gravado: figures/E4_shap_global_top20.png e .csv")

        preds_va = clf.predict(X_va_t)
        diffs = preds_va - y_va
        for label_dir, cond in [("mais_velho", diffs >= 4), ("mais_novo", diffs <= -4)]:
            pos = np.where(cond)[0]
            if len(pos) == 0:
                continue
            i = pos[0]
            c_pred = preds_va[i]
            sv_i = explainer.shap_values(X_va_t[i:i+1])
            vals = sv_i[c_pred][0] if isinstance(sv_i, list) else sv_i[0, :, c_pred]
            s_loc = pd.Series(vals, index=feat_names)
            top_loc = s_loc.reindex(s_loc.abs().sort_values(ascending=False).head(12).index)

            fig, ax = plt.subplots(figsize=(8, 5))
            colors = ["#c53030" if v > 0 else "#2b6cb0" for v in top_loc.iloc[::-1]]
            top_loc.iloc[::-1].plot(kind="barh", ax=ax, color=colors)
            ax.set_title(
                f"SHAP Local ({label_dir}) — real: {LABELS[y_va[i]]} | "
                f"prev: {LABELS[c_pred]}"
            )
            ax.set_xlabel(f"Contribuição SHAP para a classe {LABELS[c_pred]}")
            plt.tight_layout()
            plt.savefig(OUT / f"E4_shap_local_{label_dir}.png", dpi=150)
            plt.close()
            print(f"Gravado: figures/E4_shap_local_{label_dir}.png")
    except ImportError:
        print("[Aviso] Pacote 'shap' não instalado no ambiente conda. Instala com: pip install shap")

    # 5. Comparação de importâncias com XGBoost (v2, modo='anomalias')
    importancia_xgboost(X_tr, y_tr)

    # 6. Auditoria de acordo inter-modelos
    auditar_anomalias()
    print("\nConcluído!")


if __name__ == "__main__":
    main()
