"""Auditoria final de anomalias (XGB vs LR L1) e caracterização com FE_* — DAA 2026/27 (E4).

Execução (a partir da raiz do repositório):
    python notebooks/E4_04_anomalias_finais.py

O que faz:
1. Carrega os OOF finais em modo='anomalias':
   - Modelo principal: final_xgb_anomalias_v2_seed0
   - Modelo de comparação (outra família): E1_lr_l1_saga_C0.3_None_anomalias_v2
2. Calcula anomalias (|pred - real| >= 3) e severas (>= 4), direção
   ('mais velho' vs 'mais novo'), acordo inter-modelos e taxa de 'Sem resposta'.
3. Cruza com as features descritivas do E2 (FE_N_DOENCAS, FE_PL_SCORE, FE_PHQ8)
   via add_features(X, grupos=("doencas", "limitacoes", "phq8")) apenas para
   caracterização (não são usadas no treino dos modelos finais).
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

from src.data_prep import load_xy, load_raw, SR_CODE
from src.features import add_features

OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)

OOF_XGB = "final_xgb_anomalias_v2_seed0"
OOF_LR = "E1_lr_l1_saga_C0.3_None_anomalias_v2"
FE_COLS = ["FE_N_DOENCAS", "FE_PL_SCORE", "FE_PHQ8"]


def carregar_oof(nome):
    p = ROOT / "oof" / f"{nome}.csv"
    if not p.exists():
        raise FileNotFoundError(f"Não encontrei o ficheiro OOF: {p}")
    df = pd.read_csv(p)
    p_cols = [f"prob_{i}" for i in range(16)]
    P = df[p_cols].to_numpy()
    df["pred"] = P.argmax(1)
    df["conf"] = P.max(1)
    df["diff"] = df["pred"] - df["y_true"]
    df["dist"] = df["diff"].abs()
    df["PID"] = df["PID"].astype(str)
    return df[["PID", "y_true", "pred", "conf", "diff", "dist"]]


def main():
    print("A carregar OOF finais (v2, modo='anomalias')...")
    xgb = carregar_oof(OOF_XGB)
    lr = carregar_oof(OOF_LR)

    m = xgb.merge(
        lr[["PID", "pred", "conf", "diff", "dist"]],
        on="PID",
        suffixes=("_xgb", "_lr"),
    )

    m["anom_xgb"] = m["dist_xgb"] >= 3
    m["sev_xgb"] = m["dist_xgb"] >= 4
    m["anom_lr"] = m["dist_lr"] >= 3
    m["em_ambos"] = m["anom_xgb"] & m["anom_lr"]

    # Classificação de direção no XGBoost final
    m["grupo_xgb"] = np.where(
        m["diff_xgb"] >= 3, "Mais velho (>=+3)",
        np.where(m["diff_xgb"] <= -3, "Mais novo (<=-3)", "Normal (|d|<=2)")
    )

    # Taxa de 'Sem resposta' nos dados em bruto
    raw_train, _ = load_raw(ROOT / "data")
    raw_train["PID"] = raw_train["PID"].astype(str)
    raw_train["n_sr"] = (raw_train == SR_CODE).sum(axis=1)
    m = m.merge(raw_train[["PID", "n_sr"]], on="PID", how="left")

    print("\n=== Ponto 1: Auditoria Final de Anomalias (v2, modo='anomalias') ===")
    print(f"Total de registos:       {len(m)}")
    print(f"XGB final anom (>=3):    {m['anom_xgb'].sum()} ({m['anom_xgb'].mean()*100:.1f}%)")
    print(f"XGB final sev  (>=4):    {m['sev_xgb'].sum()} ({m['sev_xgb'].mean()*100:.1f}%)")
    print(f"  -> Mais velho (>=+3):  {(m['diff_xgb'] >= 3).sum()}")
    print(f"  -> Mais novo  (<=-3):  {(m['diff_xgb'] <= -3).sum()}")
    print(f"LR L1 anom     (>=3):    {m['anom_lr'].sum()} ({m['anom_lr'].mean()*100:.1f}%)")
    print(f"Acordo (em ambos):       {m['em_ambos'].sum()}")
    print(
        f"Média 'Sem resposta':    "
        f"XGB anom = {m.loc[m['anom_xgb'], 'n_sr'].mean():.2f} | "
        f"Acordo (ambos) = {m.loc[m['em_ambos'], 'n_sr'].mean():.2f} | "
        f"Normais = {m.loc[~m['anom_xgb'], 'n_sr'].mean():.2f}"
    )

    # Ponto 2: Descrição com features auxiliares do E2
    print("\nA calcular features descritivas do E2 (doencas, limitacoes, phq8)...")
    X, _, _, pid = load_xy(modo="anomalias")
    X_fe = add_features(X.copy(), grupos=("doencas", "limitacoes", "phq8"))

    cols_disp = [c for c in FE_COLS if c in X_fe.columns]
    if not cols_disp:
        print(f"[Aviso] Nenhuma das colunas {FE_COLS} encontrada após add_features().")
        return

    df_fe = X_fe[cols_disp].copy()
    df_fe["PID"] = pd.Series(pid).astype(str).to_numpy()
    m = m.merge(df_fe, on="PID", how="left")

    # Tabela resumo por grupo (Normal vs Mais velho vs Mais novo)
    resumo = m.groupby("grupo_xgb")[cols_disp + ["n_sr", "conf_xgb"]].agg(["count", "mean", "median"])
    print("\n=== Ponto 2: Perfil Descritivo das Anomalias (XGB final) ===")
    print(m.groupby("grupo_xgb")[cols_disp + ["n_sr", "conf_xgb"]].mean().round(2).to_string())

    # Guardar ficheiros novos
    m.to_csv(OUT / "E4_anomalias_finais_v2.csv", index=False)
    resumo.to_csv(OUT / "E4_perfil_anomalias_fe.csv")

    # Gráfico comparativo das 3 features FE_* + n_sr
    ordem = ["Mais novo (<=-3)", "Normal (|d|<=2)", "Mais velho (>=+3)"]
    medias = m.groupby("grupo_xgb")[cols_disp].mean().reindex(ordem)

    fig, axes = plt.subplots(1, len(cols_disp), figsize=(4.5 * len(cols_disp), 4.2))
    if len(cols_disp) == 1:
        axes = [axes]
    cores = ["#2b6cb0", "#718096", "#c53030"]

    for ax, col in zip(axes, cols_disp):
        medias[col].plot(kind="bar", ax=ax, color=cores, edgecolor="black", linewidth=0.5)
        ax.set_title(col)
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=15)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Perfil médio das anomalias (XGB final, v2 modo='anomalias')", y=1.02)
    plt.tight_layout()
    plt.savefig(OUT / "E4_perfil_anomalias_fe.png", dpi=150, bbox_inches="tight")
    plt.close()

    print("\nGravados:")
    print("  - figures/E4_anomalias_finais_v2.csv")
    print("  - figures/E4_perfil_anomalias_fe.csv")
    print("  - figures/E4_perfil_anomalias_fe.png")


if __name__ == "__main__":
    main()
