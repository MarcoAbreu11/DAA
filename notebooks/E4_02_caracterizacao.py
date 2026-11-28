"""E4 — Caracterização dos grupos etários (saúde, comportamento e socioeconómico).

Uso (na raiz do repo):
    python notebooks/E4_02_caracterizacao.py

Gera tabelas estatísticas (qui-quadrado / V de Cramér / Kruskal-Wallis) e figuras em figures/
para a Secção 8 do relatório e para o checkpoint.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, kruskal

from src.data_prep import load_raw, NA_CODE, SR_CODE

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)

LABELS = ["15-17", "18-19"] + [f"{a}-{a+4}" for a in range(20, 85, 5)] + ["85+"]

# Blocos atribuídos ao E4 + comportamento e fatores socioeconómicos do enunciado
BLOCOS_E4 = {
    "Saúde Geral e Mental": ["HS1", "HS2", "HS3", "PN1", "PN2", "MH1A", "MH1B", "MH1C", "MH1D", "MH1E", "MH1F", "MH1G", "MH1H"],
    "Limitações e Autonomia": ["PL1", "PL2", "PL3", "PL4", "PL5", "PL6", "PL7", "PL8", "PL9_tot", "PC1A", "PC1B", "PC1C", "PC1D", "PC1E", "HA1A", "HA1B", "HA1C", "HA1D", "HA1E", "HA1F", "HA1G"],
    "Suporte Social e Cuidados": ["SS1", "SS2", "SS3", "IC1", "IC2", "IC3"],
    "Alimentação (DH1-IN71)": ["DH1", "DH2", "DH3", "DH4", "DH5", "DH6", "IN71"] + [f"IN{i}" for i in range(29, 43)],
    "Comportamento (Outros)": ["PE1", "PE8", "PE9", "SK1", "SK5", "AL1", "AL6", "BM1", "BM2"],
    "Socioeconómico": ["HATLEVEL", "MAINSTAT", "HHINCOME", "DEG_URB", "NUTS2_AG", "SEX"],
}


def cramers_v(ct: pd.DataFrame) -> tuple[float, float]:
    chi2, p, _, _ = chi2_contingency(ct)
    n = ct.values.sum()
    r, k = ct.shape
    denom = n * (min(r - 1, k - 1))
    v = np.sqrt(chi2 / denom) if denom > 0 else 0.0
    return float(p), float(v)


def main():
    train, _ = load_raw(ROOT / "data")
    y = train["AGE_RANGE"].astype(int)

    # Criar IMC derivado se BM1/BM2 existirem
    bm1 = pd.to_numeric(train["BM1"].where(~train["BM1"].isin([NA_CODE, SR_CODE])), errors="coerce")
    bm2 = pd.to_numeric(train["BM2"].where(~train["BM2"].isin([NA_CODE, SR_CODE])), errors="coerce")
    train["IMC"] = bm2 / ((bm1 / 100.0) ** 2)

    resultados = []
    for dominio, cols in BLOCOS_E4.items():
        for col in cols:
            if col not in train.columns:
                continue
            s = train[col]
            valid_mask = ~s.isin([NA_CODE, SR_CODE]) & s.notna()
            s_val = s[valid_mask]
            y_val = y[valid_mask]
            if len(s_val) < 30:
                continue

            num_s = pd.to_numeric(s_val, errors="coerce")
            if num_s.notna().all() and num_s.nunique() > 6:
                grupos = [num_s[y_val == k].values for k in range(16) if (y_val == k).sum() > 0]
                stat, p = kruskal(*grupos)
                resultados.append({
                    "Dominio": dominio,
                    "Variavel": col,
                    "Teste": "Kruskal-Wallis",
                    "N_validos": len(s_val),
                    "p_value": p,
                    "Effect_size_CramerV": np.nan,
                    "Stat_KW": round(float(stat), 2),
                })
            else:
                ct = pd.crosstab(s_val, y_val)
                if ct.shape[0] < 2 or ct.shape[1] < 2:
                    continue
                p, v = cramers_v(ct)
                resultados.append({
                    "Dominio": dominio,
                    "Variavel": col,
                    "Teste": "Qui-Quadrado",
                    "N_validos": len(s_val),
                    "p_value": p,
                    "Effect_size_CramerV": round(v, 4),
                    "Stat_KW": np.nan,
                })

    res_df = pd.DataFrame(resultados).sort_values(
        by=["Effect_size_CramerV", "Stat_KW"], ascending=False
    )
    res_df.to_csv(OUT / "E4_testes_caracterizacao.csv", index=False)
    print("=== Top 20 variáveis por força de associação (V de Cramér / KW) ===")
    print(res_df.head(20).to_string(index=False))

    # --- Figura 1: Perfil de Saúde Geral (HS1, HS2, HS3) por grupo etário ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=False)

    # HS1: Saúde autopercecionada (% Mau ou Razoável)
    hs1_bad = train["HS1"].isin(["Mau", "Razoável"]).groupby(y).mean() * 100
    axes[0].plot(range(16), hs1_bad.reindex(range(16)), marker="o", color="#C44E52")
    axes[0].set_title("HS1: Saúde 'Má' ou 'Razoável' (%)")
    axes[0].set_xticks(range(0, 16, 2))
    axes[0].set_xticklabels([LABELS[i] for i in range(0, 16, 2)], rotation=45, fontsize=8)
    axes[0].set_ylabel("% no grupo etário")
    axes[0].grid(alpha=0.3)

    # HS2: Doença prolongada (% Sim)
    hs2_sim = (train["HS2"] == "Sim").groupby(y).mean() * 100
    axes[1].plot(range(16), hs2_sim.reindex(range(16)), marker="s", color="#4C72B0")
    axes[1].set_title("HS2: Problema de saúde prolongado (%)")
    axes[1].set_xticks(range(0, 16, 2))
    axes[1].set_xticklabels([LABELS[i] for i in range(0, 16, 2)], rotation=45, fontsize=8)
    axes[1].grid(alpha=0.3)

    # HS3: Limitação severa ou moderada (% Limitado)
    hs3_lim = train["HS3"].isin(["Limitado mas não severamente", "Severamente limitado"]).groupby(y).mean() * 100
    axes[2].plot(range(16), hs3_lim.reindex(range(16)), marker="^", color="#55A868")
    axes[2].set_title("HS3: Alguma limitação nas atividades (%)")
    axes[2].set_xticks(range(0, 16, 2))
    axes[2].set_xticklabels([LABELS[i] for i in range(0, 16, 2)], rotation=45, fontsize=8)
    axes[2].grid(alpha=0.3)

    fig.suptitle("Evolução da saúde autopercecionada e limitações por grupo etário", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "E4_perfil_saude_HS.png", dpi=160)
    plt.close(fig)

    # --- Figura 2: Perfil Socioeconómico (MAINSTAT e HATLEVEL) por grupo etário ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ct_main = pd.crosstab(y, train["MAINSTAT"], normalize="index") * 100
    top_main = ct_main.mean().sort_values(ascending=False).head(5).index
    ct_main[top_main].plot(kind="bar", stacked=True, ax=axes[0], colormap="tab10", width=0.82)
    axes[0].set_title("Condição perante o trabalho (MAINSTAT - Top 5)")
    axes[0].set_xlabel("Grupo etário")
    axes[0].set_ylabel("%")
    axes[0].set_xticklabels(LABELS, rotation=45, ha="right", fontsize=8)
    axes[0].legend(fontsize=7, loc="upper right")

    ct_hat = pd.crosstab(y, train["HATLEVEL"], normalize="index") * 100
    top_hat = ct_hat.mean().sort_values(ascending=False).head(5).index
    ct_hat[top_hat].plot(kind="bar", stacked=True, ax=axes[1], colormap="Set2", width=0.82)
    axes[1].set_title("Nível de escolaridade (HATLEVEL - Top 5)")
    axes[1].set_xlabel("Grupo etário")
    axes[1].set_ylabel("%")
    axes[1].set_xticklabels(LABELS, rotation=45, ha="right", fontsize=8)
    axes[1].legend(fontsize=7, loc="upper right")

    fig.tight_layout()
    fig.savefig(OUT / "E4_perfil_socioeconomico.png", dpi=160)
    plt.close(fig)

    # --- Figura 3: Alimentação e Suporte Social (DH1, DH5, SS1) ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    dh1_diario = (train["DH1"] == "Uma vez ou mais por dia").groupby(y).mean() * 100
    dh5_diario = (train["DH5"] == "Uma vez ou mais por dia").groupby(y).mean() * 100
    axes[0].plot(range(16), dh1_diario.reindex(range(16)), marker="o", label="DH1 (diário)")
    axes[0].plot(range(16), dh5_diario.reindex(range(16)), marker="s", label="DH5 (diário)")
    axes[0].set_title("Hábitos alimentares diários por grupo etário")
    axes[0].set_xticks(range(0, 16, 2))
    axes[0].set_xticklabels([LABELS[i] for i in range(0, 16, 2)], rotation=45, fontsize=8)
    axes[0].set_ylabel("% consumo diário")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    ss1_poucos = train["SS1"].isin(["Nenhuma", "1 ou 2"]).groupby(y).mean() * 100
    axes[1].bar(range(16), ss1_poucos.reindex(range(16)), color="#8172B2")
    axes[1].set_title("SS1: Rede de apoio reduzida (0 a 2 pessoas próximas)")
    axes[1].set_xticks(range(0, 16, 2))
    axes[1].set_xticklabels([LABELS[i] for i in range(0, 16, 2)], rotation=45, fontsize=8)
    axes[1].set_ylabel("% no grupo etário")
    axes[1].grid(alpha=0.3, axis="y")

    fig.tight_layout()
    fig.savefig(OUT / "E4_perfil_dieta_suporte.png", dpi=160)
    plt.close(fig)

    print("\nFicheiros gerados em figures/:")
    print(" - E4_testes_caracterizacao.csv")
    print(" - E4_perfil_saude_HS.png")
    print(" - E4_perfil_socioeconomico.png")
    print(" - E4_perfil_dieta_suporte.png")


if __name__ == "__main__":
    main()
