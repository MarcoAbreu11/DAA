"""E2: figuras 7.1, 8.2, 8.3 e 8.6 do relatório, refeitas na revisão final para serem legíveis.

Uso (a partir da raiz do repositório): python -m notebooks.E2_10_figuras_revisao
"""
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import partial_dependence
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline

from src.data_prep import build_preprocessor, load_xy
from src.evaluate import ROOT
from src.suavizacao import suavizar

warnings.filterwarnings("ignore")
IDADES = ["15–17", "18–19", "20–24", "25–29", "30–34", "35–39", "40–44", "45–49",
          "50–54", "55–59", "60–64", "65–69", "70–74", "75–79", "80–84", "85+"]
AZUL, LARANJA, CINZA = "#1f4e79", "#d1782e", "#9aa0a6"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})


def gravar(fig, nome):
    fig.savefig(ROOT / "figures" / nome, dpi=220, bbox_inches="tight")
    plt.close(fig)


def idades(ax):
    ax.set_xticks(range(16), IDADES, rotation=45, ha="right", rotation_mode="anchor", fontsize=6.5)


def modelo_final(y):
    """Figura 7.1: matriz de confusão e F1 por grupo do modelo final no teste final (seed 99)."""
    o = {m: np.load(ROOT / "oof" / "seed99" / f"{m}.npy") for m in ("MLP", "MLP_ordinal", "XGB", "RF")}
    final = suavizar(0.3 * o["MLP_ordinal"] + 0.4 * o["XGB"] + 0.3 * o["RF"]).argmax(1)
    antes = (o["MLP"] + o["XGB"]).argmax(1)
    m = confusion_matrix(y, final, normalize="true") * 100
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3), gridspec_kw={"width_ratios": [1, 1.15]})
    ax[0].imshow(m, cmap="Blues", vmin=0, vmax=90)
    for i in range(16):
        for j in range(16):
            if m[i, j] >= 5:
                ax[0].text(j, i, f"{m[i, j]:.0f}", ha="center", va="center", fontsize=5.2,
                           color="white" if m[i, j] > 45 else "#222222")
    idades(ax[0])
    ax[0].set_yticks(range(16), IDADES, fontsize=6.5)
    ax[0].set(xlabel="Grupo previsto", ylabel="Grupo real")
    ax[0].set_title("% de cada grupo real", fontsize=8)
    f = {n: f1_score(y, p, average=None) for n, p in (("MLP + XGBoost", antes), ("Modelo final", final))}
    ax[1].plot(f["MLP + XGBoost"], "o-", ms=3, lw=1.2, color=CINZA, label="MLP + XGBoost")
    ax[1].plot(f["Modelo final"], "o-", ms=3, lw=1.4, color=AZUL, label="Modelo final")
    idades(ax[1])
    ax[1].set_ylim(0, 1)
    ax[1].set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1], ["0", "0,2", "0,4", "0,6", "0,8", "1"])
    ax[1].grid(axis="y", color="#e5e5e5", lw=0.6)
    ax[1].set_title("F1 por grupo etário", fontsize=8)
    ax[1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    gravar(fig, "E2_modelo_final_relatorio.png")
    print("F1 final ", np.round(f["Modelo final"], 2))
    print("F1 antes ", np.round(f["MLP + XGBoost"], 2))
    print("diagonal ", m.diagonal().round(0))


def habitos(t, y):
    """Figura 8.2: DH1, DH5 e rede de apoio (SS1)."""
    pct = lambda c, v: t[c].isin(v).groupby(y).mean() * 100
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.1))
    diario = ["Uma vez ou mais por dia"]
    ax[0].plot(pct("DH1", diario), "o-", ms=3, lw=1.3, color=AZUL, label="DH1 (consumo diário)")
    ax[0].plot(pct("DH5", diario), "o-", ms=3, lw=1.3, color=LARANJA, label="DH5 (consumo diário)")
    ax[0].legend(frameon=False, fontsize=7, loc="center right")
    ax[0].set_title("Hábitos alimentares", fontsize=8)
    ax[1].bar(range(16), pct("SS1", ["Nenhuma", "1 ou 2"]), color=AZUL, width=0.75)
    ax[1].set_title("Duas ou menos pessoas próximas (SS1)", fontsize=8)
    for a in ax:
        idades(a)
        a.set_ylabel("% do grupo etário")
    fig.tight_layout()
    gravar(fig, "E2_habitos_relatorio.png")


def trabalho(t, y):
    """Figura 8.3: condição perante o trabalho e escolaridade."""
    def empilhar(ax, coluna, grupos, titulo):
        base = np.zeros(16)
        for nome, (prefixos, cor) in grupos.items():
            v = t[coluna].str.startswith(tuple(prefixos)).groupby(y).mean().to_numpy() * 100
            ax.bar(range(16), v, bottom=base, width=0.85, color=cor, label=nome)
            base += v
        ax.bar(range(16), 100 - base, bottom=base, width=0.85, color="#dddddd", label="Outra / sem resposta")
        idades(ax)
        ax.set_ylim(0, 100)
        ax.set_ylabel("% do grupo etário")
        ax.set_title(titulo, fontsize=8)
        ax.legend(frameon=False, fontsize=6.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.27),
                  columnspacing=1, handlelength=1)

    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
    empilhar(ax[0], "MAINSTAT", {"Estudante": (["Aluno"], "#8fb7dd"), "Empregado": (["Tem um emprego"], AZUL),
             "Desempregado": (["Desempregado"], LARANJA), "Reformado": (["Reformado"], "#5b8c5a"),
             "Doméstico": (["Ocupa-se"], "#c9b458")}, "Condição perante o trabalho (MAINSTAT)")
    empilhar(ax[1], "HATLEVEL", {"Nenhum": (["Nenhum"], LARANJA), "1.º/2.º ciclo": (["Básico 1"], "#e8c39e"),
             "3.º ciclo": (["Básico 3"], "#8fb7dd"), "Secundário": (["Secund", "Pós", "C.T."], "#4a7fb0"),
             "Superior": (["Bach", "Lic", "Dout"], AZUL)}, "Escolaridade (HATLEVEL)")
    fig.tight_layout()
    gravar(fig, "E2_trabalho_relatorio.png")


def pdp():
    """Figura 8.6: PDP com a mesma Random Forest e a mesma divisão do E4_03."""
    X, y, _, _ = load_xy(modo="anomalias", verbose=False)
    tr, va = next(StratifiedShuffleSplit(1, test_size=0.2, random_state=42).split(X, y))
    rf = Pipeline([("pre", build_preprocessor(X, scale=False)), ("clf", RandomForestClassifier(
        200, max_features=0.2, class_weight="balanced", random_state=42, n_jobs=-1))]).fit(X.iloc[tr], y[tr])
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 1.8), sharey=True)
    for ax, c in zip(axes, ["HH_INACT", "HATLEVEL", "HHNBPERS_0_13_COD", "PA7_NAC"]):
        r = partial_dependence(rf, X.iloc[va].assign(**{c: X.iloc[va][c].astype(float)}), [c], grid_resolution=20,
                               response_method="predict_proba")
        ax.plot(r["grid_values"][0], r["average"][10] * 100, "o-", ms=3, lw=1.3, color=AZUL)
        ax.set_title(c, fontsize=7.5)
        ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    axes[0].set_ylabel("Prob. de 60–64 anos (%)")
    axes[0].set_ylim(0)
    fig.tight_layout()
    gravar(fig, "E2_pdp_relatorio.png")


if __name__ == "__main__":
    t = pd.read_csv(ROOT / "data" / "train.csv", low_memory=False)
    y = t["AGE_RANGE"].to_numpy()
    modelo_final(y)
    habitos(t, y)
    trabalho(t, y)
    pdp()
