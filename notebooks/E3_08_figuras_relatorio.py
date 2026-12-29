"""Figuras 8.1, 8.4, 8.5 e 8.9 do relatório, corrigidas (E3).

Execução (a partir da raiz do repositório):
    python -m notebooks.E3_08_figuras_relatorio

8.1: igual à da E4_02_caracterizacao.py, mas a HS1 inclui também "Muito mau" (396 pessoas), que lá
ficava de fora e fazia a curva descer depois dos 80 anos. "Sem resposta" sai do denominador.
8.4, 8.5 e 8.9: os mesmos valores de figures/E4_*_top20.csv, com os nomes e os eixos legíveis.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.data_prep import NA_CODE, SR_CODE, load_raw

ROOT = Path(__file__).resolve().parents[1]
IDADES = ["15–17", "18–19"] + [f"{a}–{a + 4}" for a in range(20, 85, 5)] + ["85+"]
PAINEIS = [
    ("HS1", ["Razoável", "Mau", "Muito mau"], "Saúde razoável, má ou muito má (HS1)", "#C44E52"),
    ("HS2", ["Sim"], "Problema de saúde prolongado (HS2)", "#4C72B0"),
    ("HS3", ["Limitado mas não severamente", "Severamente limitado"],
     "Alguma limitação nas atividades (HS3)", "#55A868"),
]

treino, _ = load_raw(ROOT / "data")
y = treino["AGE_RANGE"].astype(int)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), sharey=True)
for ax, (var, valores, titulo, cor) in zip(axes, PAINEIS):
    ok = treino[var].notna() & ~treino[var].isin([NA_CODE, SR_CODE])
    pct = treino.loc[ok, var].isin(valores).groupby(y[ok]).mean() * 100
    print(var, pct.round(1).tolist())
    ax.plot(range(16), pct, marker="o", color=cor)
    ax.set_title(titulo, fontsize=13)
    ax.set_xticks(range(0, 16, 2), IDADES[::2], rotation=45)
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.3)
axes[0].set_ylabel("% do grupo etário")
fig.tight_layout()
fig.savefig(ROOT / "figures" / "E3_saude_HS_relatorio.png", dpi=160)

for ficheiro, eixo, cor in [
    ("mdi", "Importância média (MDI)", "#2b6cb0"),
    ("perm", "Queda média do Macro F1", "#c05621"),
    ("shap_global", "Impacto médio absoluto (|SHAP|, média das 16 classes)", "#2e8b57"),
]:
    valores = pd.read_csv(ROOT / "figures" / f"E4_{ficheiro}_top20.csv", index_col=0).iloc[:, 0]
    valores.index = [n if len(n) <= 42 else n[:40] + "…" for n in valores.index]
    fig, ax = plt.subplots(figsize=(9, 5.6))
    valores.sort_values().plot.barh(ax=ax, color=cor, width=0.7)
    ax.set_xlabel(eixo)
    ax.set_ylabel("")
    ax.xaxis.set_major_locator(plt.MaxNLocator(5))
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / f"E3_{ficheiro}_relatorio.png", dpi=160)
    plt.close(fig)
