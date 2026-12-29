"""E2: figuras das secções 5.1 e 5.4 do relatório.

Uso (a partir da raiz do repositório): python -m notebooks.E2_09_figuras_relatorio
"""
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from src.data_prep import load_xy, build_preprocessor
from src.evaluate import ROOT

IDADES = ["15–17", "18–19", "20–24", "25–29", "30–34", "35–39", "40–44", "45–49",
          "50–54", "55–59", "60–64", "65–69", "70–74", "75–79", "80–84", "85+"]
PERGUNTAS = {"PC1C_NA": "Foi-lhe feita a pergunta PC1C?\n(só feita a partir dos 55 anos)",
             "MAINSTAT_Reformado": "É reformado?", "MAINSTAT_Aluno": "É estudante?"}


def figura_arvore():
    """Os dois primeiros níveis da árvore podada (E2_04), em linguagem corrente."""
    X, y, _, _ = load_xy(verbose=False)
    pre = build_preprocessor(X, scale=False).fit(X)
    t = DecisionTreeClassifier(ccp_alpha=0.000428, random_state=42).fit(pre.transform(X), y).tree_
    nomes = [n.split("__", 1)[1].split(",")[0] for n in pre.get_feature_names_out()]

    fig, ax = plt.subplots(figsize=(7, 2.7))
    ax.axis("off")
    ax.set(xlim=(0, 8), ylim=(-0.4, 2.35))

    def caixa(no, x, altura, pergunta):
        texto = f"{t.n_node_samples[no] / t.n_node_samples[0]:.1%}".replace(".", ",") + " das pessoas"
        if pergunta:
            nome = nomes[t.feature[no]]
            texto = PERGUNTAS[next(k for k in PERGUNTAS if nome.startswith(k))]
        else:
            texto += f"\nmais frequente: {IDADES[t.value[no][0].argmax()]}"
        ax.text(x, altura, texto, ha="center", va="center", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.45", fc="#e8eef6" if pergunta else "white", ec="#1f4e79"))

    def ramo(x0, y0, x1, y1, texto):
        ax.annotate("", (x1, y1 + 0.24), (x0, y0 - (0.26 if y0 > 2 else 0.17)), arrowprops=dict(arrowstyle="->", color="#555555"))
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 0.07, texto, ha="center", fontsize=8,
                bbox=dict(fc="white", ec="none", pad=1))

    # ramo esquerdo do sklearn = valor 0. Na raiz, PC1C_NA = 0 quer dizer "respondeu".
    esq, dir_ = t.children_left[0], t.children_right[0]
    caixa(0, 4, 2.05, True)
    for no, x, rotulo in ((esq, 2, "sim"), (dir_, 6, "não")):
        ramo(4, 2.05, x, 1.05, rotulo)
        caixa(no, x, 1.05, True)
        for filho, xf, r in ((t.children_left[no], x - 1, "não"), (t.children_right[no], x + 1, "sim")):
            ramo(x, 1.05, xf, 0, r)
            caixa(filho, xf, 0, False)
    fig.savefig(ROOT / "figures" / "E2_dt_relatorio.png", dpi=220, bbox_inches="tight")


def figura_classes():
    """F1 por grupo etário dos três modelos finais (E2_08)."""
    f1 = pd.read_csv(ROOT / "tuning" / "E2_f1_classes_v2.csv", index_col=0)
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(7, 2.2))
    f1.plot(ax=ax, marker="o", markersize=3.5, linewidth=1.4, ylabel="F1", xlabel="Grupo etário (anos)",
            color=["#9aa0a6", "#d1782e", "#1f4e79"])
    ax.set_xticks(range(16), IDADES, fontsize=6.5)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1], ["0", "0,2", "0,4", "0,6", "0,8", "1"])
    ax.set_ylim(0, 1)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.6)
    ax.legend(frameon=False, ncol=3, loc="upper right")
    fig.savefig(ROOT / "figures" / "E2_f1_classes_relatorio.png", dpi=220, bbox_inches="tight")


if __name__ == "__main__":
    figura_arvore()
    figura_classes()
