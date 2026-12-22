# %% [markdown]
# # E3 — Figura do relatório: F1 por classe do MLP, com e sem pesos de classe
# Correr a partir da raiz, depois do E3_11:  .venv/bin/python -m notebooks.E3_12_figura_pesos

# %%
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

TINTA, TINTA2, GRELHA = "#191919", "#666666", "#e4e4e4"
SEM, COM = "#f47230", "#257de0"
GRUPOS = ["15–17", "18–19", "20–24", "25–29", "30–34", "35–39", "40–44", "45–49", "50–54",
          "55–59", "60–64", "65–69", "70–74", "75–79", "80–84", "85+"]


def main():
    d = pd.read_csv("tuning/E3_pesos_v2.csv")
    m = d[d.modelo == "MLP"].groupby("pesos")[[f"f1_classe{c}" for c in range(16)]].mean()
    com, sem = m.loc["balanced"].to_numpy(), m.loc["não"].to_numpy()

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 8, "text.color": TINTA})
    fig, ax = plt.subplots(figsize=(6.9, 2.35), dpi=220)
    x = range(16)
    ax.vlines(x, sem, com, color="#bdbdbd", lw=1.5, zorder=1)
    ax.scatter(x, sem, s=36, marker="s", color=SEM, edgecolor="white", lw=0.8, zorder=2, label="Sem pesos")
    ax.scatter(x, com, s=42, color=COM, edgecolor="white", lw=0.8, zorder=3, label="Com pesos (balanced)")
    for v, dy in ((sem[1], 0), (com[1], 0)):
        ax.annotate(f"{v:.2f}".replace(".", ","), (1, v), xytext=(7, dy), textcoords="offset points",
                    va="center", color=TINTA, fontsize=8)
    ax.set_xticks(list(x), GRUPOS, fontsize=7)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8], ["0", "0,2", "0,4", "0,6", "0,8"])
    ax.set_ylim(0, 0.9)
    ax.set_xlabel("Grupo etário (anos)", color=TINTA2)
    ax.set_ylabel("F1 da classe", color=TINTA2)
    ax.tick_params(length=0, colors=TINTA2)
    ax.grid(axis="y", color=GRELHA, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#bdbdbd")
    ax.legend(frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1, 0.98), borderaxespad=0,
              handletextpad=0.3)
    fig.tight_layout(pad=0.4)
    fig.savefig("figures/E3_mlp_pesos_por_classe_v2.png")


if __name__ == "__main__":
    main()
