"""E4 — Análise de erros sobre previsões OOF (DAA 2026/27).

Uso (na raiz do repo):  python notebooks/E4_01_analise_erros.py [nome_oof] [nome_oof_comparacao]
Só usa as previsões OOF (nunca os dados em bruto) -> sem leakage.
Distâncias são sempre entre GRUPOS etários, nunca em anos.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
A = sys.argv[1] if len(sys.argv) > 1 else "E1_lr_l2_C0.1_None_v1"
B = sys.argv[2] if len(sys.argv) > 2 else "E1_lr_sem_proxies_v1"
LIM_ANOM, LIM_SEV = 3, 4          # limiares propostos (a validar na reunião de 29/11)
LABELS = ["15-17", "18-19"] + [f"{a}-{a+4}" for a in range(20, 85, 5)] + ["85+"]


def carregar(nome):
    d = pd.read_csv(ROOT / "oof" / f"{nome}.csv")
    P = d[[f"prob_{i}" for i in range(16)]].to_numpy()
    d["pred"] = P.argmax(1)
    d["esperado"] = P @ np.arange(16)            # grupo esperado  Σ k·p(k)
    d["conf"] = P.max(1)                          # confiança da previsão
    d["dist"] = (d.pred - d.y_true).abs()         # distância ordinal entre grupos
    d["dir"] = np.sign(d.pred - d.y_true)         # +1 = perfil "mais velho"; -1 = "mais novo"
    return d


def resumo(d, nome):
    print(f"\n=== {nome}  (n={len(d)}) ===")
    print(f"Macro F1 (global OOF): {f1_score(d.y_true, d.pred, average='macro'):.4f}")
    for k in (0, 1, 2):
        print(f"  erro = {k} grupos: {np.mean(d.dist == k):.1%}")
    print(f"  erro >= {LIM_ANOM} grupos (anomalia): {np.sum(d.dist >= LIM_ANOM)} ({np.mean(d.dist >= LIM_ANOM):.1%})")
    print(f"  erro >= {LIM_SEV} grupos (severa):   {np.sum(d.dist >= LIM_SEV)} ({np.mean(d.dist >= LIM_SEV):.1%})")
    an = d[d.dist >= LIM_ANOM]
    print(f"  anomalias 'mais velho' (prev>real): {np.sum(an.dir > 0)} | 'mais novo': {np.sum(an.dir < 0)}")
    print(f"  confiança média: anomalias {an.conf.mean():.2f} vs restantes {d[d.dist < LIM_ANOM].conf.mean():.2f}")
    f1c = f1_score(d.y_true, d.pred, average=None, labels=range(16))
    print("  F1 por classe:", dict(zip(LABELS, np.round(f1c, 2))))
    return an


a, b = carregar(A), carregar(B)
an_a = resumo(a, A)
resumo(b, B)

# anomalias por classe real
tab = (a.assign(anom=a.dist >= LIM_ANOM).groupby("y_true").agg(n=("anom", "size"), anomalias=("anom", "sum")))
tab["%"] = (100 * tab.anomalias / tab.n).round(1)
tab.index = [LABELS[i] for i in tab.index]
print("\nAnomalias por grupo real (modelo A):\n", tab.to_string())

# acordo entre os dois modelos nas anomalias do A
m = a[["PID", "y_true", "pred", "dist"]].merge(b[["PID", "pred", "dist"]], on="PID", suffixes=("_A", "_B"))
anA, anB = m.dist_A >= LIM_ANOM, m.dist_B >= LIM_ANOM
print(f"\nAnomalias A: {anA.sum()} | B: {anB.sum()} | em ambos: {(anA & anB).sum()} | só em A: {(anA & ~anB).sum()}")

# lista de anomalias para a caracterização de perfil
cols = ["PID", "y_true", "pred", "dist", "dir", "esperado", "conf", "fold"]
an_a[cols].sort_values("dist", ascending=False).to_csv(OUT / "E4_anomalias_baseline.csv", index=False)

# Fig 1 — matriz de confusão normalizada por linha (recall por grupo real)
cm = confusion_matrix(a.y_true, a.pred, labels=range(16)).astype(float)
cm = cm / cm.sum(1, keepdims=True)
fig, ax = plt.subplots(figsize=(8.5, 7))
im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(16)); ax.set_xticklabels(LABELS, rotation=60, ha="right", fontsize=8)
ax.set_yticks(range(16)); ax.set_yticklabels(LABELS, fontsize=8)
ax.set_xlabel("Grupo previsto"); ax.set_ylabel("Grupo real")
ax.set_title("Matriz de confusão normalizada (OOF, LR baseline)")
for i in range(16):
    for j in range(16):
        if cm[i, j] >= 0.10:
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if cm[i, j] > 0.5 else "black")
fig.colorbar(im, ax=ax, fraction=0.046); fig.tight_layout()
fig.savefig(OUT / "E4_matriz_confusao_baseline.png", dpi=160); plt.close(fig)

# Fig 2 — distribuição do erro ordinal |previsto − real|, A vs B
def dist_pct(d):
    c = d.dist.clip(upper=5).value_counts(normalize=True).reindex(range(6), fill_value=0)
    return 100 * c.values
x = np.arange(6); w = 0.38
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(x - w/2, dist_pct(a), w, label="Com todas as variáveis")
ax.bar(x + w/2, dist_pct(b), w, label="Sem proxies da idade")
ax.set_xticks(x); ax.set_xticklabels(["0", "1", "2", "3", "4", "≥5"])
ax.set_xlabel("|grupo previsto − grupo real| (nº de grupos)"); ax.set_ylabel("% das previsões OOF")
ax.axvline(1.5 + 0.5, color="gray", ls="--", lw=0.8); ax.text(2.55, ax.get_ylim()[1]*0.9, "anomalia (≥3)", fontsize=8)
ax.legend(); ax.set_title("Distribuição do erro ordinal (OOF)"); fig.tight_layout()
fig.savefig(OUT / "E4_erro_ordinal.png", dpi=160); plt.close(fig)
print("\nGravado em figures/: E4_matriz_confusao_baseline.png, E4_erro_ordinal.png, E4_anomalias_baseline.csv")
