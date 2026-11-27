# %% [markdown]
# # E1 — Análise exploratória global (para o checkpoint)
# python -m notebooks.E1_02_eda   -> gráficos em figures/ e tabelas no terminal

# %%
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, spearmanr

from src.data_prep import load_raw, load_xy, split_columns, NA_CODE, SR_CODE

FIG = Path("figures"); FIG.mkdir(exist_ok=True)
LABELS = ["15-17", "18-19"] + [f"{a}-{a+4}" for a in range(20, 85, 5)] + ["85+"]

train, test = load_raw()
X, y, X_test, pid = load_xy()

# %% 1. Distribuição do alvo
cnt = np.bincount(y)
fig, ax = plt.subplots(figsize=(10, 4))
ax.bar(LABELS, cnt, color="#4C72B0")
ax.set(title="Distribuição do grupo etário (treino)", xlabel="AGE_RANGE", ylabel="n")
plt.xticks(rotation=45); plt.tight_layout(); plt.savefig(FIG / "E1_alvo.png", dpi=150); plt.close()
print("Alvo: min", cnt.min(), "(classe", cnt.argmin(), ") | max", cnt.max(), "(classe", cnt.argmax(), ")")

# %% 2. Códigos especiais por variável
feats = train.drop(columns=["AGE_RANGE"])
esp = pd.DataFrame({"nao_aplicavel": feats.eq(NA_CODE).mean(),
                    "sem_resposta": feats.eq(SR_CODE).mean(),
                    "nan": feats.isna().mean()}).sort_values("nao_aplicavel", ascending=False)
esp.to_csv(FIG / "E1_codigos_especiais.csv")
print("\nVariáveis com mais 'Não aplicável':\n", esp.head(10).round(2))
print("\nVariáveis com mais 'Sem resposta':\n", esp.sort_values("sem_resposta", ascending=False).head(5).round(3))

# %% 3. Numéricas: outliers (IQR, só assinalar) e correlação de Spearman com o alvo
num, cat = split_columns(X)
num = [c for c in num if not c.endswith("_NA")]
rows = []
for c in num:
    s = X[c].dropna()
    q1, q3 = s.quantile([.25, .75]); iqr = q3 - q1
    out = ((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).mean()
    rho = spearmanr(X[c], y, nan_policy="omit").statistic
    rows.append({"var": c, "n_validos": len(s), "min": s.min(), "max": s.max(),
                 "outliers_iqr": round(out, 3), "spearman_alvo": round(rho, 3)})
num_tab = pd.DataFrame(rows).sort_values("spearman_alvo", key=abs, ascending=False)
num_tab.to_csv(FIG / "E1_numericas.csv", index=False)
print("\nNuméricas (ordenadas por |Spearman| com o alvo):\n", num_tab.to_string(index=False))

# %% 4. Categóricas: qui-quadrado + V de Cramér face ao alvo
rows = []
for c in cat:
    ct = pd.crosstab(X[c].fillna("NaN"), y)
    if ct.shape[0] < 2:
        continue
    chi2, p, _, _ = chi2_contingency(ct)
    v = np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))
    rows.append({"var": c, "n_cat": ct.shape[0], "chi2_p": p, "cramer_v": round(v, 3)})
cat_tab = pd.DataFrame(rows).sort_values("cramer_v", ascending=False)
cat_tab.to_csv(FIG / "E1_categoricas.csv", index=False)
print("\nTop 15 categóricas por V de Cramér:\n", cat_tab.head(15).to_string(index=False))

# %% 5. Boxplots das numéricas-chave por grupo etário (+ IMC)
X_plot = X.assign(IMC=X["BM2"] / (X["BM1"] / 100) ** 2, AGE=y)
for c in ["BM1", "BM2", "IMC", "PE9", "IN47", "IN24"]:
    fig, ax = plt.subplots(figsize=(10, 4))
    data = [X_plot.loc[X_plot.AGE == k, c].dropna() for k in range(16)]
    ax.boxplot(data, tick_labels=LABELS, showfliers=False)
    ax.set(title=f"{c} por grupo etário", xlabel="AGE_RANGE")
    plt.xticks(rotation=45); plt.tight_layout(); plt.savefig(FIG / f"E1_box_{c}.png", dpi=150); plt.close()

# %% 6. Correlações fortes entre numéricas (redundância)
corr = X[num].corr(method="spearman").abs()
pairs = (corr.where(np.triu(np.ones(corr.shape, bool), 1)).stack()
         .sort_values(ascending=False))
print("\nPares de numéricas com |rho| > 0.8:\n", pairs[pairs > 0.8].round(3))

# %% 7. Treino vs teste: mesmas distribuições?
print("\nRegiões treino vs teste (proporções):")
print(pd.concat([train["NUTS2_AG"].value_counts(normalize=True).rename("treino"),
                 test["NUTS2_AG"].value_counts(normalize=True).rename("teste")], axis=1).round(3))
print(f"\nGráficos e tabelas em {FIG.resolve()}")
