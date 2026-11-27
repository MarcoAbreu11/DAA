# %% [markdown]
# # E1 — Dicionário de variáveis (formato PL3)
# python -m notebooks.E1_04_dicionario  ->  dicionario/dicionario_variaveis.csv
#
# Preenche automaticamente: Bloco, Tipo, Valores, % códigos especiais, associação
# com o alvo e alertas. Cada elemento completa à mão Contexto, Relevância esperada
# e Comentários das variáveis do seu bloco (filtrar a coluna Bloco).

# %%
import re
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, spearmanr

from src.data_prep import (load_raw, load_xy, DROP_COLS, NA_CODE, SR_CODE)

OUT = Path("dicionario"); OUT.mkdir(exist_ok=True)
train, _ = load_raw()
y = train["AGE_RANGE"].astype(int)
X, _, _, _ = load_xy(verbose=False)
feats = [c for c in train.columns if c != "AGE_RANGE"]

# Variáveis IN* sem descrição no Kaggle: hipóteses tiradas dos valores (CONFIRMAR)
IN_HIPOTESES = {
    "IN2": "Duração em anos (cresce com a idade)", "IN3": "Duração em anos (cresce com a idade)",
    "IN4": "Duração em anos (cresce com a idade)",
    "IN5": "Subsistema de saúde (ADSE, SAMS, ADM…)",
    "IN8": "Dificuldade funcional (escala)", "IN9": "Dificuldade funcional (escala)",
    "IN15": "Dificuldade (bloco PC, só 55+)",
    "IN16": "Motivo da última consulta de dentista", "IN17": "Motivo para não ir ao dentista",
    "IN18": "Frequência de escovagem dos dentes",
    "IN60": "Problema de saúde ligado ao trabalho (só quem trabalha/trabalhou)",
    "IN62": "Tipo de problema de saúde ligado ao trabalho",
    "IN19": "Há quanto tempo (vacina/rastreio?)",
    "IN20": "Utiliza contraceção", "IN21": "Método contracetivo", "IN22": "Motivo para não usar contraceção",
    "IN23": "Já esteve grávida?", "IN24": "Ano da última gravidez",
    "IN25": "Duração relacionada com gravidez/amamentação", "IN26": "Duração relacionada com gravidez/amamentação",
    "IN27": "Fumou durante a gravidez",
    "IN68": "Frequência de consumo alimentar", "IN69": "Frequência de consumo alimentar",
    "IN70": "Frequência de consumo alimentar", "IN71": "Frequência de consumo alimentar",
    "IN43": "Estatuto tabágico", "IN44": "Tipo de tabaco", "IN45": "Idade no historial tabágico (cresce com a idade)",
    "IN47": "Idade em que começou a fumar", "IN49": "Local de exposição ao fumo",
    "IN50": "Escala de concordância (atitudes)", "IN51": "Escala de concordância (atitudes)",
    "IN52": "Escala de concordância (atitudes)", "IN53": "Escala de concordância (atitudes)",
    "IN54": "Escala de concordância (atitudes)",
    "IN11": "Mobilidade (inclui cadeira de rodas)", "IN14": "Motivo (doença, doença profissional…)",
    "IN55": "Quantidade (valores até 7000)", "IN56": "Quantidade", "IN57": "Quantidade", "IN59": "Quantidade (até 8000)",
}
PROXIES = {"IN24", "IN4", "IN45", "IN47", "MAINSTAT", "MARSTALEGAL", "HH_ACT"}


FAMILIAS = {"HS", "CD", "AC", "AW", "PL", "PC", "HA", "PN", "MH", "HO", "AM", "MD", "PA",
            "NT", "UN", "BM", "PE", "DH", "SK", "AL", "SS", "IC"}


def bloco(c, prev):
    """Família do questionário. Tudo antes de HS é demografia/trabalho; as IN* herdam o
    bloco da variável anterior; IN43–IN44 abrem o bloco do tabaco (SK)."""
    if c in ("IN43", "IN44"):
        return "SK"
    if c.startswith("IN"):
        return prev
    p = re.match(r"[A-Z]+", c).group(0)
    return p if p in FAMILIAS else "DEMO"


def so_55_mais(c):
    m = train[c].eq(NA_CODE).groupby(y).mean()
    return (m[:9] > 0.99).all() and (m[9:] < 0.01).all()


rows, prev = [], "DEMO"
for c in feats:
    b = bloco(c, prev); prev = b
    s = train[c]
    vals = s[~s.isin([NA_CODE, SR_CODE]) & s.notna()]
    num = c in X.columns and pd.api.types.is_numeric_dtype(X[c])
    if c in X.columns and num:
        assoc = f"Spearman {spearmanr(X[c], y, nan_policy='omit').statistic:.2f}"
        valores = f"{X[c].min():g} – {X[c].max():g}"
    else:
        ct = pd.crosstab(s.fillna("NaN"), y)
        assoc = ""
        if ct.shape[0] > 1:
            chi2 = chi2_contingency(ct)[0]
            assoc = f"Cramér V {np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1))):.2f}"
        valores = " | ".join(vals.value_counts().index[:4].astype(str))

    alertas = []
    if c in DROP_COLS: alertas.append("RETIRADA (id/constante/redundante)")
    if c not in X.columns and c not in DROP_COLS: alertas.append("RETIRADA (quase constante)")
    if c in PROXIES: alertas.append("SUBSTITUI A IDADE")
    if so_55_mais(c): alertas.append("SÓ RESPONDIDA POR 55+ ('Não aplicável' revela a idade)")
    if s.isin(["NR"]).any(): alertas.append("tem código 'NR' (tratar como Sem resposta na v2)")

    rows.append({
        "Variável": c, "Bloco": b,
        "Tipo": "Numérica" if num else ("Binária" if vals.nunique() <= 2 else "Categórica"),
        "Valores": valores,
        "% Não aplicável": round(s.eq(NA_CODE).mean() * 100, 1),
        "% Sem resposta": round((s.eq(SR_CODE) | s.isna()).mean() * 100, 1),
        "Associação com alvo": assoc,
        "Contexto": IN_HIPOTESES.get(c, "") + (" [CONFIRMAR]" if c in IN_HIPOTESES else ""),
        "Relevância esperada": "", "Comentários": "; ".join(alertas),
    })

dic = pd.DataFrame(rows)
dic.to_csv(OUT / "dicionario_variaveis.csv", index=False, encoding="utf-8-sig")
print(dic.groupby("Bloco").size().to_string())
print(f"\n{len(dic)} variáveis -> {OUT / 'dicionario_variaveis.csv'}")
print("\nIN* do E1:\n", dic[dic.Variável.str.startswith("IN")][["Variável", "Bloco", "Tipo", "Associação com alvo", "Contexto"]].to_string(index=False))
