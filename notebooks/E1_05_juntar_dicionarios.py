# %% [markdown]
# # E1 — Juntar os dicionários dos 4 elementos
# python -m notebooks.E1_05_juntar_dicionarios  ->  dicionario/dicionario_final.csv
#
# Regras para variáveis que aparecem em mais de um ficheiro:
#   1. Fica a versão do dono do bloco (OWNER abaixo). Ex.: tabaco (IN43–IN49) -> E2.
#   2. Se outro elemento tiver comentários diferentes, são acrescentados como "[E#] ...".
# Ordem final = ordem das colunas no dataset. Verifica que as 236 variáveis estão todas lá.

# %%
import re
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))

import pandas as pd

DIC = Path("dicionario")
FILES = {
    "E1": "E1_dicionario.csv",
    "E2": "E2_dicionario_CD_BM_PE_SK.csv",
    "E3": "E3_dicionario_AL_AM_AC_AW_HO_MD_NT_PA_UN.csv",
    "E4": "E4_dicionario_HS_PL_PC_HA_PN_MH_SS_IC_DH.csv",
}
# Dono das variáveis partilhadas
OWNER = {
    # IN29–IN42: entre PE9 e DH1; o E2 mostrou que IN29 = n.º de refeições (0–3) e que
    # IN30–IN42 só são perguntadas se IN29 >= 1 -> hábitos alimentares (versão do E2).
    **{f"IN{i}": "E2" for i in range(29, 43)},
    **{v: "E2" for v in ["IN43", "IN44", "IN45", "IN47", "IN49"] + [f"IN46{i}" for i in range(1, 8)]},
    "IN71": "E4",
}
COLS = ["Variável", "Bloco", "Responsável", "Tipo", "Valores", "% Não aplicável", "% Sem resposta",
        "Associação com alvo", "Contexto", "Relevância esperada", "Mapa ordinal proposto", "Comentários"]


def load(autor, fname):
    d = pd.read_csv(DIC / fname, encoding="utf-8-sig", dtype=str)
    d = d.rename(columns={"Mapa ordinal proposto (v2)": "Mapa ordinal proposto"})
    if "Mapa ordinal proposto" not in d:        # E1: o mapa ordinal está dentro dos Comentários
        com = d["Comentários"].fillna("")
        pat = r"Ordinal[^;]*?=\d+(?=\.\s|;|$)"           # até ao último "=n" antes de ". ", ";" ou fim
        d["Mapa ordinal proposto"] = com.str.extract(f"({pat})", expand=False)
        d["Comentários"] = com.str.replace(pat + r"(\.\s|;\s?)?", "", regex=True).str.strip(" ;.")
    d["Responsável"] = autor
    d["Relevância esperada"] = d["Relevância esperada"].str.strip().str.lower()
    return d[COLS]


parts = {k: load(k, f) for k, f in FILES.items()}
allv = pd.concat(parts.values(), ignore_index=True)

rows = []
for var, g in allv.groupby("Variável", sort=False):
    if len(g) == 1:
        rows.append(g.iloc[0]); continue
    owner = OWNER.get(var)
    assert owner in set(g["Responsável"]), f"{var}: dono {owner} não tem a variável"
    main = g[g["Responsável"] == owner].iloc[0].copy()
    extra = [f"[{r['Responsável']}] {r['Comentários']}" for _, r in g.iterrows()
             if r["Responsável"] != owner and isinstance(r["Comentários"], str)
             and r["Comentários"].strip() and r["Comentários"] != main["Comentários"]]
    if extra:
        main["Comentários"] = "; ".join([c for c in [main["Comentários"]] if isinstance(c, str)] + extra)
    main["Responsável"] = f"{owner} (também em {', '.join(sorted(set(g['Responsável']) - {owner}))})"
    rows.append(main)

final = pd.DataFrame(rows)
ordem = pd.read_csv(DIC / "dicionario_variaveis.csv", encoding="utf-8-sig")["Variável"].tolist()
final = final.set_index("Variável").reindex(ordem).reset_index()

# Verificações
assert len(final) == 236 and final["Variável"].is_unique
falta = final[final["Contexto"].isna()]["Variável"].tolist()
assert not falta, f"Sem contexto: {falta}"

final.to_csv(DIC / "dicionario_final.csv", index=False, encoding="utf-8-sig")
print(f"{len(final)} variáveis -> {DIC / 'dicionario_final.csv'}")
print("Por responsável:", final["Responsável"].str[:2].value_counts().to_dict())
print("Relevância:", final["Relevância esperada"].value_counts().to_dict())
print("Com mapa ordinal:", final["Mapa ordinal proposto"].notna().sum())
print("Partilhadas:", (final["Responsável"].str.len() > 2).sum())
