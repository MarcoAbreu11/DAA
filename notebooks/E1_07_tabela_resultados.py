# %% [markdown]
# # E1 — Tabela global de resultados
# python -m notebooks.E1_07_tabela_resultados
#   -> figures/E1_tabela_resultados.csv e figures/E1_tabela_resultados.md
#
# Recalcula TODAS as métricas a partir das previsões OOF em oof/, da mesma forma para todos
# os modelos (a tabela não copia números à mão, por isso não tem erros de transcrição).
# O score do Kaggle vem da tabela "Submissões no Kaggle" do REGISTO.md.
# Modelos sem ficheiro OOF (por exemplo, testes num só fold) não entram: estão no REGISTO.md.

# %%
import re
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.evaluate import CV, N_CLASSES

OOF = Path("oof")
OUT = Path("figures")
REF_FOLDS = None   # folds do CV comum, para confirmar que cada OOF os usou


def kaggle_scores(registo=Path("REGISTO.md")) -> dict:
    """{nome do ficheiro sem .csv: Public Score} a partir da tabela de submissões."""
    scores, inside = {}, False
    for line in registo.read_text(encoding="utf-8").splitlines():
        if line.startswith("## Submissões no Kaggle"):
            inside = True
            continue
        if inside and line.startswith("## "):
            break
        cells = [c.strip() for c in line.strip("|").split("|")]
        if inside and len(cells) >= 5 and cells[1].endswith(".csv"):
            try:
                scores[cells[1][:-4]] = float(cells[4].replace(",", ".").strip("*"))
            except ValueError:
                pass
    return scores


def describe(name: str) -> dict:
    name = re.sub(r"_seed\d+$", "", name)          # final_xgb_v2_seed0 -> final_xgb_v2
    autor = name.split("_")[0]
    if autor == "final":                           # ficheiros do train_final.py
        autor = {"lr": "E1", "svm": "E3", "mlp": "E3", "rf": "E2", "xgb": "E2", "mlp": "E3"}.get(name.split("_")[1], "?")
    versao = re.search(r"_(v\d+)$", name)
    modo = "anomalias" if "anomalias" in name else ("sem proxies" if "sem_proxies" in name else "kaggle")
    return {"autor": autor, "versao": versao.group(1) if versao else "?", "modo": modo}


def main():
    rows, kag = [], kaggle_scores()
    files = sorted(OOF.glob("*.csv"))
    if not files:
        sys.exit("Não há ficheiros em oof/")
    ref = None
    for f in files:
        d = pd.read_csv(f)
        prob = d[[f"prob_{i}" for i in range(N_CLASSES)]].to_numpy()
        y, fold = d["y_true"].to_numpy(), d["fold"].to_numpy()
        pred = prob.argmax(1)
        err = np.abs(pred - y)
        folds = [f1_score(y[fold == k], pred[fold == k], average="macro") for k in sorted(set(fold))]
        if ref is None:
            ref = fold
        rows.append({
            "modelo": f.stem, **describe(f.stem),
            "macro_f1": np.mean(folds), "desvio": np.std(folds),
            "acerta": (err == 0).mean(), "erro_le1": (err <= 1).mean(), "erro_ge3": (err >= 3).mean(),
            "folds_comuns": bool(len(fold) == len(ref) and (fold == ref).all()),
            "kaggle": kag.get(re.sub(r"_seed\d+$", "", f.stem), np.nan),
        })

    tab = (pd.DataFrame(rows)
           .sort_values(["versao", "modo", "macro_f1"], ascending=[False, True, False]))
    OUT.mkdir(exist_ok=True)
    tab.round(4).to_csv(OUT / "E1_tabela_resultados.csv", index=False)

    lines = ["# Tabela global de resultados", "",
             "Gerada por `notebooks/E1_07_tabela_resultados.py` a partir de `oof/`. "
             "Macro F1 = média ± desvio entre os 5 folds do CV comum.", ""]
    for (versao, modo), g in tab.groupby(["versao", "modo"], sort=False):
        lines += [f"## data_prep {versao} — modo {modo}", "",
                  "| # | Modelo | Autor | Macro F1 | Acerta | Erro ≤ 1 | Erro ≥ 3 | Kaggle |",
                  "|---|---|---|---|---|---|---|---|"]
        pt = lambda x, d: f"{x:.{d}f}".replace(".", ",")          # 0.4503 -> "0,4503"
        for i, r in enumerate(g.itertuples(), 1):
            k = "—" if np.isnan(r.kaggle) else pt(r.kaggle, 2)
            aviso = "" if r.folds_comuns else " ⚠ folds diferentes"
            lines.append(f"| {i} | `{r.modelo}`{aviso} | {r.autor} | {pt(r.macro_f1, 4)} ± {pt(r.desvio, 4)} | "
                         f"{pt(100 * r.acerta, 0)}% | {pt(100 * r.erro_le1, 0)}% | {pt(100 * r.erro_ge3, 1)}% | {k} |")
        lines.append("")
    (OUT / "E1_tabela_resultados.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
