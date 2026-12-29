"""Sensibilidade das anomalias às variáveis que ainda dependem da idade (E3, para a Secção 9).

Execução (a partir da raiz do repositório, com as versões do requirements.txt):
    python -m notebooks.E3_07_sensibilidade_anomalias

Para treinar os dois modelos ao mesmo tempo, em dois terminais (e no fim correr sem argumentos):
    python -m notebooks.E3_07_sensibilidade_anomalias xgb
    python -m notebooks.E3_07_sensibilidade_anomalias lr_l1

Porquê: no modo "anomalias" ficaram variáveis ligadas à idade:
- PA1, PA5, PA6 e PA7: rastreios e vacinas recomendados a partir de certas idades;
- HA2, HA3, PC2 e PC3: perguntas de seguimento da HA1 e da PC1, sem respostas abaixo dos 55 anos.

Método: retira-se cada grupo (e os dois juntos) e repete-se o CV comum (5 folds, seed 42) com as
configurações finais: XGBoost (710 árvores, seed 0) e LR L1 (C=0,3). A base usa as mesmas
configurações, para só mudarem as variáveis. As previsões ficam em oof/sens_anomalias/ e são
reaproveitadas; para treinar de novo, apagar essa pasta.

Também compara cada anomalia com os casos normais do mesmo grupo etário (perfil ajustado à idade).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import f1_score

from src.data_prep import SR_CODE, load_raw, load_xy
from src.evaluate import CV
from src.features import add_features
from src.train_final import CANDIDATOS

ROOT = Path(__file__).resolve().parents[1]
OOF = ROOT / "oof" / "sens_anomalias"
PA = ("PA1", "PA5", "PA6", "PA7")
SEGUIMENTO = ("HA2", "HA3", "PC2", "PC3")
VARIANTES = {"base": (), "sem_PA": PA, "sem_HA_PC": SEGUIMENTO, "sem_ambos": PA + SEGUIMENTO}
SEEDS = {"xgb": 0, "lr_l1": 42}
FE = ["FE_N_DOENCAS", "FE_PL_SCORE", "FE_PHQ8"]


def prever(modelo, X, y, tr, va):
    m = CANDIDATOS[modelo][0](X, SEEDS[modelo])
    if modelo == "xgb":
        m.set_params(clf__n_jobs=4)
    return va, m.fit(X.iloc[tr], y[tr]).predict(X.iloc[va])


def main():
    X, y, _, pid = load_xy(modo="anomalias")
    y = np.asarray(y)
    OOF.mkdir(parents=True, exist_ok=True)
    folds = list(CV.split(X, y))

    Xs = {v: X.drop(columns=[c for c in X.columns if c.split("_")[0] in f])
          for v, f in VARIANTES.items()}
    for v in Xs:
        print(v, "sem", sorted(set(X.columns) - set(Xs[v].columns)))
    pred = {}
    for modelo, n_jobs in (("xgb", 4), ("lr_l1", 10)):
        if sys.argv[1:] and modelo not in sys.argv[1:]:
            continue
        falta = [v for v in Xs if not (OOF / f"{modelo}_{v}.csv").exists()]
        r = Parallel(n_jobs=n_jobs, verbose=5)(
            delayed(prever)(modelo, Xs[v], y, tr, va) for v in falta for tr, va in folds)
        for i, v in enumerate(falta):
            p = np.zeros(len(y), dtype=int)
            for va, pv in r[5 * i:5 * i + 5]:
                p[va] = pv
            pd.DataFrame({"PID": pid, "y_true": y, "pred": p}).to_csv(OOF / f"{modelo}_{v}.csv", index=False)
        for v in Xs:
            pred[modelo, v] = pd.read_csv(OOF / f"{modelo}_{v}.csv")["pred"].to_numpy()

    if sys.argv[1:]:
        return

    linhas = []
    for v in Xs:
        ex, el = pred["xgb", v] - y, pred["lr_l1", v] - y
        ax, al = abs(ex) >= 3, abs(el) >= 3
        base = abs(pred["xgb", "base"] - y) >= 3
        linhas.append({
            "variante": v, "colunas": Xs[v].shape[1],
            "f1_xgb": np.mean([f1_score(y[va], pred["xgb", v][va], average="macro") for _, va in folds]),
            "f1_lr": np.mean([f1_score(y[va], pred["lr_l1", v][va], average="macro") for _, va in folds]),
            "xgb_3": ax.sum(), "xgb_4": (abs(ex) >= 4).sum(), "mais_velho": (ex >= 3).sum(),
            "mais_novo": (ex <= -3).sum(), "lr_3": al.sum(), "acordo": (ax & al).sum(),
            "xgb_menos55": ax[y < 9].sum(), "xgb_55mais": ax[y >= 9].sum(),
            "comuns_base": (ax & base).sum()})
    t = pd.DataFrame(linhas)
    t.to_csv(ROOT / "tuning" / "E3_sens_anomalias_v2.csv", index=False)
    print(t.round(4).T.to_string(header=False))

    # Perfil ajustado à idade: diferença para a média dos casos normais do mesmo grupo etário
    raw, _ = load_raw(ROOT / "data")
    d = add_features(X.copy(), grupos=("doencas", "limitacoes", "phq8"))[FE].reset_index(drop=True)
    d["n_sr"] = (raw == SR_CODE).sum(axis=1).to_numpy()
    # "relatorio": previsões do E1 usadas nas Tabelas 9.1 e 9.2 (917 anomalias)
    oof = pd.read_csv(ROOT / "oof" / "final_xgb_anomalias_v2_seed0.csv")
    pred["xgb", "relatorio"] = oof[[f"prob_{k}" for k in range(16)]].to_numpy().argmax(axis=1)
    saida = []
    for v in ("relatorio", "base", "sem_ambos"):
        e = pred["xgb", v] - y
        normais = d[abs(e) <= 2].groupby(y[abs(e) <= 2]).mean()
        aj = d - normais.loc[y].to_numpy()
        for nome, m in (("mais novo", e <= -3), ("mais velho", e >= 3)):
            for c in FE + ["n_sr"]:
                s = aj.loc[m, c].dropna()
                saida.append({"variante": v, "grupo": nome, "variável": c, "n": len(s),
                              "média": d.loc[m, c].mean(), "diferença": s.mean(),
                              "erro_padrão": s.std() / np.sqrt(len(s))})
    a = pd.DataFrame(saida)
    a.to_csv(ROOT / "tuning" / "E3_perfil_anomalias_ajustado_v2.csv", index=False)
    print(a.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
