# %% [markdown]
# # E3 — Usar a ordem das classes: suavização e MLP ordinal (v2)
# Correr a partir da raiz:  .venv/bin/python -m notebooks.E3_15_ordem_das_classes
# Não treina nada: usa as OOF gravadas. O MLP ordinal está em src/mlp.py e a suavização em
# src/suavizacao.py.
#
# - Suavização: soma-se a cada grupo 30% da probabilidade dos dois grupos vizinhos antes do argmax.
# - MLP ordinal: 15 perguntas "a classe é maior do que k?", com os parâmetros do MLP atual.
#
# A procura foi feita nas divisões 42 e 7 (todas as variantes em tuning/E3_variantes_ordem_v2.csv).
# Os candidatos foram fixados antes de treinar nas divisões 2026 e 11, só usadas para confirmar.
# Regra: Δ > 0 e ≥ 4/5 folds nas duas divisões novas, face a MLP + XGB com pesos iguais.
#
# Havia um 5.º candidato, a média de cinco modelos (com um XGBoost ordinal), que falhou na divisão 11
# (3/5). Não está aqui, porque o XGBoost ordinal não faz parte dos modelos finais em teste.
#
# Resultado: passam os dois candidatos com o MLP atual e a suavização. Os do MLP ordinal têm os
# maiores ganhos médios, mas falham na divisão 11 (3/5). O teste final está no E3_16.

# %%
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

from src.suavizacao import suavizar

PROB = [f"prob_{i}" for i in range(16)]
OOF_42 = {"MLP": ["E3_mlp_rs_adam_h0.5x2_lr1e-04_wd7e-03_do0.5_b512_5seeds_v2"],
          "MLP_ordinal": ["E3_mlp_ordinal_5seeds_v2"],
          "XGB": [f"final_xgb_v2_seed{s}" for s in range(3)],
          "RF": [f"final_rf_v2_seed{s}" for s in range(3)]}
CANDIDATOS = {
    "MLP + XGB": {"MLP": 0.5, "XGB": 0.5},
    "MLP + XGB + RF": {"MLP": 0.3, "XGB": 0.4, "RF": 0.3},
    "MLP ordinal + XGB": {"MLP_ordinal": 0.5, "XGB": 0.5},
    "MLP ordinal + XGB + RF": {"MLP_ordinal": 0.3, "XGB": 0.4, "RF": 0.3},
}


def carregar(seed):
    """OOF de cada modelo na divisão com esta seed."""
    if seed == 42:
        return {m: np.mean([pd.read_csv(f"oof/{n}.csv")[PROB].to_numpy() for n in v], axis=0)
                for m, v in OOF_42.items()}
    if seed == 7:            # OOF do E2 + MLP ordinal
        nomes = {m: f"confirmacao_baseline_{m}" for m in ("MLP", "XGB", "RF")}
        nomes["MLP_ordinal"] = "MLP_ordinal"
    else:
        nomes = {m: m for m in OOF_42}
    return {m: np.load(f"oof/seed{seed}/{n}.npy") for m, n in nomes.items()}


def f1_folds(y, pred, seed):
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    return np.array([f1_score(y[va], pred[va], average="macro") for _, va in cv.split(y, y)])


# %%
if __name__ == "__main__":
    y = pd.read_csv(f"oof/{OOF_42['MLP'][0]}.csv").y_true.to_numpy()
    linhas = []
    for seed in (42, 7, 2026, 11):
        oof = carregar(seed)
        ref = f1_folds(y, (oof["MLP"] + oof["XGB"]).argmax(1), seed)
        for nome, pesos in CANDIDATOS.items():
            q = sum(w * oof[m] for m, w in pesos.items())
            for suav, pred in (("não", q.argmax(1)), ("30%", suavizar(q).argmax(1))):
                f = f1_folds(y, pred, seed)
                linhas.append({"divisao": seed, "papel": "procura" if seed in (42, 7) else "confirmação",
                               "ensemble": nome, "suavizacao": suav, "f1_mean": f.mean(),
                               "f1_std": f.std(), "delta": (f - ref).mean(),
                               "folds": f"{(f > ref).sum()}/5",
                               "erro_3_ou_mais": (np.abs(pred - y) >= 3).mean()})
    tab = pd.DataFrame(linhas).round(4)
    print(tab.to_string(index=False))
    tab.to_csv("tuning/E3_ordem_classes_v2.csv", index=False)
