# %% [markdown]
# # E3 — A RF afinada melhora o ensemble MLP + XGBoost? (v2)
# Correr a partir da raiz:  .venv/bin/python -m notebooks.E3_14_ensemble_rf
# Não treina modelos base: usa as OOF já gravadas (MLP 5 redes; XGB e RF do E2, média de 3 seeds).
#
# Regra (definida antes): Δ > 0 face a MLP + XGB com pesos iguais e ≥ 4/5 folds.
# O que passar repete-se na divisão nova (seed 7), com a mesma regra. Se várias confirmarem, fica
# a mais simples; se nenhuma confirmar, fica MLP + XGB.
#
# Pesos e meta-modelo são aninhados: escolhidos em 4 folds e medidos no 5.º.
# - Pesos: grelha de passo 0,1 (soma 1), maximiza a Macro F1 média dos 4 folds; em caso de empate,
#   os mais próximos dos pesos iguais.
# - Stacking: LR L2 sobre os log das probabilidades; C e class_weight escolhidos dentro dos 4 folds
#   (deixando um de fora de cada vez).
# Os controlos fazem o mesmo só com MLP + XGB: mostram se o ganho vem da RF ou do método.
#
# Verificação extra (acrescentada depois de ver a abordagem 2 passar): o modelo final só tem um
# conjunto de pesos. Escolhem-se nos 5 folds originais e medem-se, sem os mudar, na seed 7.
#
# Resultado: só os pesos ajustados (0,3/0,4/0,3) confirmam: 0,4967 contra 0,4929. O ganho depende das
# seeds e, com o código final, é um empate com o MLP + XGB (ver REGISTO.md).

# %%
from itertools import product

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

PROB = [f"prob_{i}" for i in range(16)]
OOF = {"MLP": ["E3_mlp_rs_adam_h0.5x2_lr1e-04_wd7e-03_do0.5_b512_5seeds_v2"],
       "XGB": [f"final_xgb_v2_seed{s}" for s in range(3)],
       "RF": [f"final_rf_v2_seed{s}" for s in range(3)]}
TODOS, DOIS = ("MLP", "XGB", "RF"), ("MLP", "XGB")
GRELHA_LR = list(product([0.001, 0.01, 0.1], [None, "balanced"]))


def carregar():
    """Devolve y e, por divisão, (fold, {modelo: probabilidades})."""
    dados = {m: [pd.read_csv(f"oof/{n}.csv") for n in v] for m, v in OOF.items()}
    ref = dados["MLP"][0]
    y, fold = ref.y_true.to_numpy(), ref.fold.to_numpy()
    for v in dados.values():
        assert all((d.PID == ref.PID).all() and (d.y_true == y).all() and (d.fold == fold).all() for d in v)
    treino = pd.read_csv("data/train.csv", usecols=["PID", "AGE_RANGE"])   # ordem dos .npy
    assert (treino.PID == ref.PID).all() and (treino.AGE_RANGE == y).all()

    fold7 = np.zeros(len(y), int)
    for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=7).split(y, y)):
        fold7[va] = k
    return y, {"original": (fold, {m: np.mean([d[PROB].to_numpy() for d in v], axis=0)
                                   for m, v in dados.items()}),
               "seed7": (fold7, {m: np.load(f"oof/seed7/confirmacao_baseline_{m}.npy") for m in OOF})}


def f1_folds(y, pred, fold, quais=range(5)):
    return np.array([f1_score(y[fold == k], pred[fold == k], average="macro") for k in quais])


# %% Abordagens: recebem (y, fold, P, modelos) e devolvem (previsões, o que foi escolhido por fold)
def iguais(y, fold, P, modelos):
    return sum(P[m] for m in modelos).argmax(1), []


def f1_grelha(y, fold, P, modelos):
    """Todas as combinações de pesos e a F1 de cada uma em cada fold."""
    n = len(modelos)
    grelha = [np.array(w) / 10 for w in product(range(11), repeat=n) if sum(w) == 10]
    grelha.sort(key=lambda w: ((w - 1 / n) ** 2).sum())        # o argmax fica com o 1.º em empate
    return grelha, np.array([f1_folds(y, misturar(P, modelos, w), fold) for w in grelha])


def misturar(P, modelos, w):
    return sum(wi * P[m] for wi, m in zip(w, modelos)).argmax(1)


def pesos(y, fold, P, modelos):
    grelha, F = f1_grelha(y, fold, P, modelos)
    pred, escolha = np.zeros_like(y), []
    for k in range(5):
        w = grelha[int(np.delete(F, k, axis=1).mean(1).argmax())]   # sem olhar para o fold k
        pred[fold == k] = misturar(P, modelos, w)[fold == k]
        escolha.append("/".join(f"{x:.1f}" for x in w))
    return pred, escolha


def stacking(y, fold, P, modelos):
    Z = np.hstack([np.log(np.clip(P[m], 1e-4, 1)) for m in modelos])

    def ajustar(tr, va, C, cw):
        # newton-cholesky: o lbfgs pára cedo e o resultado mudava com o número de threads
        lr = LogisticRegression(C=C, class_weight=cw, solver="newton-cholesky", tol=1e-8)
        return lr.fit(Z[tr], y[tr]).predict(Z[va])

    def nota(k, C, cw):                                         # só usa os 4 folds de treino de k
        dentro, q = [j for j in range(5) if j != k], np.zeros_like(y)
        for j in dentro:
            q[fold == j] = ajustar((fold != k) & (fold != j), fold == j, C, cw)
        return f1_folds(y, q, fold, dentro).mean()

    casos = [(k, C, cw) for k in range(5) for C, cw in GRELHA_LR]
    notas = dict(zip(casos, Parallel(n_jobs=-1)(delayed(nota)(*c) for c in casos)))
    melhor = [max(GRELHA_LR, key=lambda g: notas[k, *g]) for k in range(5)]
    fora = Parallel(n_jobs=5)(delayed(ajustar)(fold != k, fold == k, *melhor[k]) for k in range(5))
    pred = np.zeros_like(y)
    for k in range(5):
        pred[fold == k] = fora[k]
    return pred, [f"C={C} {cw or 'sem pesos'}" for C, cw in melhor]


# da mais simples para a mais complexa
ABORDAGENS = [("1. pesos iguais", iguais, TODOS, "candidata"),
              ("2. pesos ajustados", pesos, TODOS, "candidata"),
              ("3. stacking (LR)", stacking, TODOS, "candidata"),
              ("controlo: pesos ajustados, sem RF", pesos, DOIS, "controlo"),
              ("controlo: stacking (LR), sem RF", stacking, DOIS, "controlo")]


# %%
def main():
    y, divisoes = carregar()
    linhas, passa = [], {}

    def medir(div, nome, tipo, pred, escolha, ref, fold):
        f = f1_folds(y, pred, fold)
        d = f - ref
        ok = bool(d.mean() > 0 and (d > 0).sum() >= 4)
        linhas.append({"divisao": div, "abordagem": nome, "tipo": tipo, "f1_mean": f.mean(),
                       "f1_std": f.std(), "referencia": ref.mean(), "delta": d.mean(),
                       "folds": f"{(d > 0).sum()}/5", "delta_por_fold": " ".join(f"{x:+.4f}" for x in d),
                       "passa": ok, "escolhido_por_fold": " | ".join(escolha)})
        print(f"{nome:36s} {f.mean():.4f} ± {f.std():.4f}  Δ {d.mean():+.4f} ({(d > 0).sum()}/5)"
              f"  {np.round(d, 4)}  {'PASSA' if ok else 'não passa'}\n{'':38s}{escolha}", flush=True)
        return ok

    for div, (fold, P) in divisoes.items():
        ref = f1_folds(y, iguais(y, fold, P, DOIS)[0], fold)
        print(f"\n=== {div} === referência MLP + XGB: {ref.mean():.4f}  {ref.round(4)}")
        for nome, func, modelos, tipo in ABORDAGENS:
            if div == "seed7" and not passa.get(nome):
                continue                                        # só se confirma o que passou
            ok = medir(div, nome, tipo, *func(y, fold, P, modelos), ref, fold)
            if div == "original":
                passa[nome] = ok and tipo == "candidata"
        if not any(passa.values()):
            print("\nNenhuma candidata passou: não há nada para confirmar na seed 7. Fica MLP + XGB.")
            break
        if div == "seed7" and passa["2. pesos ajustados"]:
            grelha, F = f1_grelha(y, *divisoes["original"], TODOS)
            w = grelha[int(F.mean(1).argmax())]
            medir(div, "2b. pesos fixos, dos folds originais", "verificação", misturar(P, TODOS, w),
                  ["/".join(f"{x:.1f}" for x in w)], ref, fold)
    pd.DataFrame(linhas).round(4).to_csv("tuning/E3_ensemble_rf_v2.csv", index=False)


if __name__ == "__main__":
    main()
