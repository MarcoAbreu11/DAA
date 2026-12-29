"""Suavização pelos grupos vizinhos — DAA 2026/27 (E3).

As classes são idades por ordem: se o modelo dá 20% a 40–44 e 25% a cada vizinho, o conjunto aponta
para ali. Antes de escolher a classe, soma-se a cada grupo uma fração da probabilidade dos dois
grupos ao lado. Não treina nada e não usa o alvo: aplica-se às probabilidades finais do ensemble.

    from src.suavizacao import suavizar
    pred = suavizar(modelo.predict_proba(X)).argmax(1)
"""
import numpy as np
from sklearn.ensemble import VotingClassifier

FRACAO = 0.3        # escolhida nas divisões 42 e 7; confirmada em 2026 e 11 (notebooks/E3_05_ordem_classes.ipynb)


def suavizar(proba, fracao=FRACAO):
    """proba: (n, 16), colunas por ordem de idade. Devolve probabilidades que somam 1."""
    p = np.asarray(proba, dtype=float)
    s = p.copy()
    s[:, 1:] += fracao * p[:, :-1]
    s[:, :-1] += fracao * p[:, 1:]
    return s / s.sum(axis=1, keepdims=True)


class VotingSuavizado(VotingClassifier):
    """Soft voting com suavização: predict() e predict_proba() já a aplicam (modelo final)."""

    def predict_proba(self, X):
        return suavizar(super().predict_proba(X))
