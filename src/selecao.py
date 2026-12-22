"""Seleção de features por filtro, dentro do pipeline — DAA 2026/27 (E2)."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from src.data_prep import build_preprocessor


class PreFiltrado(BaseEstimator, TransformerMixin):
    """build_preprocessor + filtros. Tudo é decidido só com os dados do fit (fold de treino).

    max_falta:     retira colunas com mais do que esta proporção de NaN (antes de imputar).
    max_dominante: retira colunas em que um só valor ocupa mais do que esta proporção.
    max_corr:      de cada par com |correlação| acima deste valor, fica só a primeira coluna.
    None desliga o filtro. O alvo nunca é usado.
    """

    def __init__(self, scale=False, max_falta=None, max_dominante=None, max_corr=None):
        self.scale = scale
        self.max_falta = max_falta
        self.max_dominante = max_dominante
        self.max_corr = max_corr

    def fit(self, X, y=None):
        falta = X.isna().mean()
        self.colunas_ = [c for c in X.columns if self.max_falta is None or falta[c] <= self.max_falta]
        self.pre_ = build_preprocessor(X[self.colunas_], scale=self.scale)
        Z = np.asarray(self.pre_.fit_transform(X[self.colunas_]), dtype=float)
        ficam = np.arange(Z.shape[1])

        if self.max_dominante is not None:
            dominante = [np.unique(Z[:, j], return_counts=True)[1].max() / len(Z) for j in ficam]
            ficam = ficam[np.array(dominante) <= self.max_dominante]

        if self.max_corr is not None:
            C = np.abs(np.nan_to_num(np.corrcoef(Z[:, ficam], rowvar=False)))
            escolhidas = []
            for j in range(len(ficam)):
                if not (C[j, escolhidas] > self.max_corr).any():
                    escolhidas.append(j)
            ficam = ficam[escolhidas]

        self.ficam_ = ficam
        return self

    def transform(self, X):
        return np.asarray(self.pre_.transform(X[self.colunas_]), dtype=float)[:, self.ficam_]

    def nomes(self):
        """Nomes das colunas que ficaram."""
        return self.pre_.get_feature_names_out()[self.ficam_]