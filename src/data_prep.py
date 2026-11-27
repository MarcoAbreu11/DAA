"""Preparação dos dados — DAA 2026/27 (v1).

Uso:
    from src.data_prep import load_xy, build_preprocessor
    X, y, X_test, pid = load_xy()
    pre = build_preprocessor(X, scale=True)   # LR/SVM/MLP
    pre = build_preprocessor(X, scale=False)  # árvores

Regras:
- "Não aplicável" é informação: nas numéricas vira indicador <col>_NA (0/1);
  nas categóricas fica como categoria própria.
- "Sem resposta" é valor em falta (NaN) e é imputado DENTRO do pipeline.
- O teste nunca é reordenado: a linha i do teste corresponde a RowId = i.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

VERSION = "v1"
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
TARGET = "AGE_RANGE"
NA_CODE = "Não aplicável"
SR_CODE = "Sem resposta"

# Identificadores, constantes, data da entrevista e regiões redundantes (fica NUTS2_AG)
DROP_COLS = ["PID", "HHID", "PROXY", "COUNTRY", "REFYEAR", "REFMONTH", "NUTS1", "REGION"]
HHMM_COLS = ["PE7", "PE9"]          # durações HHMM -> minutos
QUASI_CONST = 0.99                  # retira colunas com >= 99% de um único valor
# Textos que equivalem a "não se aplica" em colunas numéricas
EXTRA_NA = {"Gravidez sem termo (n.a.)": NA_CODE}
TOPCODE = re.compile(r"^\s*(?:>=\s*(\d+)|(\d+)\s+ou mais)\s*$")   # ">=7", ">= 25", "53 ou mais"


def hhmm_to_minutes(s: pd.Series) -> pd.Series:
    """'0130' -> 90. Mantém os códigos especiais como estão."""
    def conv(v):
        if pd.isna(v) or v in (NA_CODE, SR_CODE):
            return v
        v = str(v).split(".")[0].zfill(4)
        return str(int(v[:-2]) * 60 + int(v[-2:]))
    return s.map(conv)


def normalize_codes(df: pd.DataFrame) -> pd.DataFrame:
    """Valores de topo (">=7", "53 ou mais") passam ao número; textos n.a. passam a "Não aplicável"."""
    def fix(v):
        if not isinstance(v, str):
            return v
        if v in EXTRA_NA:
            return EXTRA_NA[v]
        m = TOPCODE.match(v)
        return (m.group(1) or m.group(2)) if m else v
    return df.apply(lambda c: c.map(fix))


def _is_numeric(s: pd.Series) -> bool:
    """Numérica se TODOS os valores que não são códigos especiais forem números."""
    vals = s[~s.isin([NA_CODE, SR_CODE]) & s.notna()]
    return len(vals) > 0 and pd.to_numeric(vals, errors="coerce").notna().all()


def _quasi_constant(df: pd.DataFrame) -> list:
    """Colunas dominadas por um único valor (calculado só no treino, sem usar o alvo)."""
    top = df.apply(lambda c: c.value_counts(normalize=True, dropna=False).iloc[0])
    return top[top >= QUASI_CONST].index.tolist()


def prepare(df: pd.DataFrame, num_cols: list, cat_cols: list) -> pd.DataFrame:
    """Converte um DataFrame em bruto (tudo texto) no formato do modelo."""
    out = {}
    for c in num_cols:
        s = df[c]
        if s.eq(NA_CODE).any() or c in HHMM_COLS:
            out[f"{c}_NA"] = s.eq(NA_CODE).astype(np.int8)
        out[c] = pd.to_numeric(s.where(~s.isin([NA_CODE, SR_CODE])), errors="coerce")
    for c in cat_cols:
        out[c] = df[c].where(df[c] != SR_CODE)          # "Sem resposta" -> NaN
    return pd.DataFrame(out, index=df.index)


def load_raw(data_dir=DATA_DIR):
    train = pd.read_csv(Path(data_dir) / "train.csv", dtype=str, keep_default_na=False, na_values=[""])
    test = pd.read_csv(Path(data_dir) / "test_X.csv", dtype=str, keep_default_na=False, na_values=[""])
    return train, test


def load_xy(data_dir=DATA_DIR, verbose=True):
    """Devolve X (treino), y, X_test (mesma ordem do ficheiro) e PID do treino."""
    train, test = load_raw(data_dir)
    y = train[TARGET].astype(int).to_numpy()
    pid = train["PID"].to_numpy()
    feats = normalize_codes(train.drop(columns=[TARGET]))
    test = normalize_codes(test)

    for c in HHMM_COLS:
        feats[c] = hhmm_to_minutes(feats[c])
        test[c] = hhmm_to_minutes(test[c])

    feats = feats.drop(columns=DROP_COLS)
    qc = _quasi_constant(feats)
    feats = feats.drop(columns=qc)

    num_cols = [c for c in feats.columns if _is_numeric(feats[c])]
    cat_cols = [c for c in feats.columns if c not in num_cols]

    X = prepare(feats, num_cols, cat_cols)
    X_test = prepare(test, num_cols, cat_cols)
    assert list(X.columns) == list(X_test.columns)
    assert len(X_test) == len(test)

    if verbose:
        print(f"[data_prep {VERSION}] treino {X.shape} | teste {X_test.shape}")
        print(f"  retiradas: {len(DROP_COLS)} fixas + {len(qc)} quase constantes {qc}")
        print(f"  {len(num_cols)} numéricas | {len(cat_cols)} categóricas")
    return X, y, X_test, pid


def split_columns(X: pd.DataFrame):
    num = X.select_dtypes(include="number").columns.tolist()
    cat = [c for c in X.columns if c not in num]
    return num, cat


def build_preprocessor(X: pd.DataFrame, scale: bool) -> ColumnTransformer:
    """Imputação + (scaling) + one-hot. Ajusta-se dentro de cada fold."""
    num, cat = split_columns(X)
    num_steps = [("imp", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("sc", StandardScaler()))
    cat_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=10, sparse_output=False)),
    ])
    return ColumnTransformer([("num", Pipeline(num_steps), num), ("cat", cat_pipe, cat)])


if __name__ == "__main__":
    X, y, X_test, pid = load_xy()
    print("y:", np.bincount(y))
    print("NaN por coluna (top 5):\n", X.isna().mean().sort_values(ascending=False).head())
