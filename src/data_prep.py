"""Preparação dos dados — DAA 2026/27 (v2, congelada a 3/12).

Uso:
    from src.data_prep import load_xy, build_preprocessor
    X, y, X_test, pid = load_xy()                    # modo "kaggle": todas as variáveis
    X, y, X_test, pid = load_xy(modo="anomalias")    # sem as variáveis que revelam a idade
    pre = build_preprocessor(X, scale=True)          # LR/SVM/MLP
    pre = build_preprocessor(X, scale=False)         # árvores

Regras (iguais à v1):
- "Não aplicável" é informação: nas numéricas (e ordinais) vira indicador <col>_NA (0/1);
  nas categóricas fica como categoria própria.
- "Sem resposta" (e "NR") é valor em falta (NaN) e é imputado DENTRO do pipeline.
- O teste nunca é reordenado: a linha i do teste corresponde a RowId = i.

Novo na v2 (DECISOES.md, D1, D2 e D6):
- a) Escalas ordenadas passam a números (ORDINAL_SCALES); "Sim"/"Não" passam a 1/0.
- b) "NR" passa a "Sem resposta".
- c) PA1: as datas de vacinação (AAAAMM) passam à categoria "vacinado nos últimos 12 meses".
- d) Saem AC_IN1 (derivada da AC2) e IN62 (99% "Não aplicável").
- g) Dois modos: "kaggle" (tudo) e "anomalias" (sem PROXIES_IDADE nem FILTRADAS_IDADE).
- h) IN16: as células vazias passam a "Não aplicável" (= não foi ao dentista).
- i) A lista de indicadores é decidida só no treino e aplicada ao teste; sai o PE9_NA.
- j) AW2_COD e SS1 entram na escala com os valores de topo já convertidos ("181", "6").

Como entram as escalas (build_preprocessor), testado com o CV comum:
- Árvores (scale=False): escalas como números.   RF  v1 0,4209 -> v2 0,4317.
- LR/SVM/MLP (scale=True): escalas em one-hot.    LR  v1 0,4503 -> v2 0,4509.
  Com as escalas como números, a LR descia para 0,4327 (efeito forçado em linha reta).
- Colunas 0/1 nunca são normalizadas (normalizá-las custava −0,007 à LR).

Custo do modo "anomalias" (v2): LR 0,4509 -> 0,3719; RF 0,4317 -> 0,3551.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

VERSION = "v2"
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
TARGET = "AGE_RANGE"
NA_CODE = "Não aplicável"
SR_CODE = "Sem resposta"

# Identificadores, constantes, data da entrevista, regiões redundantes (fica NUTS2_AG),
# AC_IN1 (derivada da AC2) e IN62 (99% "Não aplicável")
DROP_COLS = ["PID", "HHID", "PROXY", "COUNTRY", "REFYEAR", "REFMONTH", "NUTS1", "REGION",
             "AC_IN1", "IN62"]
HHMM_COLS = ["PE7", "PE9"]          # durações HHMM -> minutos
QUASI_CONST = 0.99                  # retira colunas com >= 99% de um único valor

# Textos que valem o mesmo que outro código
EXTRA_NA = {"Gravidez sem termo (n.a.)": NA_CODE}
EXTRA_SR = {"NR": SR_CODE}
TOPCODE = re.compile(r"^\s*(?:>=\s*(\d+)|(\d+)\s+ou mais)\s*$")   # ">=7", ">= 25", "53 ou mais"
DATA_AAAAMM = re.compile(r"^\d{4}(\d{2})?$")                      # "201910" ou "2018" (PA1)
VACINA_RECENTE = "Vacinado nos últimos 12 meses"
EMPTY_IS_NA = ["IN16"]              # célula vazia = não foi ao dentista (ver IN17)

# ---------------------------------------------------------------------------------------------
# D1 e D2: o que sai no modo "anomalias" (com os respetivos indicadores)
# ---------------------------------------------------------------------------------------------
PROXIES_IDADE = ["IN24", "IN4", "IN45", "IN3", "MAINSTAT", "MARSTALEGAL", "HH_ACT"]
FILTRADAS_IDADE = ([f"PC1{l}" for l in "ABCDE"] + [f"HA1{l}" for l in "ABCDEFG"] + ["IN15"]
                   + ["NT1", "NT2", "NT3"] + [f"IN{i}" for i in range(20, 29)])

# ---------------------------------------------------------------------------------------------
# D6a: escalas ordenadas. Cada escala: colunas -> {valor: número}.
# Valores fora da escala que não são códigos especiais estão em SPECIAL (indicador próprio).
# ---------------------------------------------------------------------------------------------
_DIF = {"Nenhuma dificuldade": 0, "Alguma dificuldade": 1, "Muita dificuldade": 2,
        "Não consegue de todo": 3}
_FREQ_ALIM = {"Nunca": 0, "Menos de uma vez por semana": 1, "1 a 3 vezes por semana": 2,
              "4 a 6 vezes por semana": 3, "Uma vez ou mais por dia": 4}
_MH = {"Nunca": 0, "Vários dias": 1, "Mais do que metade dos dias": 2, "Quase todos os dias": 3}
_CONCORDA = {"Totalmente em desacordo": 1, "Em desacordo": 2, "Mais ou menos em desacordo": 3,
             "Nem de acordo nem em desacordo": 4, "Mais ou menos de acordo": 5, "De acordo": 6,
             "Totalmente de acordo": 7}
_SAUDE = {"Muito mau": 1, "Mau": 2, "Razoável": 3, "Bom": 4, "Muito bom": 5}
_ALCOOL_FREQ = {"Nunca consumiu, ou só ocasionalmente para provar": 0,
                "Não consumiu nos últimos 12 meses, por ter deixado de consumir álcool": 0,
                "Menos de uma vez por mês": 1, "Uma vez por mês": 2, "2 a 3 dias por mês": 3,
                "1 a 2 dias por semana": 4, "3 a 4 dias por semana": 5, "5 a 6 dias por semana": 6,
                "Todos os dias ou quase todos os dias": 7}
_BEBIDAS = {"0 bebidas por dia": 0, "1 bebida por dia": 1, "2 bebidas por dia": 2,
            "3 bebidas por dia": 3, "4 a 5 bebidas por dia": 4.5, "6 a 9 bebidas por dia": 7.5,
            "10 a 15 bebidas por dia": 12.5, "16 ou mais bebidas por dia": 16}
_DIAS = {"Em nenhum dos dias": 0, "1 dia": 1, "2 dias": 2, "3 dias": 3, "4 dias": 4}
_PREV_5 = {"Nunca": 0, "5 anos ou mais": 1, "Entre 3 anos e menos de 5 anos": 2,
           "Entre 1 ano e menos de 3 anos": 3, "Nos últimos 12 meses": 4}
# Minutos por dia (ponto médio): o features.py do E2 exige estes valores na PE3 e na PE5
_DURACAO_MIN = {"10 a 29 minutos": 20, "30 a 59 minutos": 45, "1 hora a menos de 2 horas": 90,
                "2 horas a menos de 3 horas": 150, "3 horas ou mais": 180}

ORDINAL_SCALES = [
    (["PL2", "PL4", "PL5", "IN8", "PL6", "IN9", "PL7", "PL8", "PL9_tot",
      "PC1A", "PC1B", "PC1C", "PC1D", "PC1E", "IN15",
      "HA1A", "HA1B", "HA1C", "HA1D", "HA1E", "HA1F", "HA1G"], _DIF),
    ([f"MH1{l}" for l in "ABCDEFGH"], _MH),
    (["DH1", "DH3", "DH5", "DH6", "IN68", "IN69", "IN70", "IN71"], _FREQ_ALIM),
    ([f"IN{i}" for i in range(50, 55)], _CONCORDA),
    (["HS1", "CD2"], _SAUDE),
    (["AL1", "AL6"], _ALCOOL_FREQ),
    (["AL3", "AL5"], _BEBIDAS),
    (["AL2", "AL4"], _DIAS),
    (["PA2", "PA3", "PA4"], _PREV_5),
    (["PE3", "PE5"], _DURACAO_MIN),
    (["AM2", "AM4"], {"Nunca": 0, "Há 12 meses ou mais": 1, "Há menos de 12 meses": 2}),
    (["AM1"], {"Nunca": 0, "Há 12 meses ou mais": 1, "6 a menos de 12 meses": 2,
               "Há menos de 6 meses": 3}),
    (["PA1"], {"Nunca": 0, "Há mais de 1 ano": 1, VACINA_RECENTE: 2}),
    (["IN19"], {"Nunca": 0, "20 anos ou mais": 1, "Entre 10 anos e menos de 20 anos": 2,
                "Há menos de 10 anos": 3}),
    (["PA5"], {"Nunca": 0, "3 anos ou mais": 1, "Entre 2 anos e menos de 3 anos": 2,
               "Entre 1 ano e menos de 2 anos": 3, "Nos últimos 12 meses": 4}),
    (["PA6"], {"Nunca": 0, "10 anos ou mais": 1, "Entre 5 anos e menos de 10 anos": 2,
               "Entre 1 ano e menos de 5 anos": 3, "Nos últimos 12 meses": 4}),
    (["PA7_NAC", "PA8_NAC"], {"Nunca": 0, "5 anos ou mais": 1, "Entre 3 anos e menos de 5 anos": 2,
                              "Entre 2 anos e menos de 3 anos": 3,
                              "Entre 1 ano e menos de 2 anos": 4, "Nos últimos 12 meses": 5}),
    (["DEG_URB"], {"Áreas pouco povoadas": 1, "Áreas mediamente povoadas": 2,
                   "Áreas densamente povoadas": 3}),
    (["HATLEVEL"], {"Nenhum nível completado": 0, "Básico 1º e 2º ciclo": 1, "Básico 3º ciclo": 2,
                    "Secundário": 3, "Pós secundário": 4, "C.T.Superior Profissional": 5,
                    "Bacharelato ou licenciatura 1º ciclo": 6,
                    "Licenciatura pré-bolonha ou mestrado 2º ciclo": 7, "Doutoramento": 8}),
    (["HHINCOME"], {f"{i}º quintil": i for i in range(1, 6)}),
    (["HS3"], {"Nada limitado": 0, "Limitado mas não severamente": 1, "Severamente limitado": 2}),
    (["AC2"], {"Não foi necessária intervenção": 0, "Intervenção médica ou de enfermeiro": 1,
               "Cuidados em hospital (com ou sem internamento)": 2}),
    (["AW2_COD"], {"1-7": 1, "8-14": 2, "15-30": 3, "31-180": 4, "181": 5}),
    (["PN1"], {"Nenhuma": 0, "Muito ligeira": 1, "Ligeira": 2, "Moderada": 3, "Intensa": 4,
               "Muito intensa": 5}),
    (["PN2"], {"Nada": 0, "Um pouco": 1, "De forma moderada": 2, "Bastante": 3,
               "De forma extrema": 4}),
    (["IN18"], {"Nunca": 0, "Menos de uma vez por semana": 1, "Algumas vezes por semana": 2,
                "Todos os dias, apenas de manhã": 3, "Todos os dias, apenas antes de se deitar": 3,
                "Todos os dias, de manhã e antes de se deitar": 4,
                "Todos os dias, de manhã, após o almoço e antes de se deitar": 5}),
    (["PE1"], {"Não executa nenhuma das tarefas indicadas": 0,
               "Sentada ou em pé em atividades que envolvem um esforço físico ligeiro": 1,
               "Em movimento ou em tarefas que exigem um esforço físico moderado": 2,
               "Em trabalhos pesados ou fisicamente exigentes": 3}),
    (["SK5"], {"Nunca ou quase nunca": 0, "Menos de uma vez por semana": 1,
               "Pelo menos uma vez por semana (mas não diariamente)": 2,
               "Diariamente, menos de 1 hora por dia": 3, "Diariamente, 1 hora ou mais por dia": 4}),
    (["SK6"], {"Nunca": 0, "Não, mas já utilizou": 1, "Sim, ocasionalmente": 2,
               "Sim, diariamente": 3}),
    (["SS1"], {"Nenhuma": 0, "1 ou 2": 1, "3 a 5": 2, "6": 3}),
    (["SS2"], {"Nenhuma preocupação e interesse": 0, "Pouca preocupação e interesse": 1,
               "Alguma preocupação e interesse": 2, "Muita preocupação e interesse": 3}),
    (["SS3"], {"Muito difícil": 0, "Difícil": 1, "Possível": 2, "Fácil": 3, "Muito fácil": 4}),
    (["IC3"], {"Menos de 10 horas": 1, "Entre 10 horas e menos de 20 horas": 2,
               "20 horas ou mais": 3}),
]
ORDINAL_MAPS = {c: m for cols, m in ORDINAL_SCALES for c in cols}

# Valores que não cabem na escala: o número fica vazio (ou o indicado) e há um indicador próprio
SPECIAL = {
    **{f"HA1{l}": ("Não aplicável (nunca tentou ou não precisa de o fazer)", "NT", np.nan)
       for l in "ABCDEFG"},
    "SS2": ("Não consegue avaliar", "NCA", np.nan),
    # deixou de beber = 0 na frequência, mas é diferente de nunca ter bebido (ex-consumidor)
    "AL1": ("Não consumiu nos últimos 12 meses, por ter deixado de consumir álcool", "EX", 0),
    "AL6": ("Não consumiu nos últimos 12 meses, por ter deixado de consumir álcool", "EX", 0),
}
BINARY_MAP = {"Não": 0, "Sim": 1}   # qualquer coluna só com Sim/Não passa a 0/1


# ---------------------------------------------------------------------------------------------
# Limpeza linha a linha (não aprende nada com os dados)
# ---------------------------------------------------------------------------------------------
def hhmm_to_minutes(s: pd.Series) -> pd.Series:
    """'0130' -> 90. Mantém os códigos especiais como estão."""
    def conv(v):
        if pd.isna(v) or v in (NA_CODE, SR_CODE):
            return v
        v = str(v).split(".")[0].zfill(4)
        return str(int(v[:-2]) * 60 + int(v[-2:]))
    return s.map(conv)


def normalize_codes(df: pd.DataFrame) -> pd.DataFrame:
    """Valores de topo -> número; textos n.a. -> "Não aplicável"; "NR" -> "Sem resposta"."""
    def fix(v):
        if not isinstance(v, str):
            return v
        if v in EXTRA_NA:
            return EXTRA_NA[v]
        if v in EXTRA_SR:
            return EXTRA_SR[v]
        m = TOPCODE.match(v)
        return (m.group(1) or m.group(2)) if m else v
    out = df.apply(lambda c: c.map(fix))
    for c in EMPTY_IS_NA:
        if c in out:
            out[c] = out[c].fillna(NA_CODE)
    if "PA1" in out:
        out["PA1"] = out["PA1"].map(lambda v: VACINA_RECENTE
                                    if isinstance(v, str) and DATA_AAAAMM.match(v) else v)
    return out


def _is_numeric(s: pd.Series) -> bool:
    """Numérica se TODOS os valores que não são códigos especiais forem números."""
    vals = s[~s.isin([NA_CODE, SR_CODE]) & s.notna()]
    return len(vals) > 0 and pd.to_numeric(vals, errors="coerce").notna().all()


def _is_binary(s: pd.Series) -> bool:
    vals = set(s[~s.isin([NA_CODE, SR_CODE]) & s.notna()].unique())
    return len(vals) > 0 and vals <= set(BINARY_MAP)


def _quasi_constant(df: pd.DataFrame) -> list:
    """Colunas dominadas por um único valor (calculado só no treino, sem usar o alvo)."""
    top = df.apply(lambda c: c.value_counts(normalize=True, dropna=False).iloc[0])
    return top[top >= QUASI_CONST].index.tolist()


def _to_ordinal(s: pd.Series, mapping: dict, special=None) -> pd.Series:
    """Texto -> número pela escala. Os códigos especiais ficam NaN (tratados à parte)."""
    s = s.where(~s.isin([NA_CODE, SR_CODE]))
    if special:
        s = s.where(s != special[0])
    unknown = set(s.dropna().unique()) - set(mapping)
    assert not unknown, f"{s.name}: valores fora da escala {sorted(unknown)}"
    return s.map(mapping).astype(float)


def prepare(df: pd.DataFrame, spec: dict) -> pd.DataFrame:
    """Converte um DataFrame em bruto (tudo texto) no formato do modelo, segundo `spec`
    (decidido só no treino): tipos de cada coluna e lista de indicadores."""
    out = {}
    for c in spec["num"]:
        s = df[c]
        if c in spec["na_ind"]:
            out[f"{c}_NA"] = s.eq(NA_CODE).astype(np.int8)
        if c in spec["ord"]:
            sp = SPECIAL.get(c)
            num = _to_ordinal(s, ORDINAL_MAPS[c], sp)
            if sp:
                flag = s.eq(sp[0])
                out[f"{c}_{sp[1]}"] = flag.astype(np.int8)
                if not pd.isna(sp[2]):
                    num = num.mask(flag, sp[2])
            out[c] = num
        elif c in spec["bin"]:
            out[c] = s.where(~s.isin([NA_CODE, SR_CODE])).map(BINARY_MAP).astype(float)
        else:
            out[c] = pd.to_numeric(s.where(~s.isin([NA_CODE, SR_CODE])), errors="coerce")
    for c in spec["cat"]:
        out[c] = df[c].where(df[c] != SR_CODE)          # "Sem resposta" -> NaN
    return pd.DataFrame(out, index=df.index)


def load_raw(data_dir=DATA_DIR):
    train = pd.read_csv(Path(data_dir) / "train.csv", dtype=str, keep_default_na=False, na_values=[""])
    test = pd.read_csv(Path(data_dir) / "test_X.csv", dtype=str, keep_default_na=False, na_values=[""])
    return train, test


def columns_to_drop(columns, modo: str) -> list:
    """Colunas a retirar no modo pedido, incluindo os indicadores derivados (<col>_NA, …)."""
    if modo == "kaggle":
        return []
    if modo != "anomalias":
        raise ValueError('modo tem de ser "kaggle" ou "anomalias"')
    bases = set(PROXIES_IDADE) | set(FILTRADAS_IDADE)
    return [c for c in columns if c in bases or c.rsplit("_", 1)[0] in bases]


def load_xy(data_dir=DATA_DIR, modo: str = "kaggle", verbose=True):
    """Devolve X (treino), y, X_test (mesma ordem do ficheiro) e PID do treino.

    modo="kaggle":    todas as variáveis (para a competição).
    modo="anomalias": sem PROXIES_IDADE nem FILTRADAS_IDADE (decisões D1 e D2).
    """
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

    # Tudo o que se segue é decidido SÓ com o treino e aplicado igual ao teste (D6i)
    ord_cols = [c for c in feats.columns if c in ORDINAL_MAPS]
    bin_cols = [c for c in feats.columns if c not in ord_cols and _is_binary(feats[c])]
    raw_num = [c for c in feats.columns
               if c not in ord_cols and c not in bin_cols and _is_numeric(feats[c])]
    num_cols = [c for c in feats.columns if c in set(ord_cols) | set(bin_cols) | set(raw_num)]
    cat_cols = [c for c in feats.columns if c not in num_cols]
    spec = {"num": num_cols, "cat": cat_cols, "ord": set(ord_cols), "bin": set(bin_cols),
            "na_ind": {c for c in num_cols if feats[c].eq(NA_CODE).any()}}

    X = prepare(feats, spec)
    X_test = prepare(test, spec)
    assert list(X.columns) == list(X_test.columns)
    assert len(X_test) == len(test)

    drop = columns_to_drop(X.columns, modo)
    X, X_test = X.drop(columns=drop), X_test.drop(columns=drop)

    if verbose:
        n_ind = sum(c.endswith(("_NA", "_NT", "_NCA", "_EX")) for c in X.columns)
        print(f"[data_prep {VERSION}, modo={modo}] treino {X.shape} | teste {X_test.shape}")
        print(f"  retiradas: {len(DROP_COLS)} fixas + {len(qc)} quase constantes {qc}"
              + (f" + {len(drop)} do modo anomalias" if drop else ""))
        print(f"  {len(ord_cols)} ordinais | {len(bin_cols)} binárias | {len(raw_num)} numéricas | "
              f"{len(cat_cols)} categóricas | {n_ind} indicadores")
    return X, y, X_test, pid


def split_columns(X: pd.DataFrame):
    num = X.select_dtypes(include="number").columns.tolist()
    cat = [c for c in X.columns if c not in num]
    return num, cat


def _binary_cols(X: pd.DataFrame, cols: list) -> list:
    """Colunas só com 0/1 (binárias Sim/Não e indicadores). Olha só para os valores possíveis,
    nunca para o alvo, por isso não há fuga de informação."""
    return [c for c in cols if set(pd.unique(X[c].dropna())) <= {0, 1}]


def build_preprocessor(X: pd.DataFrame, scale: bool, ordinal: str = None) -> ColumnTransformer:
    """Imputação + (scaling) + one-hot. Ajusta-se dentro de cada fold.

    scale=True  (LR, SVM, MLP): normaliza as numéricas contínuas.
    scale=False (árvores):      não normaliza nada.

    ordinal: como entram as escalas ordenadas (ORDINAL_MAPS).
      "num":    um número por escala (melhor para as árvores: RF v1 0,4209 -> v2 0,4322).
      "onehot": uma coluna por nível, como na v1 (melhor para a LR: v2 "num" 0,4327 -> 0,4507).
      "both":   as duas coisas.
      None (defeito): "onehot" se scale=True, "num" se scale=False.

    As colunas 0/1 (Sim/Não e indicadores) nunca são normalizadas: normalizar um indicador raro
    muda o peso que a regularização lhe dá (custava −0,007 à LR).
    """
    if ordinal is None:
        ordinal = "onehot" if scale else "num"
    num, cat = split_columns(X)
    ords = [c for c in num if c in ORDINAL_MAPS]
    if ordinal == "onehot":
        num, cat = [c for c in num if c not in ords], cat + ords
    elif ordinal == "both":
        cat = cat + ords
    elif ordinal != "num":
        raise ValueError('ordinal tem de ser "num", "onehot", "both" ou None')
    bins = _binary_cols(X, num)
    cont = [c for c in num if c not in bins]

    cont_steps = [("imp", SimpleImputer(strategy="median"))]
    if scale:
        cont_steps.append(("sc", StandardScaler()))
    bin_pipe = SimpleImputer(strategy="most_frequent")
    cat_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=10, sparse_output=False)),
    ])
    return ColumnTransformer([("num", Pipeline(cont_steps), cont), ("bin", bin_pipe, bins),
                              ("cat", cat_pipe, cat)])


if __name__ == "__main__":
    for modo in ("kaggle", "anomalias"):
        X, y, X_test, pid = load_xy(modo=modo)
    print("y:", np.bincount(y))
