"""Feature engineering — DAA 2026/27 (E2).

Uso:
    from src.features import add_features
    X, y, X_test, pid = load_xy()
    X_fe = add_features(X)
    X_test_fe = add_features(X_test)

Regras:
- Só transformações LINHA A LINHA (usam apenas os dados da própria pessoa).
  Nada aprendido com a amostra -> sem leakage, pode ser aplicada antes do CV.
- As features novas têm o prefixo FE_ para se distinguirem das originais.
- O parâmetro `grupos` permite ligar/desligar cada grupo (ablação).
"""
import numpy as np
import pandas as pd

VERSION_FE = "f1"
# Todos os grupos implementados (usar com grupos=... para testar).
GRUPOS_DISPONIVEIS = ("imc", "doencas", "doencas_sem_alergia", "atividade",
                      "tabaco", "tabaco_proxy")

# Grupos por defeito = os que passaram a ablação (regra: Δ > 0 e ≥ 4/5 folds num
# modelo, sem piorar o outro > 0,002). PRELIMINAR (v1, 29/11): revisto na v2.
GRUPOS = ("doencas",)
# Features derivadas de variáveis que substituem a idade.
# Usar SÓ no Kaggle; excluir da análise de anomalias (decisão do grupo, 29/11).
FE_PROXIES_IDADE = ["FE_ANOS_A_FUMAR"]


def _imc(df: pd.DataFrame) -> pd.Series:
    """IMC = peso (kg) / altura (m)². NaN se faltar a altura ou o peso."""
    altura_m = df["BM1"] / 100
    return df["BM2"] / altura_m ** 2

# Ponto médio de cada intervalo (minutos por dia). "3 horas ou mais" → 180 (limite inferior).
DURACAO_MIN = {
    "10 a 29 minutos": 20,
    "30 a 59 minutos": 45,
    "1 hora a menos de 2 horas": 90,
    "2 horas a menos de 3 horas": 150,
    "3 horas ou mais": 180,
}


def _duracao(s: pd.Series) -> pd.Series:
    """Intervalo de tempo -> minutos. Se já for numérica (v2), confirma que está em minutos."""
    if pd.api.types.is_numeric_dtype(s):
        validos = set(DURACAO_MIN.values())
        encontrados = set(s.dropna().unique())
        assert encontrados <= validos, (
            f"{s.name} é numérica mas não está em minutos: {sorted(encontrados)}. "
            "Rever o mapa da v2.")
        return s.astype(float)
    return s.map(DURACAO_MIN).astype(float)


def _semanal(dias: pd.Series, minutos: pd.Series) -> pd.Series:
    """Minutos por semana. Regra do filtro: 0 dias -> 0 min; dias em falta -> NaN."""
    return (dias * minutos).where(dias != 0, 0.0)


def _diferente_de(s: pd.Series, nunca_texto: str, invalidos=("NR",)) -> pd.Series:
    """1 se a resposta indica exposição/uso, 0 se 'nunca', NaN se em falta.
    v1: texto (compara com nunca_texto); v2: ordinal numérico (0 = nunca)."""
    if pd.api.types.is_numeric_dtype(s):
        return (s > 0).astype(float).where(s.notna())
    s = s.where(~s.isin(invalidos))                    # "NR" -> NaN
    return (s != nunca_texto).astype(float).where(s.notna())

def add_features(df: pd.DataFrame, grupos=GRUPOS) -> pd.DataFrame:
    """Devolve uma cópia de df com as features dos grupos pedidos."""
    out = df.copy()
    if "imc" in grupos:
        out["FE_IMC"] = _imc(df)
    if "doencas" in grupos:
        out["FE_N_DOENCAS"] = _n_doencas(df, DOENCAS)
    if "doencas_sem_alergia" in grupos:
        out["FE_N_DOENCAS_SEM_K"] = _n_doencas(df, DOENCAS_SEM_ALERGIA)
    if "atividade" in grupos:
        andar = _semanal(df["PE2"], _duracao(df["PE3"]))
        bicicleta = _semanal(df["PE4"], _duracao(df["PE5"]))
        desporto = df["PE7"].where(df["PE6"] != 0, 0.0)

        out["FE_MIN_ANDAR"] = andar
        out["FE_MIN_BICICLETA"] = bicicleta
        out["FE_MIN_DESPORTO"] = desporto
        out["FE_MIN_ATIVIDADE"] = andar + bicicleta + desporto
    if "tabaco" in grupos:
        estatuto = df["IN43"]
        out["FE_CIGARROS_DIA"] = (df["SK2"]
                                  .where(estatuto == "Fuma diariamente", 0.0)
                                  .where(estatuto.notna()))
        out["FE_FUMOU_ALGUMA_VEZ"] = (estatuto != "Não fuma").astype(float).where(estatuto.notna())
        out["FE_FUMO_PASSIVO"] = _diferente_de(df["SK5"], "Nunca ou quase nunca")
        out["FE_CIG_ELETRONICO"] = _diferente_de(df["SK6"], "Nunca")
    if "tabaco_proxy" in grupos:
        ex_fumador = df["IN43"] == "Já fumou, mas atualmente não fuma"
        anos = df["IN45"] - df["IN47"]
        anos = anos.where(anos >= 0)                    # IN45 < IN47 é incoerente -> NaN
        out["FE_ANOS_A_FUMAR"] = anos.where(ex_fumador, 0.0).where(df["IN43"].notna())
    return out


DOENCAS = [f"CD1{letra}" for letra in "ABCDEFGHIJKLMNOP"]   # CD1A … CD1P
DOENCAS_SEM_ALERGIA = [c for c in DOENCAS if c != "CD1K"]


def _sim(s: pd.Series) -> pd.Series:
    """1 se 'Sim' (ou 1), 0 se 'Não' (ou 0), NaN se em falta.
    Aceita o formato da v1 (texto) e o da v2 (0/1)."""
    return s.isin(["Sim", 1, 1.0, True]).astype(float).where(s.notna())


def _n_doencas(df: pd.DataFrame, colunas: list) -> pd.Series:
    """N.º de doenças crónicas com 'Sim'. NaN só se faltarem todas as respostas."""
    sim = pd.concat([_sim(df[c]) for c in colunas], axis=1)
    return sim.sum(axis=1, min_count=1)