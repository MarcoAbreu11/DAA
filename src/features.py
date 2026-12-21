"""Feature engineering — DAA 2026/27 (E2).

Requer o data_prep v2 (escalas já convertidas em números).

Uso:
    from src.features import add_features
    X, y, X_test, pid = load_xy()
    X_fe = add_features(X)
    X_test_fe = add_features(X_test)

Regras:
- Só transformações LINHA A LINHA (usam apenas os dados da própria pessoa):
  nada é aprendido com a amostra, por isso não há leakage e pode ser aplicada antes do CV.
- As features novas têm o prefixo FE_.
- O parâmetro `grupos` liga/desliga cada grupo (ablação).
- Os pressupostos sobre os valores de entrada são verificados (_confirmar_valores): se o
  data_prep mudar, o código para com uma mensagem clara em vez de dar resultados errados.
"""

import pandas as pd

VERSION_FE = "f1"

# Todos os grupos implementados (usar com grupos=... para testar).
GRUPOS_DISPONIVEIS = ("imc", "doencas", "doencas_sem_alergia", "atividade",
                      "tabaco", "tabaco_proxy", "limitacoes", "limitacoes_55", "alcool", "phq8")

# Grupos por defeito = os que passaram a ablação (regra: Δ > 0 e ≥ 4/5 folds num
# modelo, sem piorar o outro > 0,002). PRELIMINAR (v1, 29/11): revisto na v2.
GRUPOS = ("doencas",)

# Features derivadas de variáveis que substituem a idade.
# Usar SÓ no Kaggle; excluir da análise de anomalias (decisão do grupo, 29/11).
FE_PROXIES_IDADE = ["FE_ANOS_A_FUMAR", "FE_PC_HA_SCORE"]

DOENCAS = [f"CD1{letra}" for letra in "ABCDEFGHIJKLMNOP"]   # CD1A … CD1P
DOENCAS_SEM_ALERGIA = [c for c in DOENCAS if c != "CD1K"]

# Ponto médio de cada intervalo da PE3/PE5 em minutos por dia (mapa da v2).
# "3 horas ou mais" -> 180 (limite inferior).
MINUTOS_VALIDOS = {20, 45, 90, 150, 180}

# Escalas de dificuldade do bloco PL (0 = nenhuma … 3 = não consegue de todo).
# PL1 (óculos) e PL3 (aparelho auditivo) não são dificuldades: só identificam cegos e surdos.
PL_ESCALAS = ["PL2", "PL4", "PL5", "PL6", "PL7", "PL8", "PL9_tot"]
CEGO = "Cego (não consegue ver de todo)"
SURDO = "Surdo (surdez profunda)"

# Cuidados pessoais (PC1A–E) e tarefas domésticas/administrativas (HA1A–G), 0–3.
# Só perguntadas a quem tem 55+ anos (decisão D2): grupo SÓ para o modo kaggle.
# "Nunca fez a tarefa" (HA1x_NT) vem como NaN da v2 e fica fora da soma (desconhecido).
PC_HA_ESCALAS = [f"PC1{l}" for l in "ABCDE"] + [f"HA1{l}" for l in "ABCDEFG"]

# Bebidas por dia (AL3/AL5): ponto médio de cada intervalo (mapa da v2).
BEBIDAS_VALIDAS = {0, 1, 2, 3, 4.5, 7.5, 12.5, 16}

# PHQ-8: 8 perguntas de sintomas depressivos (0 = nunca … 3 = quase todos os dias).
MH_ESCALAS = [f"MH1{l}" for l in "ABCDEFGH"]

def _confirmar_valores(df: pd.DataFrame, colunas, validos) -> None:
    """Para com um erro claro se alguma coluna tiver valores fora de `validos` (NaN é permitido)."""
    for c in colunas:
        fora = set(df[c].dropna().unique()) - set(validos)
        if fora:
            raise ValueError(f"{c}: valores inesperados {sorted(float(v) for v in fora)}; esperava {sorted(validos)}. "
                             "O data_prep mudou?")


def _imc(df: pd.DataFrame) -> pd.Series:
    """IMC = peso (kg) / altura (m)². NaN se faltar a altura ou o peso."""
    altura_m = df["BM1"] / 100
    return df["BM2"] / altura_m ** 2


def _n_doencas(df: pd.DataFrame, colunas: list) -> pd.Series:
    """N.º de doenças crónicas com 'Sim' (1). NaN só se faltarem todas as respostas."""
    _confirmar_valores(df, colunas, {0, 1})
    return df[colunas].sum(axis=1, min_count=1)


def _semanal(dias: pd.Series, minutos: pd.Series) -> pd.Series:
    """Minutos por semana. Regra do filtro: 0 dias -> 0 min; dias em falta -> NaN."""
    return (dias * minutos).where(dias != 0, 0.0)

def _alguma_vez(escala: pd.Series) -> pd.Series:
    """1 se a escala ordinal for > 0 (exposição ou uso), 0 se for 0 ('nunca'), NaN se em falta."""
    return (escala > 0).astype(float).where(escala.notna())

def _escalas_pl(df: pd.DataFrame) -> pd.DataFrame:
    """As 7 escalas de dificuldade, com cegos e surdos no pior caso (3).
    O 'Não aplicável' da PL2/PL4 corresponde exatamente a cegos/surdos (verificado);
    o da PL5 (7 casos) fica NaN, por não haver evidência do valor."""
    _confirmar_valores(df, PL_ESCALAS, range(4))
    esc = df[PL_ESCALAS].copy()
    esc["PL2"] = esc["PL2"].where(df["PL1"] != CEGO, 3.0)
    esc["PL4"] = esc["PL4"].where(df["PL3"] != SURDO, 3.0)
    return esc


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
        _confirmar_valores(df, ["PE3", "PE5"], MINUTOS_VALIDOS)
        andar = _semanal(df["PE2"], df["PE3"])
        bicicleta = _semanal(df["PE4"], df["PE5"])
        desporto = df["PE7"].where(df["PE6"] != 0, 0.0)
        out["FE_MIN_ANDAR"] = andar
        out["FE_MIN_BICICLETA"] = bicicleta
        out["FE_MIN_DESPORTO"] = desporto
        out["FE_MIN_ATIVIDADE"] = andar + bicicleta + desporto

    if "tabaco" in grupos:
        _confirmar_valores(df, ["SK5"], range(5))   # 0 = nunca … 4 = diário ≥ 1 h
        _confirmar_valores(df, ["SK6"], range(4))   # 0 = nunca … 3 = diariamente
        estatuto = df["IN43"]
        out["FE_CIGARROS_DIA"] = (df["SK2"]
                                  .where(estatuto == "Fuma diariamente", 0.0)
                                  .where(estatuto.notna()))
        out["FE_FUMOU_ALGUMA_VEZ"] = (estatuto != "Não fuma").astype(float).where(estatuto.notna())
        out["FE_FUMO_PASSIVO"] = _alguma_vez(df["SK5"])
        out["FE_CIG_ELETRONICO"] = _alguma_vez(df["SK6"])

    if "tabaco_proxy" in grupos:
        if "IN45" not in df.columns:
            raise ValueError("O grupo 'tabaco_proxy' usa a IN45, que não existe no modo "
                             "'anomalias' (decisão D1). Usar este grupo só no modo 'kaggle'.")
        ex_fumador = df["IN43"] == "Já fumou, mas atualmente não fuma"
        anos = df["IN45"] - df["IN47"]
        anos = anos.where(anos >= 0)                 # IN45 < IN47 é incoerente -> NaN
        out["FE_ANOS_A_FUMAR"] = anos.where(ex_fumador, 0.0).where(df["IN43"].notna())

    if "limitacoes" in grupos:
        esc = _escalas_pl(df)
        out["FE_PL_SCORE"] = esc.sum(axis=1, min_count=1)

    if "limitacoes_55" in grupos:
        em_falta = [c for c in PC_HA_ESCALAS if c not in df.columns]
        if em_falta:
            raise ValueError("O grupo 'limitacoes_55' usa as PC1/HA1, perguntadas só a quem tem "
                             "55+ anos, que não existem no modo 'anomalias' (decisão D2). "
                             "Usar este grupo só no modo 'kaggle'.")
        _confirmar_valores(df, PC_HA_ESCALAS, range(4))
        # < 55 anos: nenhuma resposta -> NaN (min_count=1). O pipeline imputa com a
        # mediana, que é 0 (55% dos 55+ têm 0): verificado a 21/12.
        out["FE_PC_HA_SCORE"] = df[PC_HA_ESCALAS].sum(axis=1, min_count=1)

    if "alcool" in grupos:
        _confirmar_valores(df, ["AL1"], range(8))              # 0 = nunca/deixou … 7 = diário
        _confirmar_valores(df, ["AL2"], range(5))              # dias de 2.ª a 5.ª
        _confirmar_valores(df, ["AL4"], range(4))              # dias de 6.ª a domingo
        _confirmar_valores(df, ["AL3", "AL5"], BEBIDAS_VALIDAS)
        semana_util = _semanal(df["AL2"], df["AL3"])
        fim_semana = _semanal(df["AL4"], df["AL5"])
        total = semana_util + fim_semana
        # AL1 < 4 (bebe menos de 1×/semana ou nunca): numa semana habitual não bebe -> 0.
        bebe_semanal = df["AL1"] >= 4
        out["FE_ALCOOL_SEMANA"] = total.where(bebe_semanal, 0.0).where(df["AL1"].notna())
        # Proporção ao fim de semana: só definida para quem bebe semanalmente (total > 0);
        # nos restantes fica NaN (divisão por zero) e é imputada no pipeline. Limitação documentada.
        out["FE_ALCOOL_PROP_FIM"] = (fim_semana / total).where(total > 0)

    if "phq8" in grupos:
        _confirmar_valores(df, MH_ESCALAS, range(4))
        respondidas = df[MH_ESCALAS].notna().sum(axis=1)
        # Pontuação 0–24. Com 6 ou 7 respostas, estima o total (média × 8) em vez de
        # somar só as respondidas, que subestimaria. Com menos de 6 → NaN.
        out["FE_PHQ8"] = (df[MH_ESCALAS].mean(axis=1) * 8).where(respondidas >= 6)

    return out

