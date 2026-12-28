# DAA 2026/27: previsão do grupo etário e anomalias de perfil

**Modelo final (Kaggle):** 0,3 MLP ordinal + 0,4 XGBoost + 0,3 RF, com suavização de 30%, data_prep v2. Macro F1: 0,5055 (CV de 5 folds numa divisão nova, seed 99). Kaggle: 0,50.
**Anomalias:** XGBoost no modo "anomalias". Macro F1 no CV: 0,3963 (média de 3 seeds).

## Instalação
```bash
conda create -n daa python=3.11
conda activate daa
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```
Colocar `train.csv` e `test_X.csv` na pasta `data/` (não vai para o repositório).

## Reproduzir (a partir da raiz do repositório)
```bash
python -m src.train_final mlpord_xgb_rf                      # modelo e submissão final
python -m notebooks.E3_16_teste_final_seed99                 # CV do modelo final (apagar antes oof/seed99/ para treinar de novo)
python -m src.train_final xgb                                # XGBoost sozinho
python -m src.train_final xgb --seeds 0 1 2                  # CV, modo kaggle
python -m src.train_final xgb --modo anomalias --seeds 0 1 2 # CV, modo anomalias
python -m notebooks.E1_07_tabela_resultados                  # tabela global
python -m notebooks.E4_04_anomalias_finais                   # anomalias
```

## Estrutura
- `src/`: preparação dos dados, avaliação, features e treino final
- `notebooks/`: experiências de cada elemento (E1 a E4)
- `oof/`: previsões fora do fold; `submissions/`: ficheiros do Kaggle
- `figures/`, `tuning/`: tabelas, gráficos e grelhas
- `REGISTO.md`: resultados; `DECISOES.md`: decisões do grupo
