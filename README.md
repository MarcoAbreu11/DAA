# DAA 2026/27: previsão do grupo etário e anomalias de perfil

**Modelo final proposto (Kaggle):** ensemble MLP + XGBoost, data_prep v2. Macro F1 no CV: 0,4922. Kaggle: 0,49.
**Anomalias:** XGBoost no modo "anomalias". Macro F1 no CV: 0,3952 (média de 3 seeds).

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
python -m src.train_final mlp_xgb                            # modelo e submissão final
python -m src.train_final mlp_xgb --seeds 42                 # CV do ensemble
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
