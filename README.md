# Sistema Inteligente de Classificação — Previsão de Churn

Projeto Prático da disciplina de Aprendizagem de Máquina (IFPE — ADS).  
O sistema resolve um problema real de **classificação binária** (*Telco Customer Churn* — previsão de cancelamento de clientes de telecomunicações) comparando **KNN**, **Árvore de Decisão** e o algoritmo **EXTRA (+1,0 ponto): XGBoost**.

---

## Estrutura do Projeto (Separação de Conceitos)

```text
SI/
├── data/
│   ├── raw/telco_churn.csv             # Base original (IBM / Kaggle Telco Customer Churn)
│   └── processed/telco_churn_clean.csv # Base após limpeza de nulos e duplicados
├── docs/
│   └── roteiro_apresentacao.md         # Guia completo para apresentação em vídeo
├── models/
│   ├── knn_pipeline.joblib             # Pipeline KNN (pré-processador + classificador)
│   ├── decision_tree_pipeline.joblib   # Pipeline Árvore de Decisão
│   ├── xgboost_pipeline.joblib         # Pipeline XGBoost (Extra)
│   └── model_metadata.json             # Esquema de features, parâmetros e métricas
├── reports/
│   ├── eda_overview.png
│   ├── knn_tuning.png / knn_experiments.csv
│   ├── decision_tree_overfitting.png / decision_tree_experiments.csv
│   ├── confusion_matrices.png
│   ├── roc_curves.png
│   ├── metrics_comparison.png / metrics_comparison.csv
│   └── top_features.png
├── src/
│   ├── training/
│   │   ├── preprocessing.py            # Fase 1: limpeza, encoding, padronização e split 80/20
│   │   └── train_and_evaluate.py       # Fases 2, 3 e Extra: experimentos, métricas e artefatos
│   └── app/
│       └── app.py                      # Fase 4: interface web Streamlit (somente inferência)
├── requirements.txt
└── .gitignore
```

---

## Como Executar

### 1. Ativar ambiente virtual e instalar dependências (caso necessário)
```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Executar o pipeline de treinamento e avaliação (Fases 1, 2 e 3)
```powershell
.\.venv\Scripts\python.exe src\training\train_and_evaluate.py
```

### 3. Iniciar a interface web em tempo real (Fase 4)
```powershell
.\.venv\Scripts\streamlit.exe run src\app\app.py
```
Acesse no navegador o endereço exibido no terminal (por padrão `http://localhost:8501`).
