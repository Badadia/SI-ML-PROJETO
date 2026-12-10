"""Interface Web em Streamlit para predição de Churn em tempo real (Fase 4).

Este módulo é totalmente desacoplado do treinamento: ele consome apenas os
pipelines serializados (.joblib), os metadados (.json) e os relatórios (.csv/.png).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parents[2]
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

TRANSLATIONS = {
    "gender": {"Female": "Feminino", "Male": "Masculino"},
    "Yes_No": {"Yes": "Sim", "No": "Não"},
    "MultipleLines": {
        "No": "Não",
        "Yes": "Sim",
        "No phone service": "Sem serviço telefônico",
    },
    "InternetService": {
        "DSL": "DSL",
        "Fiber optic": "Fibra Óptica",
        "No": "Sem Internet",
    },
    "InternetAddon": {
        "No": "Não",
        "Yes": "Sim",
        "No internet service": "Sem serviço de internet",
    },
    "Contract": {
        "Month-to-month": "Mensal (Sem fidelidade)",
        "One year": "Anual (1 ano)",
        "Two year": "Bienal (2 anos)",
    },
    "PaymentMethod": {
        "Electronic check": "Cheque eletrônico",
        "Mailed check": "Cheque enviado",
        "Bank transfer (automatic)": "Transferência automática",
        "Credit card (automatic)": "Cartão de crédito automático",
    },
}


@st.cache_resource
def load_artifacts() -> tuple[dict[str, Any], dict[str, Any]]:
    """Carrega metadados e pipelines treinados uma única vez em cache."""
    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            "Metadados dos modelos não encontrados. Execute 'src/training/train_and_evaluate.py' primeiro."
        )

    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    models = {}
    for model_name, filename in metadata["model_files"].items():
        models[model_name] = joblib.load(MODELS_DIR / filename)
    return metadata, models


def format_option(category_key: str, raw_value: str) -> str:
    """Retorna rótulo amigável em português preservando o valor original para o modelo."""
    mapping = TRANSLATIONS.get(category_key, {})
    return mapping.get(raw_value, raw_value)


def render_prediction_tab(metadata: dict[str, Any], models: dict[str, Any]) -> None:
    """Renderiza o formulário de simulação em tempo real do usuário final."""
    st.subheader("Simulador de Risco de Cancelamento (Churn)")
    st.caption(
        "Insira os dados do cliente abaixo para simular a classificação em tempo real "
        "utilizando os modelos treinados e serializados."
    )

    schema = metadata["feature_schema"]
    ranges = schema["numeric_ranges"]
    options = schema["categorical_options"]

    selected_model_name = st.selectbox(
        "Modelo principal para exibir o diagnóstico:",
        list(models.keys()),
        index=list(models.keys()).index("XGBoost (Extra)") if "XGBoost (Extra)" in models else 0,
    )

    with st.form("churn_prediction_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**1. Perfil do Cliente**")
            gender = st.selectbox(
                "Gênero",
                options["gender"],
                format_func=lambda x: format_option("gender", x),
            )
            senior_label = st.selectbox("Idoso (65+ anos)?", ["Não", "Sim"])
            senior_citizen = 1 if senior_label == "Sim" else 0
            partner = st.selectbox(
                "Possui parceiro(a)?",
                options["Partner"],
                format_func=lambda x: format_option("Yes_No", x),
            )
            dependents = st.selectbox(
                "Possui dependentes?",
                options["Dependents"],
                format_func=lambda x: format_option("Yes_No", x),
            )
            tenure = st.slider(
                "Tempo de contrato (meses)",
                min_value=int(ranges["tenure"]["min"]),
                max_value=int(ranges["tenure"]["max"]),
                value=12,
            )

        with col2:
            st.markdown("**2. Serviços Contratados**")
            phone_service = st.selectbox(
                "Serviço de Telefonia",
                options["PhoneService"],
                format_func=lambda x: format_option("Yes_No", x),
            )
            multiple_lines = st.selectbox(
                "Múltiplas Linhas",
                options["MultipleLines"],
                format_func=lambda x: format_option("MultipleLines", x),
            )
            internet_service = st.selectbox(
                "Tipo de Internet",
                options["InternetService"],
                format_func=lambda x: format_option("InternetService", x),
            )
            online_security = st.selectbox(
                "Segurança Online",
                options["OnlineSecurity"],
                format_func=lambda x: format_option("InternetAddon", x),
            )
            online_backup = st.selectbox(
                "Backup Online",
                options["OnlineBackup"],
                format_func=lambda x: format_option("InternetAddon", x),
            )
            device_protection = st.selectbox(
                "Proteção de Dispositivo",
                options["DeviceProtection"],
                format_func=lambda x: format_option("InternetAddon", x),
            )

        with col3:
            st.markdown("**3. Suporte, Streaming e Fatura**")
            tech_support = st.selectbox(
                "Suporte Técnico",
                options["TechSupport"],
                format_func=lambda x: format_option("InternetAddon", x),
            )
            streaming_tv = st.selectbox(
                "Streaming TV",
                options["StreamingTV"],
                format_func=lambda x: format_option("InternetAddon", x),
            )
            streaming_movies = st.selectbox(
                "Streaming Filmes",
                options["StreamingMovies"],
                format_func=lambda x: format_option("InternetAddon", x),
            )
            contract = st.selectbox(
                "Tipo de Contrato",
                options["Contract"],
                format_func=lambda x: format_option("Contract", x),
            )
            paperless_billing = st.selectbox(
                "Fatura Digital",
                options["PaperlessBilling"],
                format_func=lambda x: format_option("Yes_No", x),
            )
            payment_method = st.selectbox(
                "Forma de Pagamento",
                options["PaymentMethod"],
                format_func=lambda x: format_option("PaymentMethod", x),
            )
            monthly_charges = st.number_input(
                "Mensalidade (R$/USD)",
                min_value=float(ranges["MonthlyCharges"]["min"]),
                max_value=float(ranges["MonthlyCharges"]["max"]),
                value=70.0,
                step=1.0,
            )
            total_charges = st.number_input(
                "Total Cobrado Acumulado",
                min_value=0.0,
                max_value=float(ranges["TotalCharges"]["max"]) * 1.2,
                value=round(float(tenure * monthly_charges), 2),
                step=10.0,
            )

        submitted = st.form_submit_button("Realizar Predição", type="primary", use_container_width=True)

    if submitted:
        input_df = pd.DataFrame(
            [
                {
                    "tenure": tenure,
                    "MonthlyCharges": monthly_charges,
                    "TotalCharges": total_charges,
                    "SeniorCitizen": senior_citizen,
                    "gender": gender,
                    "Partner": partner,
                    "Dependents": dependents,
                    "PhoneService": phone_service,
                    "MultipleLines": multiple_lines,
                    "InternetService": internet_service,
                    "OnlineSecurity": online_security,
                    "OnlineBackup": online_backup,
                    "DeviceProtection": device_protection,
                    "TechSupport": tech_support,
                    "StreamingTV": streaming_tv,
                    "StreamingMovies": streaming_movies,
                    "Contract": contract,
                    "PaperlessBilling": paperless_billing,
                    "PaymentMethod": payment_method,
                }
            ]
        )

        primary_model = models[selected_model_name]
        pred_class = int(primary_model.predict(input_df)[0])
        pred_proba = float(primary_model.predict_proba(input_df)[0][1])

        st.divider()
        res_col1, res_col2 = st.columns([2, 1])
        with res_col1:
            if pred_class == 1:
                st.error(
                    f"**Resultado ({selected_model_name}): ALTO RISCO DE CHURN (Vai Cancelar)**\n\n"
                    f"Probabilidade estimada de cancelamento: **{pred_proba * 100:.1f}%**."
                )
            else:
                st.success(
                    f"**Resultado ({selected_model_name}): BAIXO RISCO (Cliente Deve Permanecer)**\n\n"
                    f"Probabilidade estimada de cancelamento: **{pred_proba * 100:.1f}%**."
                )
        with res_col2:
            st.metric("Probabilidade de Churn", f"{pred_proba * 100:.1f}%")
            st.progress(min(max(pred_proba, 0.0), 1.0))

        st.markdown("**Comparação instantânea entre todos os modelos treinados:**")
        comp_rows = []
        for name, model in models.items():
            cls_pred = int(model.predict(input_df)[0])
            prob = float(model.predict_proba(input_df)[0][1])
            comp_rows.append(
                {
                    "Modelo": name,
                    "Classificação": "Cancelamento (Churn)" if cls_pred == 1 else "Permanência",
                    "Probabilidade de Churn": f"{prob * 100:.2f}%",
                }
            )
        st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)


def render_metrics_tab(metadata: dict[str, Any]) -> None:
    """Exibe os resultados científicos, matrizes de confusão, curvas ROC e experimentos."""
    st.subheader("Análise Científica e Avaliação dos Modelos (Conjunto de Teste - 20%)")

    eda = metadata["eda_summary"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Registros Brutos", eda["initial_rows"])
    m2.metric("Registros Limpos", eda["final_rows"])
    m3.metric("Treino / Teste", f"{eda['train_rows']} / {eda['test_rows']}")
    m4.metric("Taxa de Churn", f"{eda['churn_rate_pct']}%")

    metrics_csv = REPORTS_DIR / "metrics_comparison.csv"
    if metrics_csv.exists():
        st.markdown("### Tabela Comparativa de Métricas")
        st.dataframe(pd.read_csv(metrics_csv), use_container_width=True, hide_index=True)

    st.markdown("### Melhores Hiperparâmetros Encontrados")
    st.json(metadata["best_params"])

    chart_pairs = [
        ("confusion_matrices.png", "Matrizes de Confusão por Modelo"),
        ("roc_curves.png", "Curvas ROC e AUC-ROC"),
        ("metrics_comparison.png", "Comparativo Visual de Métricas"),
        ("knn_tuning.png", "Experimento KNN: Variação de K e Distância (Euclidiana vs Manhattan)"),
        ("decision_tree_overfitting.png", "Experimento Árvore de Decisão: Impacto de max_depth (Overfitting)"),
        ("top_features.png", "Variáveis Mais Relevantes (XGBoost)"),
        ("eda_overview.png", "Análise Exploratória: Distribuição de Churn e Contratos"),
    ]
    for filename, title in chart_pairs:
        img_path = REPORTS_DIR / filename
        if img_path.exists():
            st.markdown(f"#### {title}")
            st.image(str(img_path), use_container_width=True)


def render_about_tab() -> None:
    """Explica a arquitetura do projeto e os algoritmos utilizados (incluindo o Extra)."""
    st.subheader("Arquitetura e Algoritmos do Projeto")
    st.markdown(
        """
        ### Separação de Conceitos
        - **Pré-processamento e Treino (`src/training/`):** Limpeza de nulos (`TotalCharges`), remoção de `customerID` e duplicados, `OneHotEncoder`, `StandardScaler` e divisão estratificada `80/20`. Os pipelines completos são salvos em `models/*.joblib`.
        - **Deployment / Interface (`src/app/app.py`):** Carrega apenas os modelos já treinados para realizar inferência em tempo real, sem re-treinar a cada requisição.

        ### Algoritmos Utilizados
        1. **KNN (K-Nearest Neighbors):** Classifica um cliente comparando-o aos *K* vizinhos mais próximos no espaço padronizado. Foram testados valores de `K` (`3, 5, 7, 9, 11, 15`) com distância **Euclidiana** e **Manhattan**.
        2. **Árvore de Decisão (Decision Tree):** Cria regras hierárquicas de decisão (*se-então*). Foi analisado o impacto de `max_depth` para controlar *overfitting* entre treino e teste.
        3. **EXTRA (+1,0 ponto) — XGBoost (Extreme Gradient Boosting):** Algoritmo avançado de *ensemble* não estudado em sala. Diferente do Random Forest (que treina árvores independentes em paralelo via *bagging*), o **XGBoost** treina árvores rasas **em sequência (boosting)**, onde cada nova árvore corrige os erros residuais das anteriores aplicando regularização (`reg_lambda`) para evitar *overfitting*.
        """
    )


def main() -> None:
    st.set_page_config(
        page_title="Sistema Inteligente de Classificação - Churn",
        page_icon="📊",
        layout="wide",
    )
    st.title("📊 Sistema Inteligente de Classificação — Previsão de Churn")
    st.markdown(
        "Projeto Prático de Aprendizagem de Máquina (IFPE - ADS) | "
        "**KNN • Árvore de Decisão • XGBoost (Extra)**"
    )

    try:
        metadata, models = load_artifacts()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    tab1, tab2, tab3 = st.tabs(
        ["🔮 Predição em Tempo Real", "📈 Métricas & Análise Científica", "🧠 Algoritmos & Arquitetura"]
    )
    with tab1:
        render_prediction_tab(metadata, models)
    with tab2:
        render_metrics_tab(metadata)
    with tab3:
        render_about_tab()


if __name__ == "__main__":
    main()
