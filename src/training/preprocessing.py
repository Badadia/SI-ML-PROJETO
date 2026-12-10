"""Módulo de limpeza, análise exploratória e pré-processamento (Fase 1)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
BINARY_NUMERIC_FEATURES = ["SeniorCitizen"]
CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]
ALL_FEATURES = NUMERIC_FEATURES + BINARY_NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "Churn"


@dataclass
class DatasetBundle:
    """Agrupa dados divididos, pré-processador e estatísticas da etapa de limpeza."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    preprocessor: ColumnTransformer
    feature_schema: dict[str, Any]
    eda_summary: dict[str, Any]


def load_and_clean_data(raw_csv_path: Path, processed_csv_path: Path | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Carrega o dataset bruto, trata valores nulos/duplicados e converte tipos."""
    df_raw = pd.read_csv(raw_csv_path)
    initial_rows = len(df_raw)

    df = df_raw.copy()
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    # TotalCharges possui strings em branco (" ") em clientes com tenure == 0
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    nulls_before = int(df.isna().sum().sum())
    null_details = {col: int(cnt) for col, cnt in df.isna().sum().items() if cnt > 0}

    df = df.dropna().reset_index(drop=True)
    duplicates_removed = int(df.duplicated().sum())
    if duplicates_removed > 0:
        df = df.drop_duplicates().reset_index(drop=True)

    df[TARGET_COLUMN] = df[TARGET_COLUMN].map({"No": 0, "Yes": 1}).astype(int)

    if processed_csv_path is not None:
        processed_csv_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(processed_csv_path, index=False)

    churn_counts = df[TARGET_COLUMN].value_counts().to_dict()
    eda_summary = {
        "initial_rows": initial_rows,
        "final_rows": len(df),
        "rows_removed_nulls": initial_rows - len(df) - duplicates_removed,
        "nulls_before_cleaning": nulls_before,
        "null_details": null_details,
        "duplicates_removed": duplicates_removed,
        "target_distribution": {
            "No (0)": int(churn_counts.get(0, 0)),
            "Yes (1)": int(churn_counts.get(1, 0)),
        },
        "churn_rate_pct": round(float(df[TARGET_COLUMN].mean() * 100), 2),
        "num_features_raw": len(ALL_FEATURES),
    }
    return df, eda_summary


def generate_eda_charts(df: pd.DataFrame, reports_dir: Path) -> None:
    """Gera gráficos exploratórios essenciais para contextualizar o problema."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    churn_labels = df[TARGET_COLUMN].map({0: "Não (Permaneceu)", 1: "Sim (Cancelou)"})
    sns.countplot(x=churn_labels, hue=churn_labels, palette=["#2E86AB", "#D9534F"], legend=False, ax=axes[0])
    axes[0].set_title("Distribuição da Variável Alvo (Churn)")
    axes[0].set_xlabel("Status do Cliente")
    axes[0].set_ylabel("Quantidade de Clientes")
    for container in axes[0].containers:
        axes[0].bar_label(container)

    contract_churn = pd.crosstab(df["Contract"], df[TARGET_COLUMN], normalize="index") * 100
    contract_churn.plot(kind="bar", stacked=True, color=["#2E86AB", "#D9534F"], ax=axes[1])
    axes[1].set_title("Taxa de Churn (%) por Tipo de Contrato")
    axes[1].set_xlabel("Tipo de Contrato")
    axes[1].set_ylabel("Percentual (%)")
    axes[1].legend(["Permaneceu (0)", "Cancelou (1)"], loc="upper right")
    axes[1].tick_params(axis="x", rotation=15)

    plt.tight_layout()
    plt.savefig(reports_dir / "eda_overview.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def build_preprocessor() -> ColumnTransformer:
    """Cria transformador com padronização numérica e One-Hot Encoding categórico."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("bin", "passthrough", BINARY_NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )


def extract_feature_schema(df: pd.DataFrame) -> dict[str, Any]:
    """Extrai opções válidas e faixas numéricas para alimentar a interface web."""
    numeric_ranges = {}
    for col in NUMERIC_FEATURES:
        numeric_ranges[col] = {
            "min": float(df[col].min()),
            "max": float(df[col].max()),
            "median": float(df[col].median()),
            "mean": round(float(df[col].mean()), 2),
        }

    categorical_options = {
        col: sorted(df[col].dropna().unique().tolist()) for col in CATEGORICAL_FEATURES
    }
    return {
        "numeric_features": NUMERIC_FEATURES,
        "binary_numeric_features": BINARY_NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_ranges": numeric_ranges,
        "categorical_options": categorical_options,
    }


def prepare_dataset_bundle(
    raw_csv_path: Path,
    processed_csv_path: Path,
    reports_dir: Path,
    test_size: float = 0.2,
    random_state: int = 42,
) -> DatasetBundle:
    """Executa toda a Fase 1: limpeza, EDA, divisão 80/20 estratificada e pipeline."""
    df, eda_summary = load_and_clean_data(raw_csv_path, processed_csv_path)
    generate_eda_charts(df, reports_dir)

    X = df[ALL_FEATURES]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    eda_summary["train_rows"] = len(X_train)
    eda_summary["test_rows"] = len(X_test)

    return DatasetBundle(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        preprocessor=build_preprocessor(),
        feature_schema=extract_feature_schema(df),
        eda_summary=eda_summary,
    )
