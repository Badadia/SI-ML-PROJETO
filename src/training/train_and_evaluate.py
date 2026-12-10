"""Módulo de modelagem, experimentação, avaliação e persistência (Fases 2, 3 e Extra)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from preprocessing import DatasetBundle, prepare_dataset_bundle

BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "telco_churn.csv"
PROCESSED_DATA_PATH = BASE_DIR / "data" / "processed" / "telco_churn_clean.csv"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"


def evaluate_classifier(pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, Any]:
    """Calcula todas as métricas obrigatórias da Fase 3."""
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred)
    fpr, tpr, _ = roc_curve(y_test, y_proba)

    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
        "confusion_matrix": cm.tolist(),
        "roc_curve": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
    }


def run_knn_experiments(bundle: DatasetBundle) -> tuple[Pipeline, pd.DataFrame, dict[str, Any]]:
    """Testa diferentes valores de K e métricas de distância (Euclidiana vs Manhattan)."""
    k_values = [3, 5, 7, 9, 11, 15]
    metrics = ["euclidean", "manhattan"]
    records = []

    best_score = -1.0
    best_pipeline = None
    best_params: dict[str, Any] = {}

    for metric in metrics:
        for k in k_values:
            pipe = Pipeline(
                steps=[
                    ("preprocessor", clone(bundle.preprocessor)),
                    ("classifier", KNeighborsClassifier(n_neighbors=k, metric=metric)),
                ]
            )
            pipe.fit(bundle.X_train, bundle.y_train)
            res = evaluate_classifier(pipe, bundle.X_test, bundle.y_test)
            records.append(
                {
                    "k": k,
                    "metric": metric,
                    "accuracy": res["accuracy"],
                    "precision": res["precision"],
                    "recall": res["recall"],
                    "f1_score": res["f1_score"],
                    "roc_auc": res["roc_auc"],
                }
            )
            # Critério balanceado para seleção: ROC-AUC + F1
            composite = (res["roc_auc"] + res["f1_score"]) / 2.0
            if composite > best_score:
                best_score = composite
                best_pipeline = pipe
                best_params = {"n_neighbors": k, "metric": metric}

    exp_df = pd.DataFrame(records)
    exp_df.to_csv(REPORTS_DIR / "knn_experiments.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.lineplot(data=exp_df, x="k", y="f1_score", hue="metric", marker="o", ax=axes[0])
    axes[0].set_title("KNN: F1-Score por Valor de K e Distância")
    axes[0].set_xlabel("Número de Vizinhos (K)")
    axes[0].set_ylabel("F1-Score (Teste)")
    axes[0].set_xticks(k_values)

    sns.lineplot(data=exp_df, x="k", y="roc_auc", hue="metric", marker="s", ax=axes[1])
    axes[1].set_title("KNN: AUC-ROC por Valor de K e Distância")
    axes[1].set_xlabel("Número de Vizinhos (K)")
    axes[1].set_ylabel("AUC-ROC (Teste)")
    axes[1].set_xticks(k_values)

    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "knn_tuning.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    assert best_pipeline is not None
    return best_pipeline, exp_df, best_params


def run_decision_tree_experiments(bundle: DatasetBundle) -> tuple[Pipeline, pd.DataFrame, dict[str, Any]]:
    """Avalia o impacto da profundidade máxima (max_depth) no overfitting."""
    depths: list[int | None] = [2, 3, 4, 5, 6, 8, 10, 15, None]
    records = []

    best_score = -1.0
    best_pipeline = None
    best_params: dict[str, Any] = {}

    for depth in depths:
        pipe = Pipeline(
            steps=[
                ("preprocessor", clone(bundle.preprocessor)),
                (
                    "classifier",
                    DecisionTreeClassifier(max_depth=depth, random_state=42),
                ),
            ]
        )
        pipe.fit(bundle.X_train, bundle.y_train)

        train_pred = pipe.predict(bundle.X_train)
        train_acc = round(float(accuracy_score(bundle.y_train, train_pred)), 4)
        train_f1 = round(float(f1_score(bundle.y_train, train_pred, zero_division=0)), 4)

        test_res = evaluate_classifier(pipe, bundle.X_test, bundle.y_test)
        depth_label = "Sem limite" if depth is None else str(depth)
        records.append(
            {
                "max_depth": depth_label,
                "train_accuracy": train_acc,
                "test_accuracy": test_res["accuracy"],
                "train_f1": train_f1,
                "test_f1": test_res["f1_score"],
                "test_precision": test_res["precision"],
                "test_recall": test_res["recall"],
                "test_roc_auc": test_res["roc_auc"],
            }
        )

        composite = (test_res["roc_auc"] + test_res["f1_score"]) / 2.0
        if composite > best_score:
            best_score = composite
            best_pipeline = pipe
            best_params = {"max_depth": depth}

    exp_df = pd.DataFrame(records)
    exp_df.to_csv(REPORTS_DIR / "decision_tree_experiments.csv", index=False)

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    x_pos = np.arange(len(exp_df))
    ax.plot(x_pos, exp_df["train_accuracy"], marker="o", label="Acurácia Treino", color="#2E86AB")
    ax.plot(x_pos, exp_df["test_accuracy"], marker="s", label="Acurácia Teste", color="#D9534F")
    ax.plot(x_pos, exp_df["test_f1"], marker="^", linestyle="--", label="F1-Score Teste", color="#2CA02C")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(exp_df["max_depth"])
    ax.set_title("Árvore de Decisão: Impacto de max_depth (Análise de Overfitting)")
    ax.set_xlabel("Profundidade Máxima (max_depth)")
    ax.set_ylabel("Pontuação")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "decision_tree_overfitting.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    assert best_pipeline is not None
    return best_pipeline, exp_df, best_params


def train_extra_xgboost(bundle: DatasetBundle) -> tuple[Pipeline, dict[str, Any]]:
    """Treina o algoritmo EXTRA (XGBoost - Gradient Boosting regularizado)."""
    params = {
        "n_estimators": 150,
        "max_depth": 4,
        "learning_rate": 0.06,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "reg_lambda": 1.5,
        "random_state": 42,
        "eval_metric": "logloss",
    }
    pipe = Pipeline(
        steps=[
            ("preprocessor", clone(bundle.preprocessor)),
            ("classifier", XGBClassifier(**params)),
        ]
    )
    pipe.fit(bundle.X_train, bundle.y_train)
    return pipe, params


def plot_confusion_matrices(results: dict[str, dict[str, Any]]) -> None:
    """Plota as matrizes de confusão lado a lado."""
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 4.2))
    if len(results) == 1:
        axes = [axes]

    for ax, (name, metrics) in zip(axes, results.items()):
        cm = np.array(metrics["confusion_matrix"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Permaneceu (0)", "Cancelou (1)"],
            yticklabels=["Permaneceu (0)", "Cancelou (1)"],
            ax=ax,
        )
        ax.set_title(f"Matriz de Confusão\n{name}")
        ax.set_xlabel("Previsto")
        ax.set_ylabel("Real")

    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "confusion_matrices.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_roc_curves(results: dict[str, dict[str, Any]]) -> None:
    """Plota as curvas ROC sobrepostas para comparar discriminação dos modelos."""
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    colors = ["#1F77B4", "#FF7F0E", "#2CA02C"]

    for (name, metrics), color in zip(results.items(), colors):
        ax.plot(
            metrics["roc_curve"]["fpr"],
            metrics["roc_curve"]["tpr"],
            label=f"{name} (AUC = {metrics['roc_auc']:.4f})",
            linewidth=2.2,
            color=color,
        )

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Classificador Aleatório (AUC = 0.50)")
    ax.set_title("Curvas ROC Comparativas (Conjunto de Teste)")
    ax.set_xlabel("Taxa de Falsos Positivos (FPR)")
    ax.set_ylabel("Taxa de Verdadeiros Positivos (TPR / Recall)")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "roc_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_metrics_comparison(comparison_df: pd.DataFrame) -> None:
    """Plota gráfico de barras comparando todas as métricas por modelo."""
    melted = comparison_df.melt(
        id_vars="Modelo",
        value_vars=["Acurácia", "Precisão", "Recall", "F1-Score", "AUC-ROC"],
        var_name="Métrica",
        value_name="Valor",
    )
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=melted, x="Métrica", y="Valor", hue="Modelo", ax=ax)
    ax.set_ylim(0, 1.0)
    ax.set_title("Comparação Final de Desempenho no Conjunto de Teste")
    ax.legend(title="Algoritmo", loc="upper right")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=8, padding=2)

    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "metrics_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_top_features(xgb_pipeline: Pipeline) -> list[dict[str, Any]]:
    """Extrai e plota as 12 variáveis mais importantes segundo o XGBoost."""
    preprocessor = xgb_pipeline.named_steps["preprocessor"]
    classifier = xgb_pipeline.named_steps["classifier"]
    feature_names = preprocessor.get_feature_names_out()
    importances = classifier.feature_importances_

    feat_df = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .head(12)
    )
    feat_df["feature_clean"] = (
        feat_df["feature"]
        .str.replace("num__", "", regex=False)
        .str.replace("bin__", "", regex=False)
        .str.replace("cat__", "", regex=False)
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=feat_df, x="importance", y="feature_clean", hue="feature_clean", palette="viridis", legend=False, ax=ax)
    ax.set_title("Top 12 Variáveis Mais Relevantes (XGBoost)")
    ax.set_xlabel("Importância Relativa")
    ax.set_ylabel("Variável")

    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "top_features.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    return feat_df[["feature_clean", "importance"]].to_dict(orient="records")


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("1/5 - Preparando dataset e executando pré-processamento...")
    bundle = prepare_dataset_bundle(RAW_DATA_PATH, PROCESSED_DATA_PATH, REPORTS_DIR)

    print("2/5 - Executando experimentos de KNN (K e distância)...")
    knn_pipe, _, knn_best_params = run_knn_experiments(bundle)

    print("3/5 - Executando experimentos de Árvore de Decisão (max_depth)...")
    dt_pipe, _, dt_best_params = run_decision_tree_experiments(bundle)

    print("4/5 - Treinando algoritmo EXTRA (XGBoost)...")
    xgb_pipe, xgb_params = train_extra_xgboost(bundle)

    models_map = {
        "KNN": knn_pipe,
        "Árvore de Decisão": dt_pipe,
        "XGBoost (Extra)": xgb_pipe,
    }
    params_map = {
        "KNN": knn_best_params,
        "Árvore de Decisão": dt_best_params,
        "XGBoost (Extra)": xgb_params,
    }

    print("5/5 - Avaliando métricas, gerando gráficos e salvando artefatos...")
    eval_results: dict[str, dict[str, Any]] = {}
    comparison_rows = []
    for name, pipe in models_map.items():
        metrics = evaluate_classifier(pipe, bundle.X_test, bundle.y_test)
        eval_results[name] = metrics
        comparison_rows.append(
            {
                "Modelo": name,
                "Acurácia": metrics["accuracy"],
                "Precisão": metrics["precision"],
                "Recall": metrics["recall"],
                "F1-Score": metrics["f1_score"],
                "AUC-ROC": metrics["roc_auc"],
            }
        )

    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv(REPORTS_DIR / "metrics_comparison.csv", index=False)

    plot_confusion_matrices(eval_results)
    plot_roc_curves(eval_results)
    plot_metrics_comparison(comparison_df)
    top_features = plot_top_features(xgb_pipe)

    model_files = {
        "KNN": "knn_pipeline.joblib",
        "Árvore de Decisão": "decision_tree_pipeline.joblib",
        "XGBoost (Extra)": "xgboost_pipeline.joblib",
    }
    for name, filename in model_files.items():
        joblib.dump(models_map[name], MODELS_DIR / filename)

    metadata = {
        "eda_summary": bundle.eda_summary,
        "feature_schema": bundle.feature_schema,
        "model_files": model_files,
        "best_params": params_map,
        "metrics_summary": {
            name: {k: v for k, v in vals.items() if k != "roc_curve"}
            for name, vals in eval_results.items()
        },
        "top_features": top_features,
    }
    with open(MODELS_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print("\n=== RESUMO DE MÉTRICAS NO TESTE ===")
    print(comparison_df.to_string(index=False))
    print("\nMelhores parâmetros:")
    for k, v in params_map.items():
        print(f" - {k}: {v}")


if __name__ == "__main__":
    main()
