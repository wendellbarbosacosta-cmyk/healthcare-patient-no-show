#!/usr/bin/env python3
"""
Pipeline de Análise e Previsão de No-Show Hospitalar
Autor: Wendell Barbosa Costa — Portfólio de Ciência de Dados & Healthcare Analytics
Execução: python src/healthcare_pipeline.py --data data/healthcare_appointments_dataset.csv
"""

import argparse
import os
import sys
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Suporte seguro a UTF-8 no console Windows
if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

NUMERIC_FEATURES = [
    "patient_age",
    "chronic_condition",
    "lead_time_days",
    "confirmed_digital",
    "previous_no_shows",
    "consultation_value",
]

CATEGORICAL_FEATURES = [
    "specialty",
    "appointment_shift",
    "day_of_week",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def find_dataset_file(filepath: str) -> str:
    """Resolve o caminho do arquivo de dados em múltiplos locais comuns."""
    if os.path.exists(filepath):
        return filepath

    script_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join("data", filepath),
        os.path.join(script_dir, "..", "data", os.path.basename(filepath)),
        os.path.join(script_dir, "..", filepath),
        os.path.join(script_dir, filepath),
        os.path.join("..", "data", os.path.basename(filepath)),
    ]
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    return filepath


def load_and_preprocess(filepath: str) -> pd.DataFrame:
    """Carrega o dataset e exibe os indicadores globais de agendamentos clínicos."""
    resolved_path = find_dataset_file(filepath)
    print(f"[1/4] Carregando dados clínicos de '{resolved_path}'...")
    try:
        df = pd.read_csv(resolved_path)
    except FileNotFoundError:
        print(f"Erro: Arquivo '{filepath}' não foi encontrado.")
        sys.exit(1)

    total = len(df)
    no_shows = (df["attendance_status"] == "No-Show (Faltou)").sum()
    rate = (no_shows / total) * 100
    total_loss = df["opportunity_cost"].sum()

    print(f"      Consultas Cadastradas: {total:,}")
    print(f"      Taxa Média de No-Show: {rate:.2f}%")
    print(f"      Prejuízo Total em Horas Ociosas: R$ {total_loss:,.2f}")
    print(f"      Lead Time Médio de Espera: {df['lead_time_days'].mean():.1f} dias")
    return df


def build_preprocessor() -> ColumnTransformer:
    """Cria o pré-processador com padronização numérica e One-Hot Encoding categórico."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )


def evaluate_models(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, Pipeline], pd.DataFrame, pd.Series, str]:
    """Treina e compara Regressão Logística, Random Forest e Rede Neural MLP."""
    X = df[ALL_FEATURES].copy()
    y = (df["attendance_status"] == "No-Show (Faltou)").astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    candidates = {
        "Regressão Logística": LogisticRegression(
            random_state=42, class_weight="balanced", max_iter=1000
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=150, max_depth=6, random_state=42, class_weight="balanced"
        ),
        "Rede Neural (MLP)": MLPClassifier(
            hidden_layer_sizes=(32, 16),
            activation="relu",
            alpha=0.05,
            max_iter=500,
            early_stopping=True,
            n_iter_no_change=15,
            random_state=42,
        ),
    }

    rows = []
    fitted_models: Dict[str, Pipeline] = {}

    for name, estimator in candidates.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", estimator),
            ]
        )
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc").mean()
        pipe.fit(X_train, y_train)

        y_proba = pipe.predict_proba(X_test)[:, 1]
        y_pred = pipe.predict(X_test)

        rows.append(
            {
                "Modelo": name,
                "CV ROC-AUC (5-fold)": round(float(cv_auc), 4),
                "Test ROC-AUC": round(float(roc_auc_score(y_test, y_proba)), 4),
                "Acurácia Teste (%)": round(float(accuracy_score(y_test, y_pred) * 100), 1),
                "F1 No-Show": round(float(f1_score(y_test, y_pred, pos_label=1)), 3),
                "F1 Ponderado": round(float(f1_score(y_test, y_pred, average="weighted")), 3),
            }
        )
        fitted_models[name] = pipe

    results_df = pd.DataFrame(rows).sort_values(by="Test ROC-AUC", ascending=False).reset_index(drop=True)
    best_model_name = str(results_df.loc[0, "Modelo"])
    return results_df, fitted_models, X_test, y_test, best_model_name


def run_healthcare_pipeline(filepath: str) -> Pipeline:
    """Executa o pipeline completo de EDA + ML e retorna o modelo campeão."""
    df = load_and_preprocess(filepath)

    print("\n[2/4] Indicadores por Especialidade Médica:")
    by_spec = (
        df.groupby("specialty")
        .agg(
            total_agendamentos=("appointment_id", "count"),
            taxa_noshow=("attendance_status", lambda s: (s == "No-Show (Faltou)").mean() * 100),
            lead_time_dias=("lead_time_days", "mean"),
            perda_financeira=("opportunity_cost", "sum"),
        )
        .round(2)
        .sort_values(by="taxa_noshow", ascending=False)
    )
    print(by_spec.to_string())

    print("\n[3/4] Treinando modelos (Regressão Logística vs Random Forest vs MLP)...")
    results_df, fitted_models, X_test, y_test, best_name = evaluate_models(df)

    print("\n[4/4] Comparativo de Performance (Validação Cruzada + Teste):")
    print("-" * 85)
    print(results_df.to_string(index=False))
    print("-" * 85)
    print(f"Modelo Campeão (maior Test ROC-AUC): {best_name}")

    best_pipe = fitted_models[best_name]
    y_pred_best = best_pipe.predict(X_test)
    print(f"\nRelatório de Classificação — {best_name}:\n")
    print(
        classification_report(
            y_test,
            y_pred_best,
            target_names=["Compareceu", "No-Show"],
            zero_division=0,
        )
    )

    rf_pipe = fitted_models["Random Forest"]
    feature_names = rf_pipe.named_steps["preprocessor"].get_feature_names_out()
    importances = rf_pipe.named_steps["classifier"].feature_importances_
    print("Top 8 Variáveis por Importância (Random Forest):")
    for feat, imp in sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)[:8]:
        clean_feat = feat.replace("num__", "").replace("cat__", "")
        print(f"  * {clean_feat:<30}: {imp * 100:.1f}%")

    print("\n[OK] Pipeline de Healthcare Analytics finalizado com sucesso!")
    return best_pipe


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline de Previsão de No-Show Hospitalar")
    default_csv = "data/healthcare_appointments_dataset.csv"
    if not os.path.exists(default_csv) and os.path.exists("healthcare_appointments_dataset.csv"):
        default_csv = "healthcare_appointments_dataset.csv"
    parser.add_argument(
        "--data",
        type=str,
        default=default_csv,
        help="Caminho do arquivo CSV de consultas",
    )
    args = parser.parse_args()
    run_healthcare_pipeline(args.data)
