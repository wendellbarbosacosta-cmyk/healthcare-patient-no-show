import os
import pandas as pd
from sklearn.pipeline import Pipeline

from src.healthcare_pipeline import (
    ALL_FEATURES,
    evaluate_models,
    find_dataset_file,
    load_and_preprocess,
    run_healthcare_pipeline,
)

DATA_PATH = "data/healthcare_appointments_dataset.csv"


def test_find_dataset_file():
    resolved = find_dataset_file(DATA_PATH)
    assert os.path.exists(resolved), f"Arquivo não encontrado: {resolved}"


def test_load_and_preprocess():
    df = load_and_preprocess(DATA_PATH)
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 1200
    assert df.isnull().sum().sum() == 0
    for col in ALL_FEATURES + ["attendance_status", "opportunity_cost"]:
        assert col in df.columns


def test_evaluate_models_compares_three_models():
    df = load_and_preprocess(DATA_PATH)
    results_df, fitted_models, X_test, y_test, best_name = evaluate_models(df)

    assert len(results_df) == 3
    assert set(fitted_models.keys()) == {
        "Regressão Logística",
        "Random Forest",
        "Rede Neural (MLP)",
    }
    assert best_name in fitted_models
    assert len(X_test) == 240
    assert len(y_test) == 240
    # Todos os modelos devem superar o classificador aleatório (ROC-AUC > 0.5)
    assert (results_df["Test ROC-AUC"] > 0.55).all()
    assert (results_df["CV ROC-AUC (5-fold)"] > 0.55).all()


def test_run_healthcare_pipeline():
    model = run_healthcare_pipeline(DATA_PATH)
    assert model is not None
    assert isinstance(model, Pipeline)
    assert hasattr(model, "predict_proba")
