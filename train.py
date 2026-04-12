"""
train.py
Entrenamiento del modelo de detección de fraude en tarjetas de crédito.

Dataset: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
Descarga el archivo creditcard.csv y colócalo en la raíz del proyecto antes de ejecutar.

Uso:
    python train.py
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)
import lightgbm as lgb
import pickle
import os
import json

# ─── Configuración ────────────────────────────────────────────────────────────
DATASET_PATH = "creditcard.csv"
MODEL_OUTPUT  = "model.pkl"
SCALER_OUTPUT = "scaler.pkl"
METRICS_OUTPUT = "metrics.json"
RANDOM_STATE   = 42
TEST_SIZE      = 0.20


def load_data(path: str) -> pd.DataFrame:
    print(f"[1/6] Cargando dataset desde '{path}' ...")
    df = pd.read_csv(path)
    print(f"      Filas: {len(df):,}  |  Columnas: {df.shape[1]}")
    fraud = df["Class"].sum()
    print(f"      Fraudes: {fraud:,} ({fraud / len(df) * 100:.4f}%)")
    return df


def preprocess(df: pd.DataFrame):
    """Escala Amount y Time; V1-V28 ya vienen transformadas por PCA."""
    print("[2/6] Preprocesando features ...")
    X = df.drop(columns=["Class"]).copy()
    y = df["Class"].copy()

    scaler = StandardScaler()
    X["Amount"] = scaler.fit_transform(X[["Amount"]])
    X["Time"]   = scaler.fit_transform(X[["Time"]])
    return X, y, scaler


def split(X, y):
    print("[3/6] Dividiendo en train / test (80/20, estratificado) ...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )
    print(f"      Train: {len(X_train):,} muestras  |  Test: {len(X_test):,} muestras")
    return X_train, X_test, y_train, y_test


def train(X_train, y_train):
    print("[4/6] Entrenando LightGBM con ajuste para clases desbalanceadas ...")
    neg = int((y_train == 0).sum())
    pos = int((y_train == 1).sum())
    scale_pos_weight = neg / pos
    print(f"      scale_pos_weight = {scale_pos_weight:.2f}")

    model = lgb.LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        num_leaves=31,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(X_train, y_train)
    return model


def evaluate(model, X_test, y_test) -> dict:
    print("[5/6] Evaluando modelo ...")
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    roc_auc  = roc_auc_score(y_test, y_prob)
    pr_auc   = average_precision_score(y_test, y_prob)
    cm       = confusion_matrix(y_test, y_pred)
    report   = classification_report(y_test, y_pred, target_names=["Normal", "Fraud"], output_dict=True)

    print(f"\n  ROC-AUC  : {roc_auc:.4f}")
    print(f"  PR-AUC   : {pr_auc:.4f}   (métrica principal para datos desbalanceados)")
    print(f"\n  Matriz de Confusión:\n{cm}")
    print(f"\n  Reporte de Clasificación:\n"
          f"{classification_report(y_test, y_pred, target_names=['Normal', 'Fraud'])}")

    return {
        "roc_auc": round(roc_auc, 4),
        "pr_auc":  round(pr_auc, 4),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }


def export(model, scaler, metrics):
    print("[6/6] Exportando artefactos ...")

    with open(MODEL_OUTPUT, "wb") as f:
        pickle.dump(model, f)
    print(f"      Modelo  → {MODEL_OUTPUT}")

    with open(SCALER_OUTPUT, "wb") as f:
        pickle.dump(scaler, f)
    print(f"      Scaler  → {SCALER_OUTPUT}")

    with open(METRICS_OUTPUT, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"      Métricas → {METRICS_OUTPUT}")


# ─── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(
            f"No se encontró '{DATASET_PATH}'.\n"
            "Descarga el dataset desde:\n"
            "  https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud\n"
            f"y coloca 'creditcard.csv' en la raíz del proyecto."
        )

    df                              = load_data(DATASET_PATH)
    X, y, scaler                   = preprocess(df)
    X_train, X_test, y_train, y_test = split(X, y)
    model                          = train(X_train, y_train)
    metrics                        = evaluate(model, X_test, y_test)
    export(model, scaler, metrics)

    print("\n✅  Entrenamiento completado exitosamente.")
