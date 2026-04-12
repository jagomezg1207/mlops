"""
create_dummy_model.py
Genera un model.pkl y scaler.pkl de prueba usando datos sintéticos.
Úsalo SOLO para verificar que la API funciona correctamente ANTES de
entrenar con el dataset real de Kaggle.

Uso:
    python create_dummy_model.py
"""

import numpy as np
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import make_classification
import lightgbm as lgb

print("Generando datos sintéticos con la misma estructura que creditcard.csv ...")

# 30 features: Time, V1-V28, Amount  → igual que el dataset real
X, y = make_classification(
    n_samples=5000,
    n_features=30,
    n_informative=15,
    n_redundant=5,
    weights=[0.998, 0.002],   # ~0.2% fraude, igual que el dataset real
    random_state=42,
    flip_y=0.001,
)

# Scaler sobre Time (col 0) y Amount (col 29)
scaler = StandardScaler()
X[:, 0]  = scaler.fit_transform(X[:, [0]]).ravel()
X[:, -1] = scaler.fit_transform(X[:, [-1]]).ravel()

neg = int((y == 0).sum())
pos = int((y == 1).sum())

model = lgb.LGBMClassifier(
    n_estimators=100,
    scale_pos_weight=neg / pos,
    random_state=42,
    verbose=-1,
)
model.fit(X, y)

with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("✅  model.pkl y scaler.pkl de prueba creados exitosamente.")
print("    Recuerda reemplazarlos con los generados por train.py (dataset real).")
