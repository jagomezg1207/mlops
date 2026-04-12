"""
app/main.py
API REST para detección de fraude en tarjetas de crédito.

Endpoints:
    GET  /health   → estado del servicio y modelo
    POST /predict  → predicción de fraude dado un conjunto de features
"""

from contextlib import asynccontextmanager
from typing import Optional
import os
import pickle
import logging

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ─── Rutas a los artefactos ───────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH  = os.getenv("MODEL_PATH",  os.path.join(BASE_DIR, "model.pkl"))
SCALER_PATH = os.getenv("SCALER_PATH", os.path.join(BASE_DIR, "scaler.pkl"))

# ─── Estado global ────────────────────────────────────────────────────────────
_model  = None
_scaler = None


# ─── Lifespan (carga del modelo al iniciar) ───────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    global _model, _scaler
    logger.info(f"Cargando modelo desde {MODEL_PATH} ...")
    with open(MODEL_PATH, "rb") as f:
        _model = pickle.load(f)
    logger.info("Modelo cargado exitosamente.")

    if os.path.exists(SCALER_PATH):
        with open(SCALER_PATH, "rb") as f:
            _scaler = pickle.load(f)
        logger.info("Scaler cargado exitosamente.")
    else:
        logger.warning("scaler.pkl no encontrado – se usarán los valores tal como llegan.")

    yield  # La aplicación está activa aquí

    _model  = None
    _scaler = None
    logger.info("Recursos liberados.")


# ─── Aplicación ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="Credit Card Fraud Detection API",
    description=(
        "API REST para la detección de transacciones fraudulentas con tarjetas de crédito. "
        "Desarrollada con FastAPI + Uvicorn y modelo LightGBM. "
        "Dataset: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud"
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ─── Schemas ──────────────────────────────────────────────────────────────────
class TransactionFeatures(BaseModel):
    """
    Features de una transacción.
    Time y Amount serán escalados internamente.
    V1-V28 son componentes PCA del dataset original de Kaggle.
    """
    Time:  float = Field(..., description="Segundos transcurridos desde la primera transacción del dataset")
    V1:    float = Field(..., description="Componente PCA 1")
    V2:    float = Field(..., description="Componente PCA 2")
    V3:    float = Field(..., description="Componente PCA 3")
    V4:    float = Field(..., description="Componente PCA 4")
    V5:    float = Field(..., description="Componente PCA 5")
    V6:    float = Field(..., description="Componente PCA 6")
    V7:    float = Field(..., description="Componente PCA 7")
    V8:    float = Field(..., description="Componente PCA 8")
    V9:    float = Field(..., description="Componente PCA 9")
    V10:   float = Field(..., description="Componente PCA 10")
    V11:   float = Field(..., description="Componente PCA 11")
    V12:   float = Field(..., description="Componente PCA 12")
    V13:   float = Field(..., description="Componente PCA 13")
    V14:   float = Field(..., description="Componente PCA 14")
    V15:   float = Field(..., description="Componente PCA 15")
    V16:   float = Field(..., description="Componente PCA 16")
    V17:   float = Field(..., description="Componente PCA 17")
    V18:   float = Field(..., description="Componente PCA 18")
    V19:   float = Field(..., description="Componente PCA 19")
    V20:   float = Field(..., description="Componente PCA 20")
    V21:   float = Field(..., description="Componente PCA 21")
    V22:   float = Field(..., description="Componente PCA 22")
    V23:   float = Field(..., description="Componente PCA 23")
    V24:   float = Field(..., description="Componente PCA 24")
    V25:   float = Field(..., description="Componente PCA 25")
    V26:   float = Field(..., description="Componente PCA 26")
    V27:   float = Field(..., description="Componente PCA 27")
    V28:   float = Field(..., description="Componente PCA 28")
    Amount: float = Field(..., description="Monto de la transacción en USD")

    model_config = {
        "json_schema_extra": {
            "example": {
                "Time": 406.0,
                "V1": -2.3122265423263, "V2": 1.95199201064158, "V3": -1.60985073229769,
                "V4": 3.9979055875468, "V5": -0.522187864667764, "V6": -1.42654531920595,
                "V7": -2.53738730624579, "V8": 1.39165724829804, "V9": -2.77008927719433,
                "V10": -2.77227214465915, "V11": 3.20203320709635, "V12": -2.89990738849473,
                "V13": -0.595221881324605, "V14": -4.28925378244217, "V15": 0.389724120274487,
                "V16": -1.14074717980657, "V17": -2.83005567450437, "V18": -0.0168224681808257,
                "V19": 0.416955705037907, "V20": 0.126910559061474, "V21": 0.517232370861764,
                "V22": -0.0350493686052974, "V23": -0.465211076182388, "V24": 0.320198198514526,
                "V25": 0.044519624914448, "V26": 0.177839798284401, "V27": 0.261145002567677,
                "V28": -0.143275874698919,
                "Amount": 149.62
            }
        }
    }


class PredictionResponse(BaseModel):
    prediction:       int   = Field(..., description="0 = Normal, 1 = Fraude")
    label:            str   = Field(..., description="'Normal' o 'Fraud'")
    fraud_probability: float = Field(..., description="Probabilidad de fraude [0.0 – 1.0]")


class HealthResponse(BaseModel):
    status:       str  = Field(..., description="'ok' si el servicio está operativo")
    model_loaded: bool = Field(..., description="True si el modelo está en memoria")
    version:      str  = Field(..., description="Versión de la API")


# ─── Endpoints ────────────────────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health():
    """Verifica que el servicio y el modelo están operativos."""
    return HealthResponse(
        status="ok",
        model_loaded=_model is not None,
        version="1.0.0",
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Predicción"])
async def predict(transaction: TransactionFeatures):
    """
    Predice si una transacción es fraudulenta.

    - **prediction**: 0 (Normal) o 1 (Fraude)
    - **label**: etiqueta en texto
    - **fraud_probability**: probabilidad de fraude [0, 1]
    """
    if _model is None:
        raise HTTPException(status_code=503, detail="El modelo aún no está disponible.")

    # Construir vector de features en el orden correcto del dataset original
    feature_names = [
        "Time",
        "V1","V2","V3","V4","V5","V6","V7","V8","V9","V10",
        "V11","V12","V13","V14","V15","V16","V17","V18","V19","V20",
        "V21","V22","V23","V24","V25","V26","V27","V28",
        "Amount",
    ]
    values = [getattr(transaction, f) for f in feature_names]
    X = np.array(values, dtype=np.float64).reshape(1, -1)

    # Escalar Amount (índice 0) y Time (índice 29) si el scaler está disponible
    if _scaler is not None:
        X[:, 0]  = _scaler.transform(X[:, [0]])   # Time
        X[:, -1] = _scaler.transform(X[:, [-1]])   # Amount

    prediction   = int(_model.predict(X)[0])
    fraud_prob   = float(_model.predict_proba(X)[0][1])

    return PredictionResponse(
        prediction=prediction,
        label="Fraud" if prediction == 1 else "Normal",
        fraud_probability=round(fraud_prob, 6),
    )


# ─── Root redirect ────────────────────────────────────────────────────────────
@app.get("/", include_in_schema=False)
async def root():
    return {"message": "Credit Card Fraud Detection API. Visita /docs para la documentación interactiva."}
