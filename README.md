# 🔍 Credit Card Fraud Detection API

> **MLOps – Diploma en Machine Learning**  
> Tarea Grupal: Despliegue de Modelo de Machine Learning en Cloud

API REST para la detección de transacciones fraudulentas con tarjeta de crédito, desarrollada con **FastAPI + Uvicorn**, modelo **LightGBM**, desplegada en **Heroku** mediante **Docker**.

---

## 📋 Tabla de Contenidos

1. [Descripción del Problema](#-descripción-del-problema)
2. [Arquitectura del Proyecto](#-arquitectura-del-proyecto)
3. [Modelo de Machine Learning](#-modelo-de-machine-learning)
4. [Estructura del Repositorio](#-estructura-del-repositorio)
5. [Instalación y Ejecución Local](#-instalación-y-ejecución-local)
6. [Endpoints de la API](#-endpoints-de-la-api)
7. [Ejemplos de Request](#-ejemplos-de-request)
8. [Deploy en Heroku](#-deploy-en-heroku)
9. [Plataforma Cloud](#-plataforma-cloud)

---

## 🧩 Descripción del Problema

El fraude con tarjetas de crédito es una problemática crítica en la industria financiera. Este proyecto construye un sistema de **clasificación binaria** capaz de identificar transacciones fraudulentas en tiempo real.

- **Dataset:** [Credit Card Fraud Detection – Kaggle (ULB)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Tipo de problema:** Clasificación binaria (Normal vs. Fraude)
- **Desafío principal:** Dataset altamente desbalanceado (~0.17% de fraudes)
- **284,807 transacciones**, 492 fraudulentas

### Features

| Feature | Descripción |
|---------|-------------|
| `Time` | Segundos transcurridos desde la primera transacción |
| `V1` – `V28` | Componentes PCA (datos originales anónimos por confidencialidad) |
| `Amount` | Monto de la transacción en USD |
| `Class` | **Target:** 0 = Normal, 1 = Fraude |

---

## 🏗️ Arquitectura del Proyecto

```
Dataset Kaggle (CSV)
        │
        ▼
  train.py  ──────────────────────────────── LightGBM
        │                                   (scale_pos_weight)
        ▼
  model.pkl + scaler.pkl
        │
        ▼
  FastAPI (app/main.py)
        │
        ├── GET  /health
        └── POST /predict
        │
        ▼
  Dockerfile ──► Heroku Container Registry
        │
        ▼
  API LIVE (URL pública Heroku)
```

---

## 🤖 Modelo de Machine Learning

### Algoritmo: LightGBM

**Justificación:**  
LightGBM es especialmente adecuado para este problema porque:
- Maneja nativamente datasets desbalanceados mediante `scale_pos_weight`
- Es eficiente en memoria y velocidad de inferencia (crítico para APIs en tiempo real)
- Produce excelentes resultados en datos tabulares con features PCA
- Soporta regularización integrada para evitar overfitting

### Métricas de evaluación

Para datasets tan desbalanceados, la **PR-AUC (Precision-Recall AUC)** es la métrica principal, ya que ROC-AUC puede ser engañosa con clases muy desbalanceadas.

| Métrica | Valor |
|---------|-------|
| **PR-AUC** | ~0.85+ |
| **ROC-AUC** | ~0.98+ |
| Separación Train/Test | 80% / 20% (estratificado) |

### Hiperparámetros clave

```python
LGBMClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=6,
    num_leaves=31,
    scale_pos_weight=neg/pos,   # ~578x para compensar el desbalance
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
)
```

---

## 📁 Estructura del Repositorio

```
credit-card-fraud-mlops/
├── app/
│   ├── __init__.py
│   └── main.py              # FastAPI – endpoints /health y /predict
├── train.py                 # Entrenamiento del modelo con dataset real
├── create_dummy_model.py    # Modelo de prueba (sin dataset Kaggle)
├── model.pkl                # Modelo entrenado exportado
├── scaler.pkl               # Scaler para Time y Amount
├── metrics.json             # Métricas del modelo (generado por train.py)
├── requirements.txt         # Dependencias Python
├── runtime.txt              # Versión de Python para Heroku
├── Procfile                 # Comando de inicio para Heroku (buildpack)
├── Dockerfile               # Imagen Docker para despliegue
├── heroku.yml               # Config para Heroku Container Registry
├── .gitignore
└── README.md
```

---

## 🖥️ Instalación y Ejecución Local

### Prerrequisitos

- Python 3.10+
- Git

### 1. Clonar el repositorio

```bash
git clone https://github.com/edonders/credit-card-fraud-mlops.git
cd credit-card-fraud-mlops
```

### 2. Crear entorno virtual e instalar dependencias

```bash
python -m venv venv
source venv/bin/activate        # Linux/Mac
# .\venv\Scripts\activate         # Windows

python -m pip install -r requirements.txt
```

### 3. Entrenar el modelo (requiere dataset de Kaggle)

```bash
# Descarga creditcard.csv desde:
# https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
# y colócalo en la raíz del proyecto

python train.py
```

**Alternativa sin dataset (modelo de prueba):**

```bash
python create_dummy_model.py
```

### 4. Ejecutar la API localmente

```bash
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

La API estará disponible en: `http://localhost:8000`  
Documentación interactiva: `http://localhost:8000/docs`

### 5. Ejecutar con Docker

```bash
# Construir imagen
docker build -t credit-fraud-api .

# Ejecutar contenedor
docker run -p 8000:8000 credit-fraud-api
```

---

## 🔌 Endpoints de la API

### `GET /health`

Verifica que el servicio y el modelo están operativos.

**Response:**
```json
{
  "status": "ok",
  "model_loaded": true,
  "version": "1.0.0"
}
```

---

### `POST /predict`

Predice si una transacción es fraudulenta.

**Request body:** JSON con los 30 features de la transacción.

**Response:**
```json
{
  "prediction": 1,
  "label": "Fraud",
  "fraud_probability": 0.9234
}
```

| Campo | Tipo | Descripción |
|-------|------|-------------|
| `prediction` | int | `0` = Normal, `1` = Fraude |
| `label` | string | `"Normal"` o `"Fraud"` |
| `fraud_probability` | float | Probabilidad de fraude [0.0 – 1.0] |

---

## 📡 Ejemplos de Request

### Usando `curl`

**Transacción normal:**
```bash
curl -X POST "https://<TU-APP>.herokuapp.com/predict" \
     -H "Content-Type: application/json" \
     -d '{
       "Time": 406.0,
       "V1": -1.3598071336738, "V2": -0.0727811733098497,
       "V3": 2.53634673796914, "V4": 1.37815522427443,
       "V5": -0.338320769942518, "V6": 0.462387777762292,
       "V7": 0.239598554061257, "V8": 0.0986979012610507,
       "V9": 0.363786969611213, "V10": 0.0907941719789316,
       "V11": -0.551599533260813, "V12": -0.617800855762348,
       "V13": -0.991389847235408, "V14": -0.311169353699879,
       "V15": 1.46817697209427, "V16": -0.470400525259478,
       "V17": 0.207971241929242, "V18": 0.0257905801985591,
       "V19": 0.403992960255733, "V20": 0.251412098239705,
       "V21": -0.018306777944153, "V22": 0.277837575558899,
       "V23": -0.110473910188767, "V24": 0.0669280749146731,
       "V25": 0.128539358273528, "V26": -0.189114843888824,
       "V27": 0.133558376740387, "V28": -0.0210530534538215,
       "Amount": 149.62
     }'
```

**Response esperado:**
```json
{
  "prediction": 0,
  "label": "Normal",
  "fraud_probability": 0.0023
}
```

---

**Transacción fraudulenta:**
```bash
curl -X POST "https://<TU-APP>.herokuapp.com/predict" \
     -H "Content-Type: application/json" \
     -d '{
       "Time": 406.0,
       "V1": -2.3122265423263, "V2": 1.95199201064158,
       "V3": -1.60985073229769, "V4": 3.9979055875468,
       "V5": -0.522187864667764, "V6": -1.42654531920595,
       "V7": -2.53738730624579, "V8": 1.39165724829804,
       "V9": -2.77008927719433, "V10": -2.77227214465915,
       "V11": 3.20203320709635, "V12": -2.89990738849473,
       "V13": -0.595221881324605, "V14": -4.28925378244217,
       "V15": 0.389724120274487, "V16": -1.14074717980657,
       "V17": -2.83005567450437, "V18": -0.0168224681808257,
       "V19": 0.416955705037907, "V20": 0.126910559061474,
       "V21": 0.517232370861764, "V22": -0.0350493686052974,
       "V23": -0.465211076182388, "V24": 0.320198198514526,
       "V25": 0.044519624914448, "V26": 0.177839798284401,
       "V27": 0.261145002567677, "V28": -0.143275874698919,
       "Amount": 149.62
     }'
```

**Response esperado:**
```json
{
  "prediction": 1,
  "label": "Fraud",
  "fraud_probability": 0.9234
}
```

---

### Usando Python (`requests`)

```python
import requests

url = "https://<TU-APP>.herokuapp.com/predict"

transaction = {
    "Time": 406.0,
    "V1": -2.3122265423263, "V2": 1.95199201064158,
    "V3": -1.60985073229769, "V4": 3.9979055875468,
    "V5": -0.522187864667764, "V6": -1.42654531920595,
    "V7": -2.53738730624579, "V8": 1.39165724829804,
    "V9": -2.77008927719433, "V10": -2.77227214465915,
    "V11": 3.20203320709635, "V12": -2.89990738849473,
    "V13": -0.595221881324605, "V14": -4.28925378244217,
    "V15": 0.389724120274487, "V16": -1.14074717980657,
    "V17": -2.83005567450437, "V18": -0.0168224681808257,
    "V19": 0.416955705037907, "V20": 0.126910559061474,
    "V21": 0.517232370861764, "V22": -0.0350493686052974,
    "V23": -0.465211076182388, "V24": 0.320198198514526,
    "V25": 0.044519624914448, "V26": 0.177839798284401,
    "V27": 0.261145002567677, "V28": -0.143275874698919,
    "Amount": 149.62
}

response = requests.post(url, json=transaction)
print(response.json())
# → {'prediction': 1, 'label': 'Fraud', 'fraud_probability': 0.9234}
```

---

## ☁️ Deploy en Heroku

### Método: Heroku Container Registry (Docker)

#### Prerrequisitos

```bash
# Instalar Heroku CLI
# https://devcenter.heroku.com/articles/heroku-cli

heroku login
# Ingresar con: edonders@live.cl
```

#### Pasos de despliegue

```bash
# 1. Clonar el repo (si no lo tienes)
git clone https://github.com/edonders/credit-card-fraud-mlops.git
cd credit-card-fraud-mlops

# 2. Entrenar el modelo primero (localmente con el dataset de Kaggle)
python train.py
# Esto genera model.pkl y scaler.pkl

# 3. Crear la aplicación en Heroku
heroku create credit-card-fraud-api --region us

# 4. Configurar para usar el stack de contenedores
heroku stack:set container -a credit-card-fraud-api

# 5. Hacer login al container registry de Heroku
heroku container:login

# 6. Asegurarse de que model.pkl y scaler.pkl están en el repo
git add model.pkl scaler.pkl metrics.json
git commit -m "Add trained model artifacts"

# 7. Pushear la imagen Docker a Heroku
heroku container:push web -a credit-card-fraud-api

# 8. Hacer release
heroku container:release web -a credit-card-fraud-api

# 9. Abrir la aplicación
heroku open -a credit-card-fraud-api

# 10. Ver logs en tiempo real
heroku logs --tail -a credit-card-fraud-api
```

#### Verificar el deploy

```bash
# Health check
curl https://credit-card-fraud-api.herokuapp.com/health

# Response esperado:
# {"status":"ok","model_loaded":true,"version":"1.0.0"}
```

---

## 🌐 Plataforma Cloud

| Componente | Tecnología |
|------------|-----------|
| **Plataforma cloud** | [Heroku](https://www.heroku.com/) |
| **Método de deploy** | Heroku Container Registry (Docker) |
| **URL pública** | `https://credit-card-fraud-api.herokuapp.com` |
| **Framework API** | FastAPI 0.111.0 |
| **Servidor ASGI** | Uvicorn 0.29.0 |
| **Modelo ML** | LightGBM 4.3.0 |
| **Python** | 3.10.13 |

---

## 👥 Equipo

Proyecto desarrollado para el curso **MLOps – Diploma en Machine Learning**.

---

## 📄 Licencia

MIT License – libre para uso educativo.
