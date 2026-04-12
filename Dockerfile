# ── Imagen base ───────────────────────────────────────────────────────────────
FROM python:3.10-slim

# ── Variables de entorno ───────────────────────────────────────────────────────
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

# ── Directorio de trabajo ──────────────────────────────────────────────────────
WORKDIR /app

# ── Dependencias del sistema ───────────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# ── Dependencias Python ────────────────────────────────────────────────────────
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt

# ── Código de la aplicación ────────────────────────────────────────────────────
COPY . .

# ── Puerto expuesto (informativo) ─────────────────────────────────────────────
EXPOSE ${PORT}

# ── Comando de arranque ────────────────────────────────────────────────────────
# Usa $PORT para compatibilidad con Heroku y otras plataformas cloud
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
