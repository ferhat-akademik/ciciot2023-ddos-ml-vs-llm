# Ağ Saldırı Tespiti — FastAPI arka ucu (Cloud Run uyumlu)
# Not: Pickle uyumluluğu için kütüphane sürümleri requirements.txt'te sabittir.
FROM python:3.13-slim

# XGBoost'un OpenMP çalışma zamanı (libgomp) gereksinimi
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Cloud Run, PORT ortam değişkenini verir (varsayılan 8080)
EXPOSE 8080
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-8080}"]
