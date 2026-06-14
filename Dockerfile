FROM python:3.12-slim AS builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build
COPY requirements.txt .
RUN python -m pip install --upgrade pip \
    && python -m pip install --prefix=/install -r requirements.txt


FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_PATH=/app/models/anomaly_forest.joblib \
    SERVICE=api

WORKDIR /app
COPY --from=builder /install /usr/local
COPY . .

RUN mkdir -p models data/token_prices \
    && if [ ! -f "$MODEL_PATH" ]; then python -m app.ml.train; fi \
    && useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000 8501

CMD ["sh", "-c", "case \"$SERVICE\" in dashboard) exec streamlit run dashboard/app.py --server.address=0.0.0.0 --server.port=${PORT:-8501} --server.headless=true --browser.gatherUsageStats=false ;; api) exec uvicorn app.main:app --host 0.0.0.0 --port=${PORT:-8000} ;; *) echo \"Unsupported SERVICE=$SERVICE; expected api or dashboard\" >&2; exit 64 ;; esac"]
