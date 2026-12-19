FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY bpmf ./bpmf
RUN useradd -m app && mkdir -p /data && chown -R app /app /data
USER app
# Mounts: model folder (read-only) at /models/current, writable data folder at /data
ENV BPMF_MODEL_DIR=/models/current FEEDBACK_DB=/data/app.db CATALOG_PATH=/data/u.item
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "bpmf.serve:app", "--host", "0.0.0.0", "--port", "8000"]
