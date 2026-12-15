FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY backend/requirements-dashboard.txt .
RUN python -m pip install --no-cache-dir -r requirements-dashboard.txt

COPY backend/dashboard_backend.py backend/mongodb_data.py backend/prometheus_metrics.py ./

EXPOSE 5000

CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "1", "--threads", "4", "--timeout", "900", "dashboard_backend:app"]
