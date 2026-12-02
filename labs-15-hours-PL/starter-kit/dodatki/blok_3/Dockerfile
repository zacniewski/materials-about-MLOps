FROM python:3.12-slim

WORKDIR /app
RUN python -m pip install --no-cache-dir \
    "fastapi>=0.115,<1.0" "uvicorn[standard]>=0.30,<1.0" \
    "pydantic>=2.0,<3.0" "joblib>=1.4,<2.0" "pandas>=2.2,<3.0" \
    "numpy>=1.26,<3.0" "scikit-learn>=1.5,<2.0" "pyyaml>=6.0,<7.0" \
    "prometheus-client>=0.21,<1.0"

COPY . .
ENV MODEL_PATH=/app/models/churn_model.pkl
EXPOSE 8000
CMD ["uvicorn", "src.serving.api:app", "--host", "0.0.0.0", "--port", "8000"]