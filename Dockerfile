FROM python:3.11-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

COPY pyproject.toml ./
RUN pip install --upgrade pip && \
    pip install pandas numpy scipy scikit-learn xgboost lightgbm lifelines \
        scikit-survival shap networkx pyyaml matplotlib mlflow \
        pytest pytest-cov

COPY . .

RUN mkdir -p artifacts/data/raw artifacts/data/features reports docs/model_cards

CMD ["python", "run_pipeline.py"]
