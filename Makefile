.PHONY: help data features train elasticity optimize monitor pipeline api test lint format docker-build

help:
	@echo "Targets disponibles:"
	@echo "  make data          - Genera dataset sintético en data/raw/"
	@echo "  make features      - Ejecuta scripts SQL en DuckDB y crea vistas de features"
	@echo "  make train         - Walk-forward forecasting (Baseline, LightGBM, XGBoost) + MLflow"
	@echo "  make elasticity    - Estima elasticidad precio-demanda (statsmodels log-log)"
	@echo "  make optimize      - Corre optimización MILP (PuLP) + simulación Monte Carlo"
	@echo "  make monitor       - Genera reportes de drift con Evidently"
	@echo "  make pipeline      - Ejecuta el pipeline completo end-to-end"
	@echo "  make api           - Levanta la API FastAPI localmente en puerto 8000"
	@echo "  make test          - Ejecuta la suite de pytest"
	@echo "  make lint          - Revisa estilo y errores con ruff"
	@echo "  make format        - Formatea el código con ruff"
	@echo "  make docker-build  - Construye la imagen Docker de la API"

data:
	uv run python -m demand_pricing.data.generate_data

features:
	uv run python -m demand_pricing.data.warehouse

train:
	uv run python -m demand_pricing.forecasting.train_models

elasticity:
	uv run python -m demand_pricing.elasticity.price_elasticity

optimize:
	uv run python -m demand_pricing.optimization.optimizer

monitor:
	uv run python -m demand_pricing.monitoring.drift_report

pipeline:
	uv run python -m demand_pricing.pipelines.run_all

api:
	uv run uvicorn demand_pricing.api.main:app --host 0.0.0.0 --port 8000 --reload

test:
	uv run pytest -v

lint:
	uv run ruff check src tests

format:
	uv run ruff format src tests

docker-build:
	docker build -f docker/Dockerfile -t demand-pricing-api:latest .
