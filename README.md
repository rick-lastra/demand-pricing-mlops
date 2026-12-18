# `demand-pricing-mlops`

> End-to-end **Demand Forecasting, Price Elasticity, Inventory/Pricing Optimization & MLOps** platform built in Python 3.12 — from SQL feature engineering in DuckDB to a containerized FastAPI service designed for near-\$0/month deployment on **Azure for Students**.

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![DuckDB](https://img.shields.io/badge/DuckDB-SQL%20CTEs%20%26%20Windows-FFF000?logo=duckdb&logoColor=black)
![LightGBM & XGBoost](https://img.shields.io/badge/Forecasting-LightGBM%20%2B%20XGBoost-2E7D32)
![PuLP + HiGHS](https://img.shields.io/badge/Optimization-PuLP%204%20%2B%20HiGHS-1565C0)
![MLflow & Evidently](https://img.shields.io/badge/MLOps-MLflow%20%2B%20Evidently-0194E2)
![FastAPI & Docker](https://img.shields.io/badge/Serving-FastAPI%20%2B%20Docker-009688?logo=fastapi&logoColor=white)

---

## Arquitectura End-to-End

```mermaid
flowchart LR
    A["Generador Sintético (Parquet)"] --> B["DuckDB SQL (CTEs + Window Functions)"]
    B --> C["Forecasting Walk-Forward (Baseline + LightGBM + XGBoost)"]
    B --> D["Elasticidad Precio (statsmodels Log-Log OLS HC3)"]
    C --> E["Optimización MILP (PuLP 4 + HiGHS)"]
    D --> E
    E --> F["Simulación Monte Carlo (1,000 escenarios)"]
    C --> G["MLflow Tracking"]
    D --> G
    E --> G
    C --> H["Evidently 0.7 Drift Reports"]
    G --> I["FastAPI + Docker Multi-stage"]
    I --> J["Azure Container Apps (Scale-to-Zero ~$0/mes)"]
```

---

## Capacidades Técnicas y Resultados

### 1. Ingeniería de Features Temporal en SQL (`DuckDB`)
- Scripts modulares en [`sql/`](sql/): limpieza y deduplicación (`ROW_NUMBER`), variables cíclicas de calendario (`sin_doy`, `cos_doy`), y CTEs encadenados con **Window Functions** estrictamente sin *data leakage* (`LAG`, `ROWS BETWEEN N PRECEDING AND 1 PRECEDING`).
- Dataset de elasticidad (`03_elasticity_dataset.sql`) que filtra automáticamente días con quiebre de stock (`stockout_flag = FALSE`) para evitar sesgo por demanda censurada.
- Validado con test automatizado de **cero data leakage** ([`tests/test_sql_features.py`](tests/test_sql_features.py)): perturbar las ventas futuras del día $T$ deja intactos los features de todos los días $< T$.

### 2. Pronóstico de Demanda con Validación Temporal *Walk-Forward* + MLflow
Evaluación en **4 folds expansivos no solapados de 14 días** (sin mezcla temporal):

| Modelo | WAPE | MAE | RMSE | Bias | Resultado |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `seasonal_baseline` (`same_dow_mean_4w`) | `21.66%` | `10.967` | `15.680` | `-4.93%` | Referencia |
| **`lightgbm`** | **`16.27%`** | **`8.240`** | **`11.194`** | `-0.53%` | **Campeón (~25% menos error)** |
| `xgboost` | `16.45%` | `8.331` | `11.271` | `-0.02%` | Muy competitivo |

![Comparativa Walk-Forward en MLflow](docs/images/mlflow_forecasting.png)

### 3. Estimación de Elasticidad Precio-Demanda (`statsmodels` Log-Log OLS)
Modelo por SKU con errores estándar robustos a heterocedasticidad (**`HC3`**), controlando por promociones, precio de competencia, efectos fijos de región y estacionalidad semanal/mensual:

- **15/15 SKUs** con elasticidad negativa y estadísticamente significativa ($p < 0.001$).
- **Error medio absoluto vs. *ground truth*:** `MAE = 0.0738` (cobertura IC 95% de `86.7%`).
- **Elasticidad cruzada (competencia):** `+0.255` (vs. `+0.250` real) · **$R^2$ promedio:** `0.698`.

![Experimento de Elasticidad en MLflow](docs/images/mlflow_elasticity.png)

### 4. Optimización Matemática de Precios e Inventario (`PuLP 4 + HiGHS`) + Monte Carlo
- **MILP linealizado exacto** sobre una grilla discreta de precios candidatos por SKU, sujeto a restricciones de **stock global por SKU**, **capacidad de bodega por región** y **margen mínimo**, con flag `uniform_national_price` para alternar entre precio regional y precio único nacional.
- **Resultado (horizonte 7 días, 45 SKU-regiones):** ganancia de `\$509,750` (precio base) → **`\$622,292`** (**`+22.08%`** / `+\$112,542`).
- **Simulación Monte Carlo (1,000 escenarios):** propaga la incertidumbre de elasticidad ($\text{SE}_{\text{HC3}}$) y el error residual del modelo campeón → Ganancia **P10 `\$546,264` · P50 `\$566,253` · P90 `\$583,151`** (`100%` de probabilidad de superar la ganancia base).

![Respuesta de Optimización y Monte Carlo en Swagger UI](docs/images/swagger_optimize.png)

### 5. Monitoreo de Drift y Desempeño (`Evidently 0.7`)
Comparación de los últimos 30 días frente a la ventana de referencia de 180 días (`DataDriftPreset` + `RegressionPreset`). En diciembre detecta *covariate shift* estacional (`6/11` columnas) confirmando que el error de pronóstico se mantiene estable (**WAPE** `14.84%` → `14.17%`).

![Evidently Drift Report - Resumen](docs/images/evidently_drift_a.png)
![Evidently Drift Report - Features](docs/images/evidently_drift_b.png)
![Evidently Drift Report - Regression Performance](docs/images/evidently_drift_c.png)

### 6. API REST (`FastAPI`) y Empaquetado Docker Multi-Stage
Endpoints servidos en `/docs`:
- `GET /health` — *probe* de estado para Azure Container Apps.
- `POST /predict/demand` — pronóstico de demanda, ingresos y margen por SKU/región/precio/fecha.
- `POST /optimize/pricing` — optimización MILP en tiempo real + simulación Monte Carlo.
- `GET /monitoring/summary` y `GET /monitoring/report` — resumen JSON y dashboard HTML de Evidently.

![Swagger UI FastAPI](docs/images/swagger_api.png)

---

## Estructura del Repositorio

```text
demand-pricing-mlops/
├── .github/workflows/ci.yml        # CI: ruff + pytest + Docker multi-stage build
├── config/settings.yaml            # Configuración centralizada (validada con Pydantic)
├── docker/Dockerfile               # Imagen multi-stage slim (uv + libgomp1 + non-root)
├── docs/images/                    # Capturas de MLflow, Evidently y Swagger UI
├── sql/                            # 01_staging_clean, 02_feature_engineering, 03_elasticity_dataset
├── src/demand_pricing/
│   ├── data/                       # Generador sintético + orquestador DuckDB
│   ├── forecasting/                # Walk-forward CV, Seasonal Baseline, LightGBM, XGBoost
│   ├── elasticity/                 # Log-log OLS con statsmodels (HC3)
│   ├── optimization/               # MILP PuLP 4 + HiGHS + Monte Carlo vectorizado
│   ├── monitoring/                 # Reportes de drift con Evidently 0.7
│   ├── api/                        # FastAPI app + esquemas Pydantic
│   └── pipelines/                  # Orquestador end-to-end (run_all.py)
├── tests/                          # Suite pytest (SQL leakage, forecasting, elasticity, opt, monitoring, API)
├── Makefile
├── pyproject.toml
└── uv.lock
```

---

## Quickstart Local (WSL Ubuntu / Linux)

**Prerrequisitos:** Python 3.12, [`uv`](https://docs.astral.sh/uv/) y `libgomp1` (`sudo apt-get install -y libgomp1`).

```bash
# 1. Instalar dependencias y paquete en modo editable
uv sync

# 2. Ejecutar el pipeline completo (datos -> DuckDB -> forecasting -> elasticidad -> PuLP -> Evidently)
make pipeline

# 3. Explorar experimentos en MLflow UI (http://127.0.0.1:5000)
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db

# 4. Levantar la API FastAPI (Swagger en http://127.0.0.1:8000/docs)
make api

# 5. Ejecutar linter y suite completa de tests
make lint
make test
```

### Probar con Docker
```bash
make docker-build
docker run --rm -p 8000:8000 demand-pricing-api:latest
```

---

## Despliegue Costo ~\$0/mes en Azure for Students

Para no consumir los \$100 USD de crédito de **Azure for Students**, esta arquitectura evita recursos 24/7 (VMs, AKS, Azure SQL, ACR):

1. **Registry gratuito:** publica la imagen en **GitHub Container Registry (`ghcr.io`)** en lugar de pagar Azure Container Registry (~\$5/mes).
2. **Compute *scale-to-zero*:** usa **Azure Container Apps (plan Consumption)** con `min-replicas 0` y `max-replicas 1` (la capa gratuita mensual incluye 180,000 vCPU-s, 360,000 GiB-s y 2M de requests).
3. **Sin storage externo:** el `Dockerfile` empaqueta los artefactos ligeros de inferencia (`< 20 MB`) directamente en la imagen.

```bash
# 1. Autenticar y subir imagen a GitHub Container Registry (ghcr.io)
docker tag demand-pricing-api:latest ghcr.io/<TU_USUARIO>/demand-pricing-api:latest
docker push ghcr.io/<TU_USUARIO>/demand-pricing-api:latest

# 2. Crear Resource Group y entorno de Azure Container Apps
az login
az group create --name rg-demand-pricing --location eastus
az containerapp env create \
  --name env-demand-pricing \
  --resource-group rg-demand-pricing \
  --location eastus

# 3. Desplegar API con scale-to-zero (min-replicas=0, max-replicas=1)
az containerapp create \
  --name demand-pricing-api \
  --resource-group rg-demand-pricing \
  --environment env-demand-pricing \
  --image ghcr.io/<TU_USUARIO>/demand-pricing-api:latest \
  --target-port 8000 \
  --ingress external \
  --cpu 0.5 --memory 1.0Gi \
  --min-replicas 0 --max-replicas 1
```

> **Guardrail recomendado:** crea una alerta de presupuesto en **Azure Cost Management** en **\$1 USD** y **\$5 USD** para recibir notificación inmediata ante cualquier tráfico inesperado.
