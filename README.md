# `demand-pricing-mlops`

> Plataforma MLOps end-to-end de **Pronóstico de Demanda** (DuckDB SQL, LightGBM, XGBoost), **Elasticidad de Precio** (`statsmodels`), **Optimización MILP de Precios/Inventario** (`PuLP 4 + HiGHS` + Monte Carlo), **Monitoreo de Drift** (`Evidently 0.7` + MLflow) y **API FastAPI/Docker** desplegada *scale-to-zero* (~$0/mes en Azure Container Apps).

[![CI](https://github.com/rick-lastra/demand-pricing-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/rick-lastra/demand-pricing-mlops/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![DuckDB](https://img.shields.io/badge/DuckDB-SQL%20CTEs%20%26%20Windows-FFF000?logo=duckdb&logoColor=black)
![LightGBM & XGBoost](https://img.shields.io/badge/Forecasting-LightGBM%20%2B%20XGBoost-2E7D32)
![PuLP + HiGHS](https://img.shields.io/badge/Optimization-PuLP%204%20%2B%20HiGHS-1565C0)
![MLflow & Evidently](https://img.shields.io/badge/MLOps-MLflow%20%2B%20Evidently-0194E2)
![FastAPI & Docker](https://img.shields.io/badge/Serving-FastAPI%20%2B%20Docker-009688?logo=fastapi&logoColor=white)

---

## 1. Resumen ejecutivo e impacto de negocio

En retail y e-commerce, fijar precios estáticos o decidir descuentos de forma intuitiva destruye margen en productos inelásticos y genera quiebres de stock en productos de alta rotación. Este repositorio implementa una plataforma completa que conecta **ingeniería de datos en SQL (DuckDB)**, **forecasting temporal *walk-forward***, **econometría de precios**, **Investigación de Operaciones (MILP + Monte Carlo)** y **observabilidad MLOps (MLflow + Evidently 0.7)** en un microservicio REST listo para producción.

### Impacto de negocio: Precio estático vs. Optimización dinámica (Horizonte 7 días · 15 SKUs · 3 Regiones)

| Política de precios e inventario | Ingresos (7 días) | Margen bruto (7 días) | Lift vs. precio estático | Riesgo / incertidumbre |
| :--- | :---: | :---: | :---: | :--- |
| **Precio estático (`base_price`)** | `$1,242,300` | `$509,750` | — (Referencia) | Baseline sin ajuste por elasticidad ni escasez |
| **Optimización dinámica (PuLP MILP determinístico)** | **`$1,276,796`** | **`$622,292`** | **`+$112,542` (`+22.08%`)** | Óptimo global bajo demanda esperada y restricciones activas |
| **Optimización dinámica — Monte Carlo P50 (Mediana)** | `$1,161,073` | **`$566,253`** | **`+$56,503` (`+11.08%`)** | **`100%`** prob. de superar el margen estático (1,000 escenarios) |
| **Intervalo de confianza Monte Carlo (P10 – P90)** | `$1.12M – $1.20M` | **`$546,264 – $583,151`** | **`+7.16%` a `+14.40%`** | Incluso en escenario adverso (P10) supera al precio estático |

### Tabla de contenidos
- [1. Resumen ejecutivo e impacto de negocio](#1-resumen-ejecutivo-e-impacto-de-negocio)
- [2. Guía rápida (FAQ)](#2-guía-rápida-faq)
- [3. Arquitectura del sistema](#3-arquitectura-del-sistema)
- [4. Stack tecnológico y estructura del repositorio](#4-stack-tecnológico-y-estructura-del-repositorio)
- [5. Decisiones de ingeniería y trade-offs](#5-decisiones-de-ingeniería-y-trade-offs)
- [6. Evaluación, resultados y comparativa](#6-evaluación-resultados-y-comparativa)
- [7. Evidencia de ejecución y observabilidad (`docs/images/`)](#7-evidencia-de-ejecución-y-observabilidad-docsimages)
- [8. Requisitos previos y cómo reproducir paso a paso](#8-requisitos-previos-y-cómo-reproducir-paso-a-paso)
- [9. Interfaz de uso y contrato de entrada/salida](#9-interfaz-de-uso-y-contrato-de-entradasalida)
- [10. Despliegue, CI/CD, monitoreo y gobernanza](#10-despliegue-cicd-monitoreo-y-gobernanza)
- [11. Autor y créditos](#11-autor-y-créditos)

---

## 2. Guía rápida (FAQ)

| Pregunta | Respuesta |
| :--- | :--- |
| **¿Por dónde empiezo?** | Ejecuta `uv sync` y luego `make pipeline` (corre todo el flujo end-to-end en local en `< 1 min`). |
| **¿Dónde se define la configuración e hiperparámetros?** | [`config/settings.yaml`](config/settings.yaml) (validado con Pydantic en [`src/demand_pricing/config.py`](src/demand_pricing/config.py)). |
| **¿Dónde se construyen las features temporales sin leakage?** | [`sql/01_staging_clean.sql`](sql/01_staging_clean.sql), [`sql/02_feature_engineering.sql`](sql/02_feature_engineering.sql) y [`sql/03_elasticity_dataset.sql`](sql/03_elasticity_dataset.sql) ejecutados en DuckDB. |
| **¿Dónde están los modelos de ML, econometría y MILP?** | Forecasting en [`train_models.py`](src/demand_pricing/forecasting/train_models.py), elasticidad OLS (`HC3`) en [`price_elasticity.py`](src/demand_pricing/elasticity/price_elasticity.py), MILP en [`optimizer.py`](src/demand_pricing/optimization/optimizer.py) y Monte Carlo en [`monte_carlo.py`](src/demand_pricing/optimization/monte_carlo.py). |
| **¿Cómo corro pruebas y linter?** | Ejecuta `make lint` y `make test` (16 pruebas automatizadas cubriendo SQL leakage, ML, optimización, drift y API). |
| **¿Dónde veo la API, MLflow y la Model Card?** | API con `make api` (`http://127.0.0.1:8000/docs` y `/monitoring/report`), MLflow en `:5000` y supuestos/riesgos en [`docs/model_card.md`](docs/model_card.md). |

---

## 3. Arquitectura del sistema

```mermaid
flowchart LR
    A["Generador Sintético (Parquet)"] --> B["DuckDB SQL<br/>(CTEs + Window Functions)"]
    B --> C["Forecasting Walk-Forward<br/>(Baseline + LightGBM + XGBoost)"]
    B --> D["Elasticidad Precio<br/>(statsmodels Log-Log OLS HC3)"]
    C --> E["Optimización MILP<br/>(PuLP 4 + HiGHS)"]
    D --> E
    E --> F["Simulación Monte Carlo<br/>(1,000 escenarios)"]
    C --> G["MLflow Tracking"]
    D --> G
    E --> G
    C --> H["Evidently 0.7 Drift Reports"]
    G --> I["FastAPI + Docker Multi-stage"]
    I --> J["Azure Container Apps<br/>(ghcr.io · Scale-to-Zero ~$0/mes)"]
```

---

## 4. Stack tecnológico y estructura del repositorio

### Stack tecnológico

| Capa | Tecnologías | Propósito |
| :--- | :--- | :--- |
| **Datos y SQL** | `DuckDB`, `pandas`, `pyarrow` | Almacén analítico local embebido, CTEs, *Window Functions* sin *leakage* y Parquet |
| **Forecasting y econometría** | `LightGBM`, `XGBoost`, `scikit-learn`, `statsmodels` | Pronóstico *walk-forward* multi-modelo y regresión log-log con SE robustos `HC3` |
| **Optimización y riesgo** | `PuLP 4`, `HiGHS (highspy)`, `NumPy` | Programación lineal entera mixta (MILP) y simulación Monte Carlo vectorizada |
| **MLOps y observabilidad** | `MLflow`, `Evidently 0.7` | Tracking de experimentos/artefactos y reportes de *Data Drift* y desempeño |
| **Serving, CI y Cloud** | `FastAPI`, `Uvicorn`, `Pydantic v2`, `Docker`, `uv`, `GitHub Actions`, `Azure Container Apps` | API REST tipada, imagen multi-stage, CI (`ruff` + `pytest`) y despliegue *serverless* |

### Estructura del repositorio

```text
demand-pricing-mlops/
├── .github/workflows/
│   └── ci.yml                          # CI: ruff + pytest + Docker multi-stage + push ghcr.io
├── config/
│   └── settings.yaml                   # Configuración centralizada (validada con Pydantic)
├── docker/
│   └── Dockerfile                      # Imagen multi-stage slim (uv + libgomp1 + non-root)
├── docs/
│   ├── model_card.md                   # Model Card ejecutiva (supuestos, riesgos y limitaciones)
│   └── images/                         # Capturas de MLflow, Evidently, Swagger y Azure live
├── sql/
│   ├── 01_staging_clean.sql            # Limpieza, deduplicación y calendario cíclico
│   ├── 02_feature_engineering.sql      # CTEs + Window Functions (cero data leakage)
│   └── 03_elasticity_dataset.sql       # Vista log-log excluyendo quiebres de stock
├── src/demand_pricing/
│   ├── config.py                       # Carga tipada con Pydantic
│   ├── data/                           # generate_data.py y warehouse.py (DuckDB)
│   ├── forecasting/                    # baseline.py, validation.py (walk-forward), train_models.py
│   ├── elasticity/                     # price_elasticity.py (Log-log OLS HC3)
│   ├── optimization/                   # optimizer.py (PuLP 4 + HiGHS) y monte_carlo.py
│   ├── monitoring/                     # drift_report.py (Evidently 0.7)
│   ├── api/                            # main.py (create_app + lifespan) y schemas.py
│   └── pipelines/                      # run_all.py (orquestador end-to-end)
├── tests/                              # 16 tests: sql_features, forecasting, elasticity, optimization, monitoring, api
├── .dockerignore
├── .gitignore
├── Makefile
├── pyproject.toml
└── uv.lock
```

*(Los datos generados, artefactos binarios de entrenamiento, `mlflow.db` y `mlruns/` quedan excluidos de Git.)*

---

## 5. Decisiones de ingeniería y trade-offs

- **Almacén analítico embebido (`DuckDB`) + pruebas SQL anti-leakage:** elimina la necesidad de mantener un servidor de BD dedicado para iterar en local, ejecutando CTEs y *window functions* directamente sobre Parquet con pruebas unitarias (`tests/test_sql_features.py`) que verifican cero fuga perturbando fechas futuras.
- **Separación de demanda censurada (`stockout_flag`):** el dataset de elasticidad excluye días con quiebre de stock para evitar subestimar la sensibilidad real al precio.
- **Linealización MILP sobre grilla discreta de precios:** permite incorporar la curva no lineal log-log $Q(p) = Q_0 (p/p_0)^{\hat{\beta}}$ dentro de un problema lineal entero mixto exacto en `PuLP 4 + HiGHS` (incluyendo soporte de precio nacional uniforme `uniform_national_price`), garantizando optimalidad global y cumplimiento de restricciones de margen, inventario y capacidad.
- **Cuantificación de riesgo con Monte Carlo:** en lugar de entregar solo un óptimo determinístico optimista, 1,000 escenarios vectorizados estiman la distribución P10/P50/P90 bajo incertidumbre de demanda y elasticidad.
- **Arquitectura *scale-to-zero* de costo ~$0/mes:** los artefactos compactos de inferencia (`< 20 MB`) se empaquetan en la imagen Docker multi-stage publicada en `ghcr.io`, eliminando costos fijos de bases de datos, VMs o registros privados pagos.

---

## 6. Evaluación, resultados y comparativa

### 6.1 Pronóstico de demanda (*Walk-Forward* · 4 folds de 14 días)

| Modelo | WAPE | MAE | RMSE | Bias | Estado |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `seasonal_baseline` | `21.66%` | `10.967` | `15.680` | `-4.93%` | Referencia |
| **`lightgbm`** | **`16.27%`** | **`8.240`** | **`11.194`** | **`-0.53%`** | **Campeón (~25% menos error)** |
| `xgboost` | `16.45%` | `8.331` | `11.271` | `-0.02%` | Competitivo |

### 6.2 Elasticidad precio-demanda (`statsmodels` Log-Log OLS `HC3`)
- **Significancia estadística:** `100%` (15/15 SKUs con elasticidad negativa y $p < 0.001$).
- **Recuperación vs. *ground truth*:** `MAE = 0.0738` · cobertura IC 95% de `86.7%` · **$R^2$ promedio:** `0.698`.
- **Elasticidad cruzada (competidor):** `+0.255` (frente a `+0.250` real).

### 6.3 Monitoreo de drift y desempeño (`Evidently 0.7`)
- En la ventana más reciente (30 días de diciembre vs. 180 días previos), Evidently detectó *covariate shift* estacional (`6/11` columnas, `54.5%`) confirmando simultáneamente que la precisión del modelo permaneció estable (**WAPE** `14.84%` → **`14.17%`**, `wape_delta = -0.0066`).

### 6.4 Cobertura de pruebas automatizadas (`16 passed` en local y CI)
- `tests/test_sql_features.py` (3): esquema, exclusión de stockouts y **cero data leakage** perturbando fechas futuras.
- `tests/test_forecasting.py` (3): orden temporal estricto, métricas y superioridad de LightGBM/XGBoost sobre baseline.
- `tests/test_elasticity.py` (1): signo negativo, significancia y recuperación del *ground truth*.
- `tests/test_optimization.py` (3): restricciones de stock/capacidad/margen, `uniform_national_price` y cuantiles Monte Carlo.
- `tests/test_monitoring.py` (1): reporte normal + detección de drift bajo shock controlado.
- `tests/test_api.py` (5): `/health`, `/predict/demand`, error `404`, `/optimize/pricing`, `/monitoring/summary` y `/monitoring/report`.

### Lectura honesta de resultados y limitaciones
- **Datos sintéticos controlados:** el generador sintético permite verificar recuperación exacta de elasticidades y cero *leakage*, pero en un entorno retail real existen promociones cruzadas, canibalización entre SKUs y shocks de mercado que pueden alterar las elasticidades estimadas.
- **Brecha determinístico vs. Monte Carlo:** el óptimo determinístico estima `+22.08%` de lift de margen, mientras que la mediana bajo incertidumbre (Monte Carlo P50) modera el lift esperado a `+11.08%` (`+7.16%` a `+14.40%` en P10–P90), reflejando por qué la toma de decisiones de pricing debe evaluarse con intervalos de riesgo y no solo con estimaciones puntuales.

---

## 7. Evidencia de ejecución y observabilidad (`docs/images/`)

### Experimentación en MLflow (`demand-forecasting` y `price-elasticity`)
![Comparativa Walk-Forward en MLflow](docs/images/mlflow_forecasting.png)
![Experimento de Elasticidad en MLflow](docs/images/mlflow_elasticity.png)

### Monitoreo de Data Drift y desempeño con Evidently 0.7
![Evidently Drift Report - Resumen](docs/images/evidently_drift_a.png)
![Evidently Drift Report - Features](docs/images/evidently_drift_b.png)
![Evidently Drift Report - Regression Performance](docs/images/evidently_drift_c.png)

### API REST en acción (Swagger UI y optimización + Monte Carlo)
![Swagger UI FastAPI](docs/images/swagger_api.png)
![Respuesta de Optimización y Monte Carlo en Swagger UI](docs/images/swagger_optimize.png)

### Despliegue Cloud verificado en Azure Container Apps (`mexicocentral`)
> *Despliegue validado en vivo vía HTTPS desde `ghcr.io/rick-lastra/demand-pricing-api:latest` con política scale-to-zero (`min-replicas: 0`, `max-replicas: 1`) y posteriormente dado de baja (`az group delete`) para conservar créditos de Azure for Students en `$0`.*

![Azure Container App Overview](docs/images/azure_container_app.png)
![Swagger UI corriendo en vivo en Azure Container Apps](docs/images/azure_live_swagger.png)

---

## 8. Requisitos previos y cómo reproducir paso a paso

### Requisitos previos
- **Sistema operativo:** Linux o WSL Ubuntu (probado en Ubuntu + Python 3.12).
- **Dependencia de sistema:** `libgomp1` (requerido por LightGBM y XGBoost):
  ```bash
  sudo apt-get update && sudo apt-get install -y libgomp1
  ```
- **Gestor de paquetes:** [`uv`](https://docs.astral.sh/uv/) con `uv.lock`.
- **Opcional:** Docker (para construir/probar el contenedor) y Azure CLI (`az`) para despliegue en Azure Container Apps.

### Instalación, ejecución y validación local

```bash
# 1. Clonar e instalar dependencias exactas desde uv.lock
git clone https://github.com/rick-lastra/demand-pricing-mlops.git
cd demand-pricing-mlops
uv sync

# 2. Ejecutar el pipeline completo (Datos -> DuckDB -> Forecasting -> Elasticidad -> PuLP -> Evidently)
make pipeline

# 3. Validar calidad de código y suite de 16 pruebas
make lint
make test

# 4. Explorar experimentos en MLflow UI (http://127.0.0.1:5000)
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db

# 5. Levantar la API FastAPI (Swagger en http://127.0.0.1:8000/docs y Evidently en /monitoring/report)
make api

# 6. (Opcional) Construir y probar contenedor Docker multi-stage
make docker-build
docker run --rm -p 8000:8000 demand-pricing-api:latest
```

---

## 9. Interfaz de uso y contrato de entrada/salida

### Endpoints expuestos (`http://127.0.0.1:8000`)

| Método | Ruta | Descripción |
| :--- | :--- | :--- |
| `GET` | `/health` | Estado del servicio, versión, modelo campeón y pares SKU-región cargados |
| `POST` | `/predict/demand` | Predicción de demanda, ingresos y utilidad esperados para uno o más SKUs/regiones |
| `POST` | `/optimize/pricing` | Optimización MILP (`PuLP 4 + HiGHS`) + simulación Monte Carlo (P10/P50/P90) |
| `GET` | `/monitoring/summary` | Resumen JSON de *Data Drift* y desempeño generado por Evidently 0.7 |
| `GET` | `/monitoring/report` | Reporte HTML interactivo de Evidently 0.7 listo para navegador |

### Ejemplos de consumo con `curl`

```bash
# Health check
curl -s http://127.0.0.1:8000/health | python -m json.tool

# Predicción de demanda para un SKU y región
curl -s -X POST http://127.0.0.1:8000/predict/demand \
  -H "Content-Type: application/json" \
  -d '{
    "items": [
      {
        "sku_id": "SKU_001",
        "region_id": "CENTRAL",
        "price": 120.0,
        "is_promo": false,
        "competitor_price": 125.0
      }
    ]
  }' | python -m json.tool

# Optimización MILP de precios/inventario + 1,000 simulaciones Monte Carlo
curl -s -X POST http://127.0.0.1:8000/optimize/pricing \
  -H "Content-Type: application/json" \
  -d '{
    "horizon_days": 7,
    "uniform_national_price": false,
    "stock_tightness": 0.90,
    "monte_carlo_simulations": 1000
  }' | python -m json.tool
```

---

## 10. Despliegue, CI/CD, monitoreo y gobernanza

- **CI/CD automático (`.github/workflows/ci.yml`):** ejecuta `ruff`, `pytest` (16 pruebas), construye la imagen Docker multi-stage y la publica automáticamente en **GitHub Container Registry (`ghcr.io`)**.
- **Despliegue costo ~$0/mes en Azure Container Apps (scale-to-zero):** aprovecha `ghcr.io` (gratis) + capa gratuita mensual de Azure Container Apps Consumption (`min-replicas 0`, `max-replicas 1`):

```bash
# 1. Autenticar y verificar regiones permitidas en Azure for Students
az login
az policy assignment list --query "[].parameters.listOfAllowedLocations.value" -o json

# 2. Crear Resource Group y entorno sin costos de logs
az group create --name rg-demand-pricing --location mexicocentral
az containerapp env create \
  --name env-demand-pricing \
  --resource-group rg-demand-pricing \
  --location mexicocentral \
  --logs-destination none

# 3. Desplegar API desde ghcr.io con scale-to-zero
az containerapp create \
  --name demand-pricing-api \
  --resource-group rg-demand-pricing \
  --environment env-demand-pricing \
  --image ghcr.io/<TU_USUARIO>/demand-pricing-api:latest \
  --target-port 8000 \
  --ingress external \
  --cpu 0.5 --memory 1.0Gi \
  --min-replicas 0 --max-replicas 1

# 4. Dar de baja al finalizar una demo para garantizar costo $0 absoluto
az group delete --name rg-demand-pricing --yes --no-wait
```

> **Guardrail financiero:** configura alertas en **Azure Cost Management** en **`$1 USD`** y **`$5 USD`**.

- **Gobernanza y Model Card:** consulta [`docs/model_card.md`](docs/model_card.md) para supuestos económicos, comportamiento ante shocks de elasticidad, limitaciones y política de reentrenamiento.
- **Siguientes pasos de evolución:**
  1. Incorporar elasticidades cruzadas entre SKUs sustitutos (canibalización) dentro del modelo MILP.
  2. Añadir un Quality Gate automatizado en CI que verifique WAPE máximo y factibilidad MILP antes de publicar en `ghcr.io`.
  3. Conectar almacenamiento de snapshots históricos en Blob Storage/S3 para monitoreo continuo de drift semanal.

---

## 11. Autor y créditos

- **Autor:** Ricardo Alejandro Lastra Dueñas
- **Caso de Uso:** Pronóstico de Demanda, Elasticidad de Precio, Optimización Matemática de Precios/Inventario y MLOps end-to-end
- **Fecha:** Diciembre 2026
