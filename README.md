# `demand-pricing-mlops`

> Plataforma end-to-end de **Pronóstico de Demanda, Elasticidad de Precio, Optimización Matemática de Precios/Inventario y MLOps** en Python 3.12 — diseñada para traducir ciencia de datos en impacto medible de margen bruto y desplegarse con costo ~$0/mes en **Azure for Students**.

[![CI](https://github.com/rick-lastra/demand-pricing-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/rick-lastra/demand-pricing-mlops/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![DuckDB](https://img.shields.io/badge/DuckDB-SQL%20CTEs%20%26%20Windows-FFF000?logo=duckdb&logoColor=black)
![LightGBM & XGBoost](https://img.shields.io/badge/Forecasting-LightGBM%20%2B%20XGBoost-2E7D32)
![PuLP + HiGHS](https://img.shields.io/badge/Optimization-PuLP%204%20%2B%20HiGHS-1565C0)
![MLflow & Evidently](https://img.shields.io/badge/MLOps-MLflow%20%2B%20Evidently-0194E2)
![FastAPI & Docker](https://img.shields.io/badge/Serving-FastAPI%20%2B%20Docker-009688?logo=fastapi&logoColor=white)

---

## 1. Resumen Ejecutivo

En retail y e-commerce, fijar precios estáticos o decidir descuentos de forma intuitiva destruye margen en productos inelásticos y genera quiebres de stock en productos de alta rotación. Este repositorio implementa un sistema completo que conecta **ingeniería de datos en SQL**, **Machine Learning temporal**, **econometría de precios**, **Investigación de Operaciones (MILP)** y **observabilidad MLOps** en un servicio REST listo para producción.

### Impacto de Negocio: Precio Estático vs. Optimización Dinámica (Horizonte 7 días · 15 SKUs · 3 Regiones)

| Política de Precios e Inventario | Ingresos (7 días) | Margen Bruto (7 días) | Lift vs. Precio Estático | Riesgo / Incertidumbre |
| :--- | :---: | :---: | :---: | :--- |
| **Precio estático (`base_price`)** | `$1,242,300` | `$509,750` | — (Referencia) | Baseline sin ajuste por elasticidad ni escasez |
| **Optimización dinámica (PuLP MILP determinístico)** | **`$1,276,796`** | **`$622,292`** | **`+$112,542` (`+22.08%`)** | Óptimo global bajo demanda esperada y restricciones activas |
| **Optimización dinámica — Monte Carlo P50 (Mediana)** | `$1,161,073` | **`$566,253`** | **`+$56,503` (`+11.08%`)** | **`100%`** prob. de superar el margen estático (1,000 escenarios) |
| **Intervalo de confianza Monte Carlo (P10 – P90)** | `$1.12M – $1.20M` | **`$546,264 – $583,151`** | **`+7.16%` a `+14.40%`** | Incluso en escenario adverso (P10) supera al precio estático |

> **Nota ejecutiva sobre supuestos y riesgos:** Consulta el análisis completo de supuestos, limitaciones (qué ocurre si la elasticidad cambia bruscamente por un shock de mercado) y política de reentrenamiento en [**`docs/model_card.md`**](docs/model_card.md).

---

## 2. Guía Rápida

| Pregunta | Respuesta |
| :--- | :--- |
| **¿Por dónde empiezo?** | Ejecuta `make pipeline` (o `uv run python -m demand_pricing.pipelines.run_all`) para correr todo el flujo end-to-end en local (`< 1 min`). |
| **¿Dónde se define la configuración y los hiperparámetros?** | [`config/settings.yaml`](config/settings.yaml) (validado con Pydantic en [`src/demand_pricing/config.py`](src/demand_pricing/config.py)): datos, folds *walk-forward*, LightGBM, XGBoost, elasticidad y reglas de optimización. |
| **¿Dónde se construyen las features temporales (SQL)?** | [`sql/01_staging_clean.sql`](sql/01_staging_clean.sql), [`sql/02_feature_engineering.sql`](sql/02_feature_engineering.sql) (CTEs + Window Functions sin *data leakage*) y [`sql/03_elasticity_dataset.sql`](sql/03_elasticity_dataset.sql), ejecutados en DuckDB por [`warehouse.py`](src/demand_pricing/data/warehouse.py). |
| **¿Dónde se definen los modelos de ML y econometría?** | Forecasting *walk-forward* en [`train_models.py`](src/demand_pricing/forecasting/train_models.py) + [`validation.py`](src/demand_pricing/forecasting/validation.py); elasticidad log-log OLS (`HC3`) en [`price_elasticity.py`](src/demand_pricing/elasticity/price_elasticity.py). |
| **¿Dónde están las reglas de negocio, optimización y Monte Carlo?** | MILP (`PuLP 4 + HiGHS` con flag `uniform_national_price`) en [`optimizer.py`](src/demand_pricing/optimization/optimizer.py) y simulación de incertidumbre en [`monte_carlo.py`](src/demand_pricing/optimization/monte_carlo.py). |
| **¿Dónde está el monitoreo de drift y supuestos del modelo?** | Reportes Evidently en [`drift_report.py`](src/demand_pricing/monitoring/drift_report.py) y documentación de supuestos/riesgos en [`docs/model_card.md`](docs/model_card.md). |
| **¿Cómo se expone y despliega?** | API FastAPI en [`main.py`](src/demand_pricing/api/main.py) (`make api` → `/docs`), empaquetada en [`docker/Dockerfile`](docker/Dockerfile) con CI en [`.github/workflows/ci.yml`](.github/workflows/ci.yml) y guía costo ~`$0/mes` en la [Sección 8](#8-instalación-ejecución--prueba). |

---

## 3. Arquitectura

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

### Decisiones Arquitectónicas Clave
- **Linealización MILP sobre grilla discreta de precios:** permite incorporar la curva no lineal log-log $Q(p) = Q_0 (p/p_0)^{\hat{\beta}}$ dentro de un problema lineal entero mixto exacto en `PuLP 4 + HiGHS`, garantizando optimalidad global y cumplimiento estricto de restricciones de negocio.
- **Separación de demanda censurada:** el dataset de elasticidad excluye días con `stockout_flag = TRUE` para evitar subestimar la sensibilidad al precio.
- **Arquitectura *scale-to-zero* en Azure:** los artefactos de inferencia (`< 20 MB`) se empaquetan en la imagen Docker y se publican en `ghcr.io`, eliminando costos fijos de bases de datos, VMs o Azure Container Registry.

---

## 4. Tecnologías Utilizadas

| Capa | Tecnologías | Propósito |
| :--- | :--- | :--- |
| **Datos & SQL** | `DuckDB`, `pandas`, `pyarrow` | Almacén analítico local, CTEs, Window Functions sin *leakage* y exportación Parquet |
| **Forecasting & Econometría** | `LightGBM`, `XGBoost`, `scikit-learn`, `statsmodels` | Pronóstico *walk-forward* multi-modelo y regresión log-log con SE robustos `HC3` |
| **Optimización & Riesgo** | `PuLP 4`, `HiGHS (highspy)`, `NumPy` | Programación lineal entera mixta (MILP) y simulación Monte Carlo vectorizada |
| **MLOps & Observabilidad** | `MLflow`, `Evidently 0.7` | Tracking de experimentos/artefactos y reportes de *Data Drift* y desempeño |
| **Serving, CI & Cloud** | `FastAPI`, `Uvicorn`, `Pydantic v2`, `Docker`, `GitHub Actions`, `Azure Container Apps` | API REST tipada, empaquetado multi-stage, CI automatizado (`ruff` + `pytest`) y despliegue *serverless* |

---

## 5. Estructura del Proyecto

```text
demand-pricing-mlops/
├── .github/workflows/ci.yml        # CI: ruff + pytest + Docker multi-stage build
├── config/settings.yaml            # Configuración centralizada (validada con Pydantic)
├── docker/Dockerfile               # Imagen multi-stage slim (uv + libgomp1 + non-root)
├── docs/
│   ├── model_card.md               # Model Card ejecutiva (supuestos, riesgos, limitaciones)
│   └── images/                     # Capturas de MLflow, Evidently y Swagger UI
├── sql/
│   ├── 01_staging_clean.sql        # Limpieza, deduplicación y calendario cíclico
│   ├── 02_feature_engineering.sql  # CTEs + Window Functions (cero data leakage)
│   └── 03_elasticity_dataset.sql   # Vista log-log excluyendo quiebres de stock
├── src/demand_pricing/
│   ├── config.py                   # Carga tipada con Pydantic
│   ├── data/                       # Generador sintético + orquestador DuckDB
│   ├── forecasting/                # Walk-forward CV, Seasonal Baseline, LightGBM, XGBoost
│   ├── elasticity/                 # Log-log OLS con statsmodels (HC3)
│   ├── optimization/               # MILP PuLP 4 + HiGHS + Monte Carlo vectorizado
│   ├── monitoring/                 # Reportes de drift con Evidently 0.7
│   ├── api/                        # FastAPI app + esquemas Pydantic
│   └── pipelines/                  # Orquestador end-to-end (run_all.py)
├── tests/                          # 16 tests: SQL leakage, forecasting, elasticity, opt, monitoring, API
├── Makefile
├── pyproject.toml
└── uv.lock
```

---

## 6. Evidencias de Observabilidad

### Tracking de Experimentos en MLflow (`demand-forecasting` y `price-elasticity`)
![Comparativa Walk-Forward en MLflow](docs/images/mlflow_forecasting.png)
![Experimento de Elasticidad en MLflow](docs/images/mlflow_elasticity.png)

### Monitoreo de Data Drift y Desempeño con Evidently 0.7
![Evidently Drift Report - Resumen](docs/images/evidently_drift_a.png)
![Evidently Drift Report - Features](docs/images/evidently_drift_b.png)
![Evidently Drift Report - Regression Performance](docs/images/evidently_drift_c.png)

### API REST (`FastAPI` Swagger UI) y Optimización en Vivo
![Swagger UI FastAPI](docs/images/swagger_api.png)
![Respuesta de Optimización y Monte Carlo en Swagger UI](docs/images/swagger_optimize.png)

### Despliegue Verificado en Azure Container Apps (`mexicocentral`)
> *Despliegue validado en vivo vía HTTPS desde `ghcr.io/rick-lastra/demand-pricing-api:latest` con política scale-to-zero (`min-replicas: 0`, `max-replicas: 1`) y posteriormente dado de baja (`az group delete`) para conservar créditos de Azure for Students en `$0`.*

![Azure Container App Overview](docs/images/azure_container_app.png)
![Swagger UI corriendo en vivo en Azure Container Apps](docs/images/azure_live_swagger.png)

---

## 7. Requisitos

- **Sistema operativo:** Linux / WSL Ubuntu (probado en Ubuntu + Python 3.12).
- **Dependencias de sistema:** `libgomp1` (requerido por LightGBM y XGBoost):
  ```bash
  sudo apt-get update && sudo apt-get install -y libgomp1
  ```
- **Gestor de paquetes:** [`uv`](https://docs.astral.sh/uv/) (Python 3.12).
- **Opcional:** Docker (para construir/probar el contenedor) y Azure CLI (`az`) para desplegar en Azure for Students.

---

## 8. Instalación, Ejecución & Prueba

### 8.1 Instalación y Ejecución Local
```bash
# 1. Clonar e instalar dependencias exactas desde uv.lock
uv sync

# 2. Ejecutar el pipeline completo (Datos -> DuckDB -> Forecasting -> Elasticidad -> PuLP -> Evidently)
make pipeline

# 3. Explorar experimentos en MLflow UI (http://127.0.0.1:5000)
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db

# 4. Levantar la API FastAPI (Swagger en http://127.0.0.1:8000/docs y Evidently en /monitoring/report)
make api
```

### 8.2 Pruebas Automatizadas y Linter
```bash
make lint   # uv run ruff check src tests
make test   # uv run pytest -v (16 tests unitarios y de integración)
```

### 8.3 Contenedor Docker Multi-Stage
```bash
make docker-build
docker run --rm -p 8000:8000 demand-pricing-api:latest
```

### 8.4 Despliegue Costo ~$0/mes en Azure for Students
Usa **GitHub Container Registry (`ghcr.io`)** (gratis) + **Azure Container Apps (Consumption)** con *scale-to-zero* (`min-replicas 0`, capa gratuita mensual de 180k vCPU-s, 360k GiB-s y 2M requests):

```bash
# 1. La imagen se publica automáticamente en ghcr.io vía GitHub Actions (ci.yml)
#    (o manualmente con: docker push ghcr.io/<TU_USUARIO>/demand-pricing-api:latest)

# 2. Consultar regiones permitidas en Azure for Students y crear Resource Group + entorno
az login
az policy assignment list --query "[].parameters.listOfAllowedLocations.value" -o json

az group create --name rg-demand-pricing --location mexicocentral
az containerapp env create \
  --name env-demand-pricing \
  --resource-group rg-demand-pricing \
  --location mexicocentral \
  --logs-destination none

# 3. Desplegar API con scale-to-zero y tope de 1 réplica
az containerapp create \
  --name demand-pricing-api \
  --resource-group rg-demand-pricing \
  --environment env-demand-pricing \
  --image ghcr.io/<TU_USUARIO>/demand-pricing-api:latest \
  --target-port 8000 \
  --ingress external \
  --cpu 0.5 --memory 1.0Gi \
  --min-replicas 0 --max-replicas 1

# 4. (Opcional) Dar de baja todo al terminar una demo para costo $0 absoluto
az group delete --name rg-demand-pricing --yes --no-wait
```

> **Guardrail financiero:** configura alertas en **Azure Cost Management** en **`$1 USD`** y **`$5 USD`**.

---

## 9. Validación & Resultados

### 9.1 Pronóstico de Demanda (*Walk-Forward* · 4 folds de 14 días)
| Modelo | WAPE | MAE | RMSE | Bias | Estado |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `seasonal_baseline` | `21.66%` | `10.967` | `15.680` | `-4.93%` | Referencia |
| **`lightgbm`** | **`16.27%`** | **`8.240`** | **`11.194`** | **`-0.53%`** | **Campeón (~25% menos error)** |
| `xgboost` | `16.45%` | `8.331` | `11.271` | `-0.02%` | Competitivo |

### 9.2 Elasticidad Precio-Demanda (`statsmodels` Log-Log OLS `HC3`)
- **Significancia:** `100%` (15/15 SKUs con elasticidad negativa y $p < 0.001$).
- **Recuperación vs. *ground truth*:** `MAE = 0.0738` · cobertura IC 95% de `86.7%` · **$R^2$ promedio:** `0.698`.
- **Elasticidad cruzada (competidor):** `+0.255` (frente a `+0.250` real).

### 9.3 Monitoreo de Drift (`Evidently 0.7`)
- En la ventana más reciente (30 días de diciembre vs. 180 días previos), Evidently detectó *covariate shift* estacional (`6/11` columnas, `54.5%`) confirmando a la vez que la precisión del modelo se mantuvo intacta (**WAPE** `14.84%` → **`14.17%`**, `wape_delta = -0.0066`).

### 9.4 Cobertura de Suite de Pruebas (`pytest` + CI)
Todos los **16 tests** pasan en verde local y en GitHub Actions:
- `tests/test_sql_features.py` (3): esquema, exclusión de stockouts y **cero data leakage** perturbando fechas futuras.
- `tests/test_forecasting.py` (3): orden temporal estricto, métricas y superioridad de LightGBM/XGBoost sobre baseline.
- `tests/test_elasticity.py` (1): signo negativo, significancia estadística y recuperación del *ground truth*.
- `tests/test_optimization.py` (3): restricciones de stock/capacidad/margen, flag `uniform_national_price` y cuantiles Monte Carlo.
- `tests/test_monitoring.py` (1): reporte normal + detección de drift bajo shock controlado.
- `tests/test_api.py` (5): endpoints `/health`, `/predict/demand`, error `404`, `/optimize/pricing`, `/monitoring/summary` y `/monitoring/report`.

---

## 10. Contacto y Créditos

- **Autor:** Ricardo Alejandro Lastra Dueñas
- **Caso de Uso:** Pronóstico de Demanda, Elasticidad de Precio, Optimización Matemática de Precios/Inventario y MLOps
- **Fecha:** Diciembre 2026
