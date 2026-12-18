# Model Card — `demand-pricing-mlops`

> **Versión:** `0.1.0` · **Dominio:** Retail / E-commerce Demand Forecasting, Price Elasticity & Revenue Management · **Última actualización:** Diciembre 2026

---

## 1. Resumen del Sistema y Uso Previsto

`demand-pricing-mlops` es un sistema de decisión de precios e inventario compuesto por tres modelos acoplados y una capa de cuantificación de incertidumbre:

| Componente | Algoritmo / Motor | Rol de Negocio |
| :--- | :--- | :--- |
| **Pronóstico de Demanda** | `LightGBM` (campeón) vs. `XGBoost` y `Seasonal Naive` | Estima la demanda diaria base por `(sku_id, region_id)` en un horizonte de 7–14 días. |
| **Elasticidad Precio-Demanda** | `statsmodels` OLS Log-Log con errores estándar robustos `HC3` | Cuantifica la sensibilidad porcentual de la demanda ante cambios de precio propio y de competencia. |
| **Optimizador de Precios e Inventario** | `PuLP 4 + HiGHS` (MILP linealizado sobre grilla discreta) | Selecciona precios óptimos y asigna stock respetando capacidad de bodega, inventario global y margen mínimo. |
| **Cuantificación de Riesgo** | Simulación Monte Carlo (`N = 1,000` escenarios) | Propaga el error de pronóstico y el error estándar de elasticidad para estimar `P10 / P50 / P90` de margen y riesgo de *stockout*. |

### Uso Previsto
- Soporte a decisiones semanales de *pricing* y reposición de inventario en categorías de retail con historial diario de ventas, precios y promociones.
- Simulación de escenarios *what-if* vía API REST (`POST /predict/demand` y `POST /optimize/pricing`), incluyendo la evaluación de política de precio regional vs. precio nacional uniforme (`uniform_national_price`).

### Usos Fuera de Alcance (*Out-of-Scope*)
- **No** debe usarse para *pricing* automatizado sin supervisión humana (*human-in-the-loop*) ante eventos extremos no vistos en el historial (pandemias, hiperinflación, lanzamientos virales).
- **No** debe extrapolarse fuera de la banda de precios observada (`±15%` sobre `base_price`), donde el supuesto de elasticidad constante deja de cumplirse.
- **No** contempla discriminación de precios personalizada por usuario; opera exclusivamente a nivel agregado `(sku_id, region_id)`.

---

## 2. Datos y Protocolo de Validación

- **Dataset base:** 15 SKUs en 3 categorías (`electronics`, `apparel`, `home`) × 3 regiones (`NORTH`, `CENTRAL`, `SOUTH`) × 730 días (`32,850` registros diarios), generado de forma determinista con elasticidades *ground-truth* conocidas y tasa realista de quiebres de stock (`6.19%`).
- **Prevención de *Data Leakage*:** todas las variables temporales en DuckDB (`sql/02_feature_engineering.sql`) usan exclusivamente ventanas estrictamente pasadas (`LAG` y `ROWS BETWEEN N PRECEDING AND 1 PRECEDING`), verificado mediante prueba unitaria automatizada (`tests/test_sql_features.py`).
- **Demanda censurada:** la vista `mart_elasticity_dataset` (`30,818` filas) excluye días con `stockout_flag = TRUE` para evitar sesgo de atenuación en la elasticidad.
- **Validación temporal:** *walk-forward expanding window* de 4 folds no solapados de 14 días (`train_end < val_start` estricto).

---

## 3. Métricas de Error y Desempeño de Negocio

### 3.1 Pronóstico de Demanda (promedio en 4 folds *walk-forward*)
| Modelo | WAPE | MAE (unidades/día) | RMSE | Forecast Bias |
| :--- | :---: | :---: | :---: | :---: |
| `seasonal_baseline` (`same_dow_mean_4w`) | `21.66%` | `10.967` | `15.680` | `-4.93%` |
| **`lightgbm` (Campeón)** | **`16.27%`** | **`8.240`** | **`11.194`** | **`-0.53%`** |
| `xgboost` | `16.45%` | `8.331` | `11.271` | `-0.02%` |

- **Reducción de error:** `-24.9%` relativo en WAPE respecto al baseline estacional.
- **Sesgo controlado:** `-0.53%` (prácticamente insesgado, evitando tanto sobre-inventario crónico como quiebres sistemáticos).

### 3.2 Estimación de Elasticidad (15 SKUs, Log-Log OLS `HC3`)
| Métrica | Valor | Interpretación |
| :--- | :---: | :--- |
| SKUs con elasticidad negativa y $p < 0.05$ | **100% (15/15)** | Coherencia económica total |
| MAE vs. elasticidad real (*ground truth*) | **`0.0738`** | Alta precisión de recuperación |
| Cobertura del IC 95% | **`86.7%` (13/15)** | Errores estándar bien calibrados |
| Elasticidad cruzada (competencia) | **`+0.255`** | Frente a `+0.250` real |
| $R^2$ promedio | **`0.698`** | Poder explicativo consistente |

### 3.3 Impacto de Negocio (Horizonte 7 días, 45 SKU-regiones)
- **Margen bruto estático (precio base):** `$509,750.04`
- **Margen bruto optimizado (PuLP MILP determinístico):** `$622,291.62` (**`+22.08%`** / `+$112,541.58`)
- **Margen bruto bajo incertidumbre (Monte Carlo, 1,000 escenarios):**
  - **P10 (escenario adverso):** `$546,263.95` (`+7.16%` sobre margen estático)
  - **P50 (mediana):** `$566,252.57` (`+11.08%` sobre margen estático)
  - **P90 (escenario favorable):** `$583,150.69` (`+14.40%` sobre margen estático)
  - **Probabilidad de superar el margen estático:** `100.0%`

---

## 4. Supuestos Críticos

1. **Elasticidad constante local (Log-Log):** dentro de la banda `[-15%, +15%]` respecto al precio base, la demanda responde según $Q(p) = Q_0 (p / p_0)^{\hat{\beta}}$.
2. **Exogeneidad condicional del precio:** controlando por promociones (`is_promo`), precio de competencia, región, día de semana, mes y tendencia, la variación restante del precio permite identificar $\hat{\beta}$ sin confusión.
3. **Independencia entre SKUs propios:** el modelo actual captura elasticidad propia y cruzada frente al competidor, pero no modela canibalización entre SKUs dentro del mismo catálogo.
4. **Distribución de incertidumbre:** en Monte Carlo se asume ruido multiplicativo normal en demanda (calibrado con `residual_rel_std` del campeón) y normalidad asintótica de $\hat{\beta}$ con su error estándar `HC3` (truncada a $\beta \le -0.10$).

---

## 5. Limitaciones, Modos de Falla y Mitigaciones

### 5.1 ¿Qué pasa si la elasticidad cambia bruscamente? (Cambio de Régimen)
**Escenario:** un competidor entra en guerra de precios, aparece un sustituto más barato, ocurre un shock inflacionario o un producto se vuelve tendencia viral.
- **Impacto en el modelo:**
  - Como el estimador OLS pondera igual los 2 años históricos, la elasticidad estimada $\hat{\beta}$ reaccionará con lentitud.
  - Si los clientes se vuelven **más sensibles al precio** ($\beta_{\text{real}}$ más negativa), el optimizador recomendará precios demasiado altos → caída brusca en volumen y exceso de inventario.
  - Si los clientes se vuelven **menos sensibles** ($\beta_{\text{real}}$ menos negativa), el optimizador dejará margen sobre la mesa o provocará quiebres de stock.
- **Detección (Observabilidad):**
  - **Evidently** dispara alertas cuando cambia la distribución de `price_vs_competitor_ratio`, `units_sold` o `prediction` (*Data Drift*) y cuando `wape_delta` o el *Forecast Bias* superan umbrales operativos (ej. `wape_delta > +0.03` o `|bias| > 0.05`).
- **Mitigaciones incorporadas y roadmap:**
  1. **Guardrails duros en el MILP:** límites de cambio de precio (`±15%`) y piso de margen mínimo (`min_margin_pct`) acotan el daño máximo por ciclo.
  2. **Cuantificación de riesgo:** Monte Carlo expone inmediatamente si el escenario P10 compromete metas financieras.
  3. **Evolución en producción:** reestimación con ventanas móviles cortas o *exponential decay weighting* (WLS), más experimentos controlados A/B (*price testing*) para recalibrar elasticidades en regímenes nuevos.

### 5.2 Endogeneidad de Precios en Datos Reales
- En empresas reales, los equipos comerciales suelen subir precios cuando anticipan picos de demanda no observados en las tablas; esto sesga OLS hacia cero (o incluso positivo).
- **Mitigación para producción:** introducir **Variables Instrumentales (2SLS)** (ej. choques de costo de proveedor o precios en otras regiones no correlacionadas) o **Double Machine Learning (EconML)**.

### 5.3 Riesgo de *Stockout* sin Inventario de Seguridad (*Safety Stock*)
- En la simulación Monte Carlo actual, asignar exactamente la demanda media esperada produce una probabilidad promedio de quiebre cercana al `49.5%` (por simetría de la distribución alrededor de la media).
- **Mitigación para producción:** incorporar un término de *safety stock* (modelo *Newsvendor* o restricción de nivel de servicio $\ge 90\%$ usando cuantiles de pronóstico LightGBM `objective="quantile"`).

### 5.4 *Cold-Start* para SKUs Nuevos
- SKUs con `< 30` observaciones válidas se omiten en la estimación individual (`min_observations_per_sku`).
- **Mitigación:** aplicar *shrinkage* jerárquico bayesiano o heredar temporalmente la elasticidad promedio de su `category`.

---

## 6. Gobernanza, Monitoreo y Política de Reentrenamiento

- **Trazabilidad:** cada corrida de forecasting, elasticidad, optimización y monitoreo queda versionada en **MLflow** (`sqlite:///mlflow.db`) con parámetros, métricas y artefactos.
- **Disparadores de reentrenamiento recomendados:**
  - *Programado:* semanal/quincenal sobre la ventana más reciente.
  - *Por evento:* cuando `Evidently` reporte `wape_delta > +0.03` o drift simultáneo en precio de competencia y volumen de ventas.
- **Aprobación operativa:** el output de `POST /optimize/pricing` se recomienda revisar mediante *human-in-the-loop* antes de publicar cambios masivos de precio en producción.
