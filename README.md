# EMS_V4 — EMS para microrredes aisladas PV+BESS

Sistema de Gestión de Energía (EMS) para una microrred fotovoltaica aislada con almacenamiento en baterías (BESS). Integra pronóstico fotovoltaico day-ahead/intradía, optimización lineal (LP) determinística y control predictivo estocástico (MPC two-stage) sobre cinco arquetipos de carga rural colombianos.

Este repositorio es el código fuente de la tesis:

> Martínez Portilla, J. (2026). *Gestión de Energía Basada en Pronósticos Fotovoltaicos para Microrredes Aisladas tipo PV+BESS en Zonas Rurales Colombianas*. Tesis de Maestría en Ingeniería Eléctrica, Universidad Nacional de Colombia.

## Requisitos

- Python 3.9 o superior (el pipeline fue ejecutado en desarrollo con Python 3.13; no hay un archivo de proyecto que fije una versión mínima explícita).
- Dependencias: ver [`requirements.txt`](requirements.txt).

## Instalación

```bash
git clone https://github.com/jmartinezpo/EMS_V4.git
cd EMS_V4
python -m venv venv
source venv/bin/activate   # En Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Ejecución del pipeline

Los cuatro runners se ejecutan en orden porque cada uno consume los archivos que el anterior escribe en `data/raw/` o `data/processed/`. Solo `runners/labeling.py` recibe argumentos de línea de comandos; los otros tres los leen de `data/raw/site_config.json`.

```bash
python runners/labeling.py --lat 4.638633 --lon -74.085440 --date 2024-09-27
python runners/forecast.py
python runners/lp.py
python runners/mpc.py
```

`runners/labeling.py` descarga un año de irradiancia (GHI) desde NASA POWER para el sitio y la fecha objetivo, etiqueta cada día como `clear`/`partial`/`cloudy` y separa entrenamiento/prueba sin fuga de información. `runners/forecast.py` genera los pronósticos day-ahead (persistencia y SARIMAX, con selección por RMSE de backtest) e intradía (correcciones en bloque a las horas 6, 9 y 12). `runners/lp.py` resuelve el despacho óptimo determinístico (LP, HiGHS) para los cinco arquetipos de carga. `runners/mpc.py` genera escenarios de PV y resuelve el control predictivo estocástico multiescenario con seguimiento (tracking) al despacho LP.

`runners/plot_archetypes.py` es un script auxiliar que solo grafica los perfiles de carga de `data/archetypes/`; no forma parte de la cadena de dependencias anterior.

## Configuración

- `config/system.yaml`: parámetros del sistema (BESS, PV, timestep). Es el único de los cuatro YAML de `config/` que el código lee efectivamente.
- `config/data_sources.yaml`, `config/paths.yaml`, `config/thresholds.yaml`: se conservan como documentación de diseño, pero el pipeline actual no los lee en tiempo de ejecución (ver auditoría interna para el detalle).
- `data/raw/site_config.json`: ubicación geográfica y fecha objetivo, generado por `runners/labeling.py`.

## Estructura del repositorio

```
EMS_V4/
  config/                       # system.yaml (usado), data_sources.yaml, paths.yaml, thresholds.yaml (no leídos por el código)
  core/
    data_io/nasa_loader.py      # descarga de GHI horario desde NASA POWER
    labeling/labeling.py        # PV_real = GHI/1000 * P_nom, etiquetado clear/partial/cloudy, split train/test
    forecast/dayahead.py        # modelos persistencia / SARIMAX(1,0,1)(1,0,1)_24 / regresión GHI (oracle) + backtest 15 días
    forecast/intraday.py        # corrección intradía por bloques en horas 6, 9, 12
    forecast/metrics.py         # RMSE, MAE, MAPE
    lp/model.py                 # LP determinístico (scipy.optimize.linprog, HiGHS), 121 variables
    lp/eval.py                  # KPIs del despacho LP
    mpc/scenario_generator.py   # escenarios PV por percentiles de error histórico (10 escenarios, semilla 42)
    mpc/model.py                # MPC estocástico multiescenario con tracking al LP, 649 variables
    mpc/solver.py                # wrapper de linprog para el MPC
    mpc/eval.py                  # KPIs y comparación LP vs. MPC
  runners/
    labeling.py                 # CLI: --lat --lon --date
    forecast.py                 # sin argumentos
    lp.py                       # sin argumentos
    mpc.py                      # sin argumentos
    plot_archetypes.py          # auxiliar: grafica los 5 arquetipos de carga
  data/
    archetypes/                 # 5 perfiles de carga horarios (CSV) — insumo fijo del repositorio
    raw/, processed/, nasa_cache/   # generados por el pipeline (ignorados en git, ver .gitignore)
  results/                       # figuras y tablas generadas por el pipeline (ignorado en git)
  experiments/
    select_days.py              # selección de los 24 días representativos del experimento multi-sitio
    run_one_day.py               # orquestador que corre el pipeline completo sobre un día
    analysis/                    # consolidación y análisis cruzado de las 24 corridas
  requirements.txt
  README.md
```

## Fuente de datos

Los datos de irradiancia (GHI) provienen de [NASA POWER](https://power.larc.nasa.gov/) (parámetro `ALLSKY_SFC_SW_DWN`, comunidad `RE`), un servicio público sin necesidad de credenciales, API key ni registro.

## Cómo citar este trabajo

```bibtex
@mastersthesis{martinez2026ems,
  author = {Mart{\'i}nez Portilla, Juli{\'a}n},
  title  = {Gesti{\'o}n de Energ{\'i}a Basada en Pron{\'o}sticos Fotovoltaicos para Microrredes Aisladas tipo PV+BESS en Zonas Rurales Colombianas},
  school = {Universidad Nacional de Colombia},
  year   = {2026},
  type   = {Tesis de Maestr{\'i}a en Ingenier{\'i}a El{\'e}ctrica}
}
```

## Licencia

Este proyecto está bajo la licencia MIT — ver [LICENSE](LICENSE).
