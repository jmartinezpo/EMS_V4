"""
Generador de escenarios de PV para MPC.

Metodología de errores:
  - Los errores son relativos al pronóstico, adimensionales: (pv_real - pv_hat) / (pv_hat + ε).
  - Solo se usan horas donde pv_hat > DAYTIME_PV_THRESHOLD_FRACTION * capacidad (filtrado diurno).
    Esto elimina el sesgo por concentración de errores nocturnos ≈ 0 que comprimía la distribución.
  - Los escenarios se aplican multiplicativamente: scenario[t] = pv_base[t] * (1 + error_relativo).
    En horas nocturnas (pv_base ≈ 0), los escenarios son automáticamente ≈ 0, sin sesgo artificial.
"""
import warnings
import pandas as pd
import numpy as np
from typing import Optional
from pathlib import Path
import sys

# Agregar el directorio raíz al path para imports
ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

from core.forecast.dayahead import model_persistence

# Umbral mínimo de forecast para considerar una hora como diurna en el cómputo de errores
DAYTIME_PV_THRESHOLD_FRACTION = 0.05
# Muestras mínimas diurnas requeridas para usar distribución histórica
MIN_DAYTIME_SAMPLES = 30


def compute_historical_errors(
    train_df: pd.DataFrame,
    pv_capacity_kw: float
) -> np.ndarray:
    """
    Calcula errores relativos históricos del pronóstico Day-Ahead (persistence).

    Solo incluye horas diurnas (pv_hat > DAYTIME_PV_THRESHOLD_FRACTION * capacidad)
    para evitar el sesgo por concentración de ceros nocturnos en la distribución.

    Args:
        train_df: DataFrame con índice datetime y columna 'pv_real'
        pv_capacity_kw: Capacidad FV del sistema escalado (kW)

    Returns:
        Array 1D de errores relativos adimensionales: (pv_real - pv_hat) / (pv_hat + ε)
    """
    errors_list = []
    threshold_kw = DAYTIME_PV_THRESHOLD_FRACTION * pv_capacity_kw
    epsilon = 1e-6  # evitar división por cero

    unique_dates = sorted(set(train_df.index.date))

    for date in unique_dates:
        day_data = train_df[train_df.index.date == date].copy()

        if len(day_data) != 24:
            continue

        train_sub = train_df[train_df.index.date < date].copy()

        if len(train_sub) < 24:
            continue

        try:
            pv_da_hat = model_persistence(train_sub, day_data)
            pv_real = day_data['pv_real'].values
            pv_hat_vals = pv_da_hat.values

            # Filtrar solo horas diurnas donde el forecast es significativo
            daytime_mask = pv_hat_vals > threshold_kw
            if not daytime_mask.any():
                continue

            pv_real_day = pv_real[daytime_mask]
            pv_hat_day = pv_hat_vals[daytime_mask]

            # Error relativo adimensional
            rel_errors = (pv_real_day - pv_hat_day) / (pv_hat_day + epsilon)

            # Limitar a [-1.5, 1.5] (cobertura amplia, físicamente razonable)
            rel_errors = np.clip(rel_errors, -1.5, 1.5)
            errors_list.extend(rel_errors)

        except Exception as e:
            warnings.warn(
                f"Cómputo de error histórico falló en día {date}: {type(e).__name__}: {e}",
                RuntimeWarning
            )
            continue

    if len(errors_list) < MIN_DAYTIME_SAMPLES:
        warnings.warn(
            f"Muestras insuficientes para estimar distribución de errores "
            f"({len(errors_list)} < {MIN_DAYTIME_SAMPLES}); usando fallback sintético N(0, 0.15).",
            RuntimeWarning
        )
        return np.random.default_rng(42).normal(0, 0.15, size=MIN_DAYTIME_SAMPLES)

    return np.array(errors_list)


def generate_pv_scenarios(
    pv_forecast: pd.Series,
    num_scenarios: int = 10,
    method: str = "quantile",
    train_df: Optional[pd.DataFrame] = None,
    pv_capacity_kw: Optional[float] = None,
    random_state: int = 42
) -> pd.DataFrame:
    """
    Genera escenarios de PV desde pronóstico base usando errores relativos históricos.

    Args:
        pv_forecast: Serie con pronóstico base (pv_ID_hat o pv_DA_hat)
        num_scenarios: Número de escenarios a generar
        method: Método de generación ("quantile", "bootstrap", "normal")
        train_df: DataFrame de entrenamiento para calcular errores históricos (opcional)
        pv_capacity_kw: Capacidad FV para validación y umbral diurno (opcional)
        random_state: Semilla para reproducibilidad en métodos estocásticos (default=42)

    Returns:
        DataFrame de shape (H, N) donde H=horizonte, N=num_scenarios
        Columnas: scenario_0, scenario_1, ..., scenario_{N-1}
    """
    rng = np.random.default_rng(random_state)

    pv_base = pv_forecast.values
    H = len(pv_base)

    if train_df is not None and pv_capacity_kw is not None:
        historical_errors = compute_historical_errors(train_df, pv_capacity_kw)
    else:
        # Sin datos históricos: distribución normal relativa σ=15% (adimensional)
        historical_errors = rng.normal(0, 0.15, size=100)

    if method == "quantile":
        scenarios = _generate_quantile_scenarios(pv_base, historical_errors, num_scenarios)
    elif method == "bootstrap":
        scenarios = _generate_bootstrap_scenarios(pv_base, historical_errors, num_scenarios, H, rng)
    elif method == "normal":
        scenarios = _generate_normal_scenarios(pv_base, historical_errors, num_scenarios, H, rng)
    else:
        raise ValueError(f"Método desconocido: {method}. Use 'quantile', 'bootstrap', o 'normal'")

    # Clipping físico final
    scenarios = np.clip(scenarios, 0, None)
    if pv_capacity_kw is not None:
        scenarios = np.clip(scenarios, 0, pv_capacity_kw)

    scenario_dict = {f'scenario_{i}': scenarios[:, i] for i in range(num_scenarios)}
    return pd.DataFrame(scenario_dict)


def _generate_quantile_scenarios(
    pv_base: np.ndarray,
    historical_errors: np.ndarray,
    num_scenarios: int
) -> np.ndarray:
    """
    Genera escenarios usando percentiles del error relativo histórico.

    Aplicación multiplicativa: scenario[t] = pv_base[t] * (1 + error_pct)
    En horas nocturnas (pv_base ≈ 0), los escenarios son automáticamente ≈ 0.
    """
    H = len(pv_base)

    if num_scenarios == 1:
        percentiles = [50.0]
    else:
        percentiles = np.linspace(10, 90, num_scenarios)

    # Percentiles del error relativo adimensional
    error_percentiles = np.percentile(historical_errors, percentiles)

    scenarios = np.zeros((H, num_scenarios))
    for i, rel_error in enumerate(error_percentiles):
        # Multiplicativo: la incertidumbre escala con la magnitud del forecast
        scenarios[:, i] = pv_base * (1.0 + rel_error)

    return scenarios


def _generate_bootstrap_scenarios(
    pv_base: np.ndarray,
    historical_errors: np.ndarray,
    num_scenarios: int,
    horizon: int,
    rng: np.random.Generator
) -> np.ndarray:
    """
    Genera escenarios remuestreando (bootstrap) errores relativos históricos.
    Aplicación multiplicativa por hora para preservar estructura temporal.
    """
    scenarios = np.zeros((horizon, num_scenarios))
    for i in range(num_scenarios):
        sampled_errors = rng.choice(historical_errors, size=horizon)
        scenarios[:, i] = pv_base * (1.0 + sampled_errors)
    return scenarios


def _generate_normal_scenarios(
    pv_base: np.ndarray,
    historical_errors: np.ndarray,
    num_scenarios: int,
    horizon: int,
    rng: np.random.Generator
) -> np.ndarray:
    """
    Genera escenarios usando distribución normal ajustada al error relativo histórico.
    Aplicación multiplicativa para preservar estructura temporal.
    """
    error_mean = np.mean(historical_errors)
    error_std = np.std(historical_errors)

    # Mínimo razonable para std relativa (10%)
    if error_std < 0.01:
        error_std = 0.10

    scenarios = np.zeros((horizon, num_scenarios))
    for i in range(num_scenarios):
        rel_errors = rng.normal(error_mean, error_std, size=horizon)
        scenarios[:, i] = pv_base * (1.0 + rel_errors)

    return scenarios
