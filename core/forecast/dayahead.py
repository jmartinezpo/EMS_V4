"""
Módulo para pronósticos day-ahead de PV.
"""
import pandas as pd
import numpy as np
from typing import Dict, Tuple
import warnings
warnings.filterwarnings('ignore')

try:
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False
    print("Warning: statsmodels not available, SARIMAX model will be skipped")

from sklearn.linear_model import LinearRegression
import yaml
from pathlib import Path

from core.forecast.metrics import rmse, mae, mape


def model_persistence(train_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.Series:
    """
    Modelo de persistencia climatológica horaria.
    
    Para cada hora h (0-23), pronóstico = promedio de pv_real de todos los días de train con esa hora.
    
    Args:
        train_df: DataFrame de entrenamiento con columna 'pv_real'
        test_df: DataFrame del día objetivo (24 horas)
    
    Returns:
        Series con pronóstico (24 horas, índice igual a test_df.index)
    """
    y_hat = pd.Series(index=test_df.index, dtype=float)

    for hour in range(24):
        hour_data = train_df[train_df.index.hour == hour]['pv_real']
        mean_value = hour_data.mean()

        if np.isnan(mean_value):
            warnings.warn(
                f"Persistencia: hora {hour} sin datos en train; rellenando con 0.0",
                RuntimeWarning
            )
            mean_value = 0.0

        hour_mask = test_df.index.hour == hour
        y_hat.loc[hour_mask] = mean_value

    return y_hat


def model_sarimax(train_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.Series:
    """
    Modelo SARIMAX estacional (24 horas).
    
    Args:
        train_df: DataFrame de entrenamiento con columna 'pv_real'
        test_df: DataFrame del día objetivo (24 horas)
    
    Returns:
        Series con pronóstico (24 horas, índice igual a test_df.index)
    """
    if not HAS_STATSMODELS:
        # Si no hay statsmodels, devolver persistencia como fallback
        return model_persistence(train_df, test_df)
    
    try:
        # Construir serie temporal
        y = train_df['pv_real'].asfreq('H')
        
        # Ajustar modelo SARIMAX
        # order = (p, d, q), seasonal_order = (P, D, Q, s)
        model = SARIMAX(y, order=(1, 0, 1), seasonal_order=(1, 0, 1, 24))
        fitted_model = model.fit(disp=False)
        
        # Pronosticar 24 pasos hacia adelante
        forecast = fitted_model.get_forecast(steps=24)
        y_hat = forecast.predicted_mean
        
        # Alinear índice con test_df
        y_hat.index = test_df.index
        
        return y_hat
    except Exception as e:
        print(f"  Warning: SARIMAX failed ({e}), using persistence as fallback")
        return model_persistence(train_df, test_df)


def model_ghi_regression(train_df: pd.DataFrame, test_df: pd.DataFrame, 
                         pv_capacity_kw: float) -> pd.Series:
    """
    Modelo de regresión lineal GHI → PV.
    
    Args:
        train_df: DataFrame de entrenamiento con columnas 'pv_real' y 'ghi'
        test_df: DataFrame del día objetivo con columna 'ghi'
        pv_capacity_kw: Capacidad nominal del sistema FV
    
    Returns:
        Series con pronóstico (24 horas, índice igual a test_df.index)
    """
    # Usar solo horas diurnas (ghi > 0)
    train_daytime = train_df[train_df['ghi'] > 0].copy()
    
    if len(train_daytime) < 10:
        # Si no hay suficientes datos diurnos, usar persistencia
        return model_persistence(train_df, test_df)
    
    # Ajustar regresión lineal
    X_train = train_daytime[['ghi']].values
    y_train = train_daytime['pv_real'].values
    
    reg = LinearRegression()
    reg.fit(X_train, y_train)
    
    # Pronosticar para el día objetivo
    X_test = test_df[['ghi']].values
    y_hat = reg.predict(X_test)
    
    # Forzar a estar en [0, pv_capacity]
    y_hat = np.clip(y_hat, 0, pv_capacity_kw)
    
    # Crear Series con índice de test_df
    y_hat_series = pd.Series(y_hat, index=test_df.index)
    
    return y_hat_series


def run_dayahead_forecast(train_df: pd.DataFrame, test_df: pd.DataFrame,
                          pv_capacity_kw: float) -> Dict:
    """
    Ejecuta pronósticos day-ahead con 3 modelos y backtesting.
    
    Args:
        train_df: DataFrame con índice datetime, columnas al menos ['pv_real', 'ghi', 'label']
        test_df: DataFrame del día objetivo n (24 horas)
        pv_capacity_kw: Capacidad nominal del sistema FV
    
    Returns:
        dict con:
            'models': {
                'persistence': {'y_hat': Series, 'metrics_backtest': {...}, 'metrics_test': {...}},
                'sarimax': {...},
                'ghi_regression': {...},
            }
            'best_model_name': str
    """
    print("\n=== Day-Ahead Forecasting ===")
    
    # Verificar que test_df tiene 24 horas
    assert len(test_df) == 24, f"test_df debe tener 24 horas, tiene {len(test_df)}"
    
    results = {
        'models': {},
        'best_model_name': None
    }
    
    # Extraer días únicos del train para backtesting
    unique_dates = sorted(set(train_df.index.date))
    backtest_days = min(15, len(unique_dates))
    backtest_dates = unique_dates[-backtest_days:] if len(unique_dates) >= backtest_days else unique_dates
    
    print(f"  Backtesting con {len(backtest_dates)} días")
    
    # Inicializar acumuladores de métricas para backtesting
    backtest_metrics = {
        'persistence': {'rmse': [], 'mae': [], 'mape': []},
        'sarimax': {'rmse': [], 'mae': [], 'mape': []},
        'ghi_regression': {'rmse': [], 'mae': [], 'mape': []}
    }
    
    # Backtesting
    print("  Ejecutando backtesting...")
    for backtest_date in backtest_dates:
        train_sub = train_df[train_df.index.date < backtest_date].copy()
        test_sub = train_df[train_df.index.date == backtest_date].copy()
        
        if len(test_sub) != 24:
            continue
        
        if len(train_sub) < 100:
            continue
        
        # Modelo 1: Persistencia
        try:
            y_hat_pers = model_persistence(train_sub, test_sub)
            backtest_metrics['persistence']['rmse'].append(rmse(test_sub['pv_real'], y_hat_pers))
            backtest_metrics['persistence']['mae'].append(mae(test_sub['pv_real'], y_hat_pers))
            backtest_metrics['persistence']['mape'].append(mape(test_sub['pv_real'], y_hat_pers))
        except Exception as e:
            print(f"    Warning: Persistence failed for {backtest_date}: {e}")
        
        # Modelo 2: SARIMAX
        try:
            y_hat_sarimax = model_sarimax(train_sub, test_sub)
            backtest_metrics['sarimax']['rmse'].append(rmse(test_sub['pv_real'], y_hat_sarimax))
            backtest_metrics['sarimax']['mae'].append(mae(test_sub['pv_real'], y_hat_sarimax))
            backtest_metrics['sarimax']['mape'].append(mape(test_sub['pv_real'], y_hat_sarimax))
        except Exception as e:
            print(f"    Warning: SARIMAX failed for {backtest_date}: {e}")
        
        # Modelo 3: GHI Regression
        try:
            y_hat_ghi = model_ghi_regression(train_sub, test_sub, pv_capacity_kw)
            backtest_metrics['ghi_regression']['rmse'].append(rmse(test_sub['pv_real'], y_hat_ghi))
            backtest_metrics['ghi_regression']['mae'].append(mae(test_sub['pv_real'], y_hat_ghi))
            backtest_metrics['ghi_regression']['mape'].append(mape(test_sub['pv_real'], y_hat_ghi))
        except Exception as e:
            print(f"    Warning: GHI Regression failed for {backtest_date}: {e}")
    
    # Promediar métricas de backtesting
    print("  Calculando métricas promedio de backtesting...")
    for model_name in backtest_metrics.keys():
        metrics_avg = {}
        for metric_name in ['rmse', 'mae', 'mape']:
            values = backtest_metrics[model_name][metric_name]
            if len(values) > 0:
                metrics_avg[metric_name] = np.mean(values)
            else:
                metrics_avg[metric_name] = np.nan
        
        results['models'][model_name] = {
            'metrics_backtest': metrics_avg
        }
    
    # Pronóstico del día objetivo usando TODO el train_df
    print("  Generando pronósticos para el día objetivo...")
    
    # Persistencia
    y_hat_pers_test = model_persistence(train_df, test_df)
    results['models']['persistence']['y_hat'] = y_hat_pers_test
    results['models']['persistence']['metrics_test'] = {
        'rmse': rmse(test_df['pv_real'], y_hat_pers_test),
        'mae': mae(test_df['pv_real'], y_hat_pers_test),
        'mape': mape(test_df['pv_real'], y_hat_pers_test)
    }
    
    # SARIMAX
    y_hat_sarimax_test = model_sarimax(train_df, test_df)
    results['models']['sarimax']['y_hat'] = y_hat_sarimax_test
    results['models']['sarimax']['metrics_test'] = {
        'rmse': rmse(test_df['pv_real'], y_hat_sarimax_test),
        'mae': mae(test_df['pv_real'], y_hat_sarimax_test),
        'mape': mape(test_df['pv_real'], y_hat_sarimax_test)
    }
    
    # GHI Regression
    y_hat_ghi_test = model_ghi_regression(train_df, test_df, pv_capacity_kw)
    results['models']['ghi_regression']['y_hat'] = y_hat_ghi_test
    results['models']['ghi_regression']['metrics_test'] = {
        'rmse': rmse(test_df['pv_real'], y_hat_ghi_test),
        'mae': mae(test_df['pv_real'], y_hat_ghi_test),
        'mape': mape(test_df['pv_real'], y_hat_ghi_test)
    }
    
    # Seleccionar mejor modelo operativo basado en RMSE promedio del backtest
    # Solo considerar modelos operativos (excluir oracle)
    operational_models = ["persistence", "sarimax"]
    best_rmse = np.inf
    best_model = None
    
    for model_name in operational_models:
        if model_name in results['models']:
            rmse_avg = results['models'][model_name]['metrics_backtest'].get('rmse', np.inf)
            if not np.isnan(rmse_avg) and rmse_avg < best_rmse:
                best_rmse = rmse_avg
                best_model = model_name
    
    if best_model is None:
        # Si todos fallaron, usar persistencia como default
        best_model = 'persistence'
    
    # Agregar información al diccionario de resultados
    results['best_model'] = best_model
    results['best_model_name'] = best_model  # Mantener compatibilidad
    results['operational_models'] = operational_models
    results['oracle_model'] = 'ghi_regression'
    
    print(f"  Mejor modelo operativo (backtest RMSE): {best_model} (RMSE={best_rmse:.3f})")
    print(f"  Modelo oracle (solo referencia): ghi_regression")
    
    return results

