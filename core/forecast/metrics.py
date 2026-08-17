"""
Métricas para evaluación de pronósticos.
"""
import numpy as np
import pandas as pd


def rmse(y_true, y_pred):
    """
    Calcula el Root Mean Squared Error.
    
    Args:
        y_true: Series o array con valores reales
        y_pred: Series o array con valores pronosticados
    
    Returns:
        float: RMSE
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # Filtrar NaN si existen
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    
    if len(y_true) == 0:
        return np.nan
    
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


def mae(y_true, y_pred):
    """
    Calcula el Mean Absolute Error.
    
    Args:
        y_true: Series o array con valores reales
        y_pred: Series o array con valores pronosticados
    
    Returns:
        float: MAE
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # Filtrar NaN si existen
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    
    if len(y_true) == 0:
        return np.nan
    
    return np.mean(np.abs(y_true - y_pred))


def mape(y_true, y_pred):
    """
    Calcula el Mean Absolute Percentage Error.
    
    Args:
        y_true: Series o array con valores reales
        y_pred: Series o array con valores pronosticados
    
    Returns:
        float: MAPE (en porcentaje, 0-100)
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # Filtrar NaN y valores cero en y_true
    mask = ~(np.isnan(y_true) | np.isnan(y_pred) | (y_true == 0))
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    
    if len(y_true) == 0:
        return np.nan
    
    return 100.0 * np.mean(np.abs((y_true - y_pred) / y_true))

