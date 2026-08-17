"""
Módulo para corrección intradía de pronósticos.
"""
import pandas as pd
import numpy as np


def intraday_blocked(
    pv_da: pd.Series,
    pv_real: pd.Series,
    pv_capacity_kw: float,
    update_hours: list[int] = [6, 9, 12],
) -> pd.Series:
    """
    Corrige el pronóstico day-ahead por bloques intradía.
    
    Args:
        pv_da: Serie de 24 valores (índice por hora del día, 0-23).
        pv_real: Serie de 24 valores de potencia real (solo para simulación/evaluación).
        pv_capacity_kw: Capacidad FV máxima para recortar valores.
        update_hours: Horas en las que se actualiza el pronóstico.
    
    Returns:
        pv_id: Serie con pronóstico intradía corregido (24 h)
    
    Lógica:
        1) pv_id = pv_da.copy()
        2) Para cada h en update_hours (ordenadas):
            - Si h existe en el índice:
                error_h = pv_real.loc[h] - pv_id.loc[h]
                pv_id.loc[h:] = pv_id.loc[h:] + error_h
        3) Recortar físicamente:
            - pv_id = pv_id.clip(lower=0, upper=pv_capacity_kw)
    """
    # Asegurar orden de horas
    update_hours_sorted = sorted(update_hours)
    
    # Inicializar con el pronóstico DA
    pv_id = pv_da.copy()
    
    # Aplicar correcciones en cada hora de actualización
    for h in update_hours_sorted:
        # Buscar el índice correspondiente a la hora h
        # El índice puede ser datetime o int (0-23)
        if isinstance(pv_id.index, pd.DatetimeIndex):
            # Si es datetime, buscar por hora
            hour_mask = pv_id.index.hour == h
            if hour_mask.any():
                idx_h = pv_id.index[hour_mask][0]
                error_h = pv_real.loc[idx_h] - pv_id.loc[idx_h]
                # Corregir desde esta hora en adelante
                future_mask = pv_id.index.hour >= h
                pv_id.loc[future_mask] = pv_id.loc[future_mask] + error_h
                # Aplicar recorte físico después de cada corrección
                pv_id.loc[future_mask] = pv_id.loc[future_mask].clip(lower=0, upper=pv_capacity_kw)
        else:
            # Si es int (0-23), usar directamente
            if h in pv_id.index:
                error_h = pv_real.loc[h] - pv_id.loc[h]
                # Corregir desde esta hora en adelante
                future_mask = pv_id.index >= h
                pv_id.loc[future_mask] = pv_id.loc[future_mask] + error_h
                # Aplicar recorte físico después de cada corrección
                pv_id.loc[future_mask] = pv_id.loc[future_mask].clip(lower=0, upper=pv_capacity_kw)
    
    # Recorte físico final: asegurar que esté entre 0 y pv_capacity_kw
    pv_id = pv_id.clip(lower=0, upper=pv_capacity_kw)
    
    # Asegurar que en horas nocturnas (18-23 y 0-5) donde pv_da es 0, pv_id también sea 0
    if isinstance(pv_id.index, pd.DatetimeIndex):
        night_mask = (pv_id.index.hour >= 18) | (pv_id.index.hour < 6)
        # Solo forzar a 0 si el DA original también era 0 (o muy cercano)
        night_zero_mask = night_mask & (pv_da < 0.01)
        pv_id.loc[night_zero_mask] = 0.0
    else:
        night_mask = (pv_id.index >= 18) | (pv_id.index < 6)
        night_zero_mask = night_mask & (pv_da < 0.01)
        pv_id.loc[night_zero_mask] = 0.0
    
    return pv_id


# Mantener función antigua por compatibilidad (deprecated)
def intraday_correction(pv_da: pd.Series, pv_real: pd.Series, 
                       pv_capacity_kw: float, cutoff_hour: int = 12,
                       method: str = "error_persistence") -> pd.Series:
    """
    [DEPRECATED] Usa intraday_blocked en su lugar.
    
    Esta función se mantiene solo por compatibilidad.
    """
    # Convertir cutoff_hour a lista de update_hours
    update_hours = [cutoff_hour] if cutoff_hour >= 0 else []
    return intraday_blocked(pv_da, pv_real, pv_capacity_kw, update_hours)

