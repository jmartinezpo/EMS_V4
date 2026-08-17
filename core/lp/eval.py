"""
Funciones para calcular KPIs del despacho LP.
"""
import pandas as pd
import numpy as np
from typing import Dict


def compute_lp_kpis(
    df: pd.DataFrame,
    system_cfg: Dict,
    pv_scaled_kw: float = None,
    coverage_ratio: float = None,
    coverage_ratio_real: float = None
) -> pd.DataFrame:
    """
    Calcula KPIs diarios del despacho LP.
    
    Args:
        df: DataFrame con el despacho horario del LP (columnas: hour, load_kw, pv_da_kw,
            p_ch_kw, p_dis_kw, ens_kw, curt_kw, soc_kwh)
        system_cfg: Diccionario con parámetros del sistema
        pv_scaled_kw: Capacidad PV escalada usada en el LP (kW) - opcional
        coverage_ratio: Ratio de cobertura usado para el arquetipo - opcional
    
    Returns:
        DataFrame con 2 columnas: metric, value
    """
    kpis = []
    
    # ENS (Energy Not Served) en kWh
    ens_kwh = df['ens_kw'].sum()
    kpis.append({'metric': 'ENS_kWh', 'value': ens_kwh})
    
    # Curtailment en kWh
    curt_kwh = df['curt_kw'].sum()
    kpis.append({'metric': 'Curtail_kWh', 'value': curt_kwh})
    
    # SoC mínimo y máximo
    soc_min_kwh = df['soc_kwh'].min()
    soc_max_kwh = df['soc_kwh'].max()
    kpis.append({'metric': 'SoC_min_kWh', 'value': soc_min_kwh})
    kpis.append({'metric': 'SoC_max_kWh', 'value': soc_max_kwh})
    
    # Energía servida (demanda - ENS)
    energy_served_kwh = df['load_kw'].sum() - ens_kwh
    kpis.append({'metric': 'Energy_served_kWh', 'value': energy_served_kwh})
    
    # Utilización del BESS = energía ciclada total (carga + descarga), en línea con la doc
    util_bess_kwh = df['p_ch_kw'].sum() + df['p_dis_kw'].sum()
    kpis.append({'metric': 'Util_BESS_kWh', 'value': util_bess_kwh})
    # Energía despachada = solo descarga (contribución directa a la demanda)
    energy_dispatched_kwh = df['p_dis_kw'].sum()
    kpis.append({'metric': 'Energy_dispatched_kWh', 'value': energy_dispatched_kwh})
    
    # Energía diaria de la carga (escalada)
    daily_kwh_scaled = df['load_kw'].sum()
    kpis.append({'metric': 'daily_kWh_scaled', 'value': daily_kwh_scaled})
    
    # Pico de la carga escalada
    peak_cap_kw_scaled = df['load_kw'].max()
    kpis.append({'metric': 'peak_cap_kw_scaled', 'value': peak_cap_kw_scaled})
    
    # Para compatibilidad con el formato antiguo, agregar valores "raw" iguales a scaled
    # (ya que los arquetipos no están escalados en este proyecto)
    daily_kwh_raw = daily_kwh_scaled
    peak_cap_kw_raw = peak_cap_kw_scaled
    scale_factor_load = 1.0
    
    kpis.append({'metric': 'daily_kWh_raw', 'value': daily_kwh_raw})
    kpis.append({'metric': 'peak_cap_kw_raw', 'value': peak_cap_kw_raw})
    kpis.append({'metric': 'scale_factor_load', 'value': scale_factor_load})
    
    # Añadir pv_scaled_kw y coverage_ratio si están disponibles
    if pv_scaled_kw is not None:
        kpis.append({'metric': 'pv_scaled_kw', 'value': pv_scaled_kw})
    if coverage_ratio is not None:
        # Conservar como alias para retrocompatibilidad; nuevos scripts usen _target / _real
        kpis.append({'metric': 'coverage_ratio', 'value': coverage_ratio})
        kpis.append({'metric': 'coverage_ratio_target', 'value': coverage_ratio})
    if coverage_ratio_real is not None:
        kpis.append({'metric': 'coverage_ratio_real', 'value': coverage_ratio_real})
    
    # Crear DataFrame
    df_kpis = pd.DataFrame(kpis)
    
    return df_kpis

