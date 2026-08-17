"""
Evaluación y KPIs del MPC comparado con LP.
"""
import pandas as pd
import numpy as np
import logging
from typing import Dict
from pathlib import Path
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)

# Configuración visual consistente para todas las figuras del módulo MPC
plt.rcParams.update({
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.labelsize': 12,
    'legend.fontsize': 10,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.titlesize': 14,
})


def compute_mpc_kpis(
    df_mpc: pd.DataFrame,
    df_lp: pd.DataFrame,
    system_cfg: Dict
) -> pd.DataFrame:
    """
    Calcula KPIs del MPC y los compara con LP.
    
    Args:
        df_mpc: DataFrame con despacho MPC
        df_lp: DataFrame con despacho LP
        system_cfg: Diccionario con parámetros del sistema
    
    Returns:
        DataFrame con 2 columnas: metric, value
    """
    kpis = []
    
    # KPIs del MPC
    ens_mpc_kwh = df_mpc['ens_kw'].sum()
    curt_mpc_kwh = df_mpc['curt_kw'].sum()
    soc_min_mpc = df_mpc['soc_kwh'].min()
    soc_max_mpc = df_mpc['soc_kwh'].max()
    soc_final_mpc = df_mpc['soc_kwh'].iloc[-1]
    # Util_BESS = energía ciclada total (carga + descarga), en línea con la doc
    util_bess_mpc = df_mpc['p_ch_kw'].sum() + df_mpc['p_dis_kw'].sum()
    # Energy_dispatched = solo descarga (contribución directa a la demanda)
    energy_dispatched_mpc = df_mpc['p_dis_kw'].sum()
    energy_cycled_mpc = util_bess_mpc  # alias para compatibilidad interna
    energy_served_mpc = df_mpc['load_kw'].sum() - ens_mpc_kwh
    
    # Costo MPC (usando mismos costos que LP)
    C_ens = 100.0
    C_curt = 1.0
    C_cycle = 0.1
    cost_mpc = C_ens * ens_mpc_kwh + C_curt * curt_mpc_kwh + \
               C_cycle * (df_mpc['p_ch_kw'].sum() + df_mpc['p_dis_kw'].sum())
    
    # KPIs del LP
    ens_lp_kwh = df_lp['ens_kw'].sum()
    curt_lp_kwh = df_lp['curt_kw'].sum()
    soc_min_lp = df_lp['soc_kwh'].min()
    soc_max_lp = df_lp['soc_kwh'].max()
    soc_final_lp = df_lp['soc_kwh'].iloc[-1]
    # Util_BESS = energía ciclada total (carga + descarga)
    util_bess_lp = df_lp['p_ch_kw'].sum() + df_lp['p_dis_kw'].sum()
    energy_dispatched_lp = df_lp['p_dis_kw'].sum()
    energy_cycled_lp = util_bess_lp  # alias para compatibilidad interna
    energy_served_lp = df_lp['load_kw'].sum() - ens_lp_kwh
    
    # Costo LP
    cost_lp = C_ens * ens_lp_kwh + C_curt * curt_lp_kwh + \
              C_cycle * (df_lp['p_ch_kw'].sum() + df_lp['p_dis_kw'].sum())
    
    # Agregar KPIs del MPC
    kpis.append({'metric': 'ENS_MPC_kWh', 'value': ens_mpc_kwh})
    kpis.append({'metric': 'Curtail_MPC_kWh', 'value': curt_mpc_kwh})
    kpis.append({'metric': 'SoC_min_MPC_kWh', 'value': soc_min_mpc})
    kpis.append({'metric': 'SoC_max_MPC_kWh', 'value': soc_max_mpc})
    kpis.append({'metric': 'SoC_final_MPC_kWh', 'value': soc_final_mpc})
    kpis.append({'metric': 'Util_BESS_MPC_kWh', 'value': util_bess_mpc})
    kpis.append({'metric': 'Energy_dispatched_MPC_kWh', 'value': energy_dispatched_mpc})
    kpis.append({'metric': 'Energy_cycled_MPC_kWh', 'value': energy_cycled_mpc})
    kpis.append({'metric': 'Energy_served_MPC_kWh', 'value': energy_served_mpc})
    kpis.append({'metric': 'Cost_MPC', 'value': cost_mpc})
    
    # Agregar KPIs del LP
    kpis.append({'metric': 'ENS_LP_kWh', 'value': ens_lp_kwh})
    kpis.append({'metric': 'Curtail_LP_kWh', 'value': curt_lp_kwh})
    kpis.append({'metric': 'SoC_min_LP_kWh', 'value': soc_min_lp})
    kpis.append({'metric': 'SoC_max_LP_kWh', 'value': soc_max_lp})
    kpis.append({'metric': 'SoC_final_LP_kWh', 'value': soc_final_lp})
    kpis.append({'metric': 'Util_BESS_LP_kWh', 'value': util_bess_lp})
    kpis.append({'metric': 'Energy_dispatched_LP_kWh', 'value': energy_dispatched_lp})
    kpis.append({'metric': 'Energy_cycled_LP_kWh', 'value': energy_cycled_lp})
    kpis.append({'metric': 'Energy_served_LP_kWh', 'value': energy_served_lp})
    kpis.append({'metric': 'Cost_LP', 'value': cost_lp})
    
    # Comparaciones (diferencias porcentuales)
    if ens_lp_kwh > 0:
        ens_improvement_pct = (ens_lp_kwh - ens_mpc_kwh) / ens_lp_kwh * 100
    else:
        ens_improvement_pct = 0.0 if ens_mpc_kwh == 0 else -100.0
    
    if curt_lp_kwh > 0:
        curt_change_pct = (curt_mpc_kwh - curt_lp_kwh) / curt_lp_kwh * 100
    else:
        curt_change_pct = 0.0 if curt_mpc_kwh == 0 else 100.0
    
    if cost_lp > 0:
        cost_improvement_pct = (cost_lp - cost_mpc) / cost_lp * 100
    else:
        cost_improvement_pct = 0.0
    
    if soc_final_lp > 0:
        soc_final_diff_pct = (soc_final_mpc - soc_final_lp) / soc_final_lp * 100
    else:
        soc_final_diff_pct = 0.0
    
    kpis.append({'metric': 'ENS_improvement_pct', 'value': ens_improvement_pct})
    kpis.append({'metric': 'Curtail_change_pct', 'value': curt_change_pct})
    kpis.append({'metric': 'Cost_improvement_pct', 'value': cost_improvement_pct})
    kpis.append({'metric': 'SoC_final_diff_pct', 'value': soc_final_diff_pct})
    
    # Crear DataFrame
    df_kpis = pd.DataFrame(kpis)
    
    return df_kpis


def plot_comparison(
    df_mpc: pd.DataFrame,
    df_lp: pd.DataFrame,
    archetype_name: str,
    lat: float,
    lon: float,
    date: str,
    output_path: Path
):
    """
    Genera gráfica comparativa MPC vs LP.
    
    Args:
        df_mpc: DataFrame con despacho MPC
        df_lp: DataFrame con despacho LP
        archetype_name: Nombre del arquetipo
        lat: Latitud
        lon: Longitud
        date: Fecha objetivo
        output_path: Ruta donde guardar la figura
    """
    fig, axes = plt.subplots(3, 1, figsize=(14, 12))
    
    hours_mpc = df_mpc['hour'].values
    hours_lp = df_lp['hour'].values
    
    # Subplot 1: Energy Not Served (ENS)
    ax1 = axes[0]
    ax1.plot(hours_lp, df_lp['ens_kw'], 'r-', linewidth=2, marker='o', 
             markersize=6, label='ENS LP', zorder=3)
    ax1.plot(hours_mpc, df_mpc['ens_kw'], 'b--', linewidth=2, marker='s', 
             markersize=5, label='ENS MPC', zorder=3)
    ax1.set_xlabel('Hora del día [h]', fontsize=11)
    ax1.set_ylabel('ENS [kW]', fontsize=11, color='black')
    ax1.set_xlim(-0.5, 23.5)
    ax1.set_xticks(range(0, 24, 2))
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.legend(loc='best', fontsize=10)
    ax1.set_title('Energy Not Served (ENS)', fontsize=12, fontweight='bold')
    
    # Subplot 2: Curtailment
    ax2 = axes[1]
    ax2.plot(hours_lp, df_lp['curt_kw'], 'r-', linewidth=2, marker='o', 
             markersize=6, label='Curtailment LP', zorder=3)
    ax2.plot(hours_mpc, df_mpc['curt_kw'], 'b--', linewidth=2, marker='s', 
             markersize=5, label='Curtailment MPC', zorder=3)
    ax2.set_xlabel('Hour', fontsize=11)
    ax2.set_ylabel('Vertimiento [kW]', fontsize=11, color='black')
    ax2.set_xlim(-0.5, 23.5)
    ax2.set_xticks(range(0, 24, 2))
    ax2.grid(True, alpha=0.3, linestyle='--')
    ax2.legend(loc='best', fontsize=10)
    ax2.set_title('PV Curtailment', fontsize=12, fontweight='bold')
    
    # Subplot 3: SoC
    ax3 = axes[2]
    ax3.plot(hours_lp, df_lp['soc_kwh'], 'r-', linewidth=2, marker='o', 
             markersize=6, label='SoC LP', zorder=3)
    ax3.plot(hours_mpc, df_mpc['soc_kwh'], 'b--', linewidth=2, marker='s', 
             markersize=5, label='SoC MPC', zorder=3)
    ax3.set_xlabel('Hour', fontsize=11)
    ax3.set_ylabel('Estado de carga [kWh]', fontsize=11, color='black')
    ax3.set_xlim(-0.5, 23.5)
    ax3.set_xticks(range(0, 24, 2))
    ax3.grid(True, alpha=0.3, linestyle='--')
    ax3.legend(loc='best', fontsize=10)
    ax3.set_title('Battery State of Charge (SoC)', fontsize=12, fontweight='bold')
    
    # Título general
    archetype_display = archetype_name.replace('_', ' ').title()
    fig.suptitle(
        f'MPC vs LP Comparison - {archetype_display} - {date}\n'
        f'Lat: {lat}, Lon: {lon}',
        fontsize=14, fontweight='bold'
    )
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_mpc_dispatch(
    df_mpc_dispatch: pd.DataFrame,
    archetype_name: str,
    pv_id_forecast: pd.Series,
    lat: float,
    lon: float,
    date: str,
    pv_scaled_kw: float,
    output_path: Path
) -> None:
    """
    MPC dispatch plotting: Genera gráfica del despacho MPC (similar a LP dispatch).
    
    Args:
        df_mpc_dispatch: DataFrame con despacho MPC (columnas: hour, load_kw, pv_expected_kw,
                        p_ch_kw, p_dis_kw, ens_kw, curt_kw, soc_kwh)
        archetype_name: Nombre del arquetipo
        pv_id_forecast: Serie con pronóstico intradía (para línea azul)
        lat: Latitud
        lon: Longitud
        date: Fecha objetivo
        pv_scaled_kw: Capacidad PV escalada (kW)
        output_path: Ruta donde guardar la figura
    """
    fig, ax1 = plt.subplots(figsize=(14, 8))
    
    hours = df_mpc_dispatch['hour'].values
    
    # Eje izquierdo: Potencia (kW)
    # PV pronóstico intradía (línea azul)
    if 'pv_expected_kw' in df_mpc_dispatch.columns:
        # Usar pv_expected_kw del DataFrame si está disponible
        pv_for_plot = df_mpc_dispatch['pv_expected_kw'].values
    else:
        # Si no está en el DataFrame, usar la serie proporcionada
        # Asegurar que tenga la misma longitud que hours y alinear por índice hour
        if isinstance(pv_id_forecast.index, pd.RangeIndex):
            # Si el índice es numérico simple, usar directamente
            if len(pv_id_forecast) >= max(hours) + 1:
                pv_for_plot = pv_id_forecast.iloc[hours].values
            else:
                pv_for_plot = pv_id_forecast.values[:len(hours)]
        else:
            # Si el índice es datetime u otro tipo, intentar alinear por posición
            if len(pv_id_forecast) == len(hours):
                pv_for_plot = pv_id_forecast.values
            else:
                # Tomar los primeros valores que corresponden a las horas
                pv_for_plot = pv_id_forecast.values[:len(hours)]
    
    ax1.plot(hours, pv_for_plot, 'b-', linewidth=2, marker='o', 
             markersize=6, label='PV Intraday Forecast', zorder=3)
    
    # Demanda (línea naranja)
    ax1.plot(hours, df_mpc_dispatch['load_kw'], color='#ff7f0e', linewidth=2.5, 
             marker='s', markersize=6, label='Load', zorder=3)
    
    # Carga BESS (barras verdes)
    ax1.bar(hours, df_mpc_dispatch['p_ch_kw'], width=0.6, alpha=0.6, 
            color='green', label='BESS Charge', zorder=2)
    
    # Descarga BESS (barras rojas)
    ax1.bar(hours, -df_mpc_dispatch['p_dis_kw'], width=0.6, alpha=0.6, 
            color='red', label='BESS Discharge', zorder=2)
    
    ax1.set_xlabel('Hora del día [h]', fontsize=12)
    ax1.set_ylabel('Potencia [kW]', fontsize=12, color='black')
    ax1.set_xlim(-0.5, 23.5)
    ax1.set_xticks(range(0, 24, 2))
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.legend(loc='upper left', fontsize=10)
    
    # Eje derecho: SoC (kWh) - línea morada punteada
    ax2 = ax1.twinx()
    ax2.plot(hours, df_mpc_dispatch['soc_kwh'], color='purple', linewidth=2, 
             linestyle='--', marker='^', markersize=5, label='SoC', zorder=3)
    ax2.set_ylabel('Estado de carga [kWh]', fontsize=12, color='purple')
    ax2.tick_params(axis='y', labelcolor='purple')
    ax2.legend(loc='upper right', fontsize=10)
    
    # Título con PV escalado (similar a LP pero con "MPC")
    archetype_display = archetype_name.replace('_', ' ').title()
    ax1.set_title(f'MPC Dispatch - {archetype_display} - {date}\n'
                  f'Lat: {lat}, Lon: {lon} | PV escalado = {pv_scaled_kw:.2f} kW', 
                  fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_kpi_bar_comparison(
    archetype_name: str,
    kpis_lp: pd.DataFrame,
    kpis_mpc: pd.DataFrame,
    lat: float,
    lon: float,
    date: str,
    output_path: Path
) -> None:
    """
    KPI bar comparison LP vs MPC: Genera gráfica de barras comparativa de KPIs.
    
    Args:
        archetype_name: Nombre del arquetipo
        kpis_lp: DataFrame con KPIs del LP (columnas: metric, value)
        kpis_mpc: DataFrame con KPIs del MPC (columnas: metric, value)
        lat: Latitud
        lon: Longitud
        date: Fecha objetivo
        output_path: Ruta donde guardar la figura
    """
    # Mapeo explícito de métricas: (nombre_barra, clave_LP, clave_MPC)
    # metric_map[label][0] → nombre de métrica en kpis_lp
    # metric_map[label][1] → nombre de métrica en kpis_mpc
    metric_map = {
        "BESS Utilization": ("Util_BESS_kWh", "Util_BESS_MPC_kWh"),
        "ENS": ("ENS_kWh", "ENS_MPC_kWh"),
        "Curtailment": ("Curtail_kWh", "Curtail_MPC_kWh"),
    }
    
    # Orden explícito de las métricas para garantizar el orden correcto en el gráfico
    metric_order = ["BESS Utilization", "ENS", "Curtailment"]
    
    # Convertir DataFrames a diccionarios para acceso más fácil
    kpis_lp_dict = dict(zip(kpis_lp['metric'], kpis_lp['value']))
    kpis_mpc_dict = dict(zip(kpis_mpc['metric'], kpis_mpc['value']))
    
    # Construir arreglos de valores según mapeo (en el orden especificado)
    labels = []
    values_lp = []
    values_mpc = []
    
    for label in metric_order:
        lp_key, mpc_key = metric_map[label]
        # Obtener valores, usar np.nan si no existen
        try:
            lp_val = float(kpis_lp_dict[lp_key])
        except (KeyError, ValueError, TypeError):
            lp_val = np.nan
            logger.warning(f"Métrica LP '{lp_key}' no encontrada para barra '{label}'")
        
        try:
            mpc_val = float(kpis_mpc_dict[mpc_key])
        except (KeyError, ValueError, TypeError):
            mpc_val = np.nan
            logger.warning(f"Métrica MPC '{mpc_key}' no encontrada para barra '{label}'")
        
        # Solo agregar si ambos valores son válidos (no NaN)
        if not (np.isnan(lp_val) or np.isnan(mpc_val)):
            labels.append(label)
            values_lp.append(lp_val)
            values_mpc.append(mpc_val)
    
    if len(labels) == 0:
        raise ValueError("No se encontraron KPIs válidos para comparar")
    
    # Crear gráfica de barras agrupadas
    fig, ax = plt.subplots(figsize=(10, 6))
    
    x = np.arange(len(labels))
    width = 0.35  # Ancho de las barras
    
    # Crear barras
    bars_lp = ax.bar(x - width/2, values_lp, width, label='LP', 
                     color='#d62728', alpha=0.8)
    bars_mpc = ax.bar(x + width/2, values_mpc, width, label='MPC', 
                      color='#2ca02c', alpha=0.8)
    
    # Etiquetas
    ax.set_xlabel('KPI', fontsize=12)
    ax.set_ylabel('Valor [kWh]', fontsize=12)
    ax.set_title(f'KPI Comparison (Bars) - {archetype_name.replace("_", " ").title()} - {date}', 
                 fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, linestyle='--', axis='y')
    
    # Agregar valores sobre las barras
    def autolabel(bars):
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.2f}',
                   ha='center', va='bottom', fontsize=9)
    
    autolabel(bars_lp)
    autolabel(bars_mpc)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


# ---------------------------------------------------------------------------
# Figuras nuevas (Fase 2)
# ---------------------------------------------------------------------------

def plot_forecast_error_histogram(
    historical_errors: np.ndarray,
    lat: float,
    lon: float,
    date: str,
    output_path: Path
) -> None:
    """
    10.1 Histograma de la distribución del error relativo de pronóstico DA.

    Muestra densidad observada, ajuste normal, y líneas en P10/P25/P50/P75/P90.
    Soporta empíricamente la elección del método quantile para generación de escenarios.
    """
    from scipy.stats import norm as scipy_norm

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.hist(historical_errors, bins=40, density=True, alpha=0.6,
            color='steelblue', edgecolor='white', label='Errores históricos')

    # Ajuste normal
    mu, sigma = np.mean(historical_errors), np.std(historical_errors)
    x_fit = np.linspace(historical_errors.min(), historical_errors.max(), 300)
    ax.plot(x_fit, scipy_norm.pdf(x_fit, mu, sigma),
            'k--', linewidth=2, label=f'Normal N({mu:.3f}, {sigma:.3f})')

    # Percentiles
    pct_vals = np.percentile(historical_errors, [10, 25, 50, 75, 90])
    colors_pct = ['#d62728', '#ff7f0e', '#2ca02c', '#ff7f0e', '#d62728']
    labels_pct = ['P10', 'P25', 'P50', 'P75', 'P90']
    for pv, col, lbl in zip(pct_vals, colors_pct, labels_pct):
        ax.axvline(pv, color=col, linestyle=':', linewidth=1.5, label=f'{lbl}={pv:.3f}')

    ax.set_xlabel('Error relativo [adimensional]', fontsize=12)
    ax.set_ylabel('Densidad', fontsize=12)
    ax.set_title(
        f'Distribución del error relativo de pronóstico DA - {date}\n'
        f'Lat: {lat}, Lon: {lon} | n={len(historical_errors)} muestras diurnas',
        fontsize=13, fontweight='bold'
    )
    ax.legend(fontsize=9, ncol=2)
    ax.grid(True, alpha=0.3, linestyle='--')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_scenarios_fanchart(
    pv_scenarios: pd.DataFrame,
    pv_id_forecast: pd.Series,
    pv_real: pd.Series,
    archetype_name: str,
    lat: float,
    lon: float,
    date: str,
    output_path: Path
) -> None:
    """
    10.2 Fan chart de escenarios PV con PV real superpuesto.

    Banda P10-P90 (suave) y P25-P75 (oscura), forecast intradía y PV real.
    Permite visualizar si el PV real queda dentro del rango de escenarios (calibración).
    """
    H = len(pv_id_forecast)
    hours = np.arange(H)

    scenario_vals = pv_scenarios.values  # shape (H, N)
    p10 = np.percentile(scenario_vals, 10, axis=1)
    p25 = np.percentile(scenario_vals, 25, axis=1)
    p50 = np.percentile(scenario_vals, 50, axis=1)
    p75 = np.percentile(scenario_vals, 75, axis=1)
    p90 = np.percentile(scenario_vals, 90, axis=1)

    fig, ax = plt.subplots(figsize=(12, 6))

    # Bandas de escenarios
    ax.fill_between(hours, p10, p90, alpha=0.20, color='steelblue', label='Banda P10-P90')
    ax.fill_between(hours, p25, p75, alpha=0.40, color='steelblue', label='Banda P25-P75')
    ax.plot(hours, p50, color='steelblue', linewidth=1.5, linestyle='--', label='P50 escenarios')

    # Forecast intradía (base)
    ax.plot(hours, pv_id_forecast.values, color='#ff7f0e', linewidth=2,
            marker='s', markersize=5, label='Pronóstico ID (base)')

    # PV real
    ax.plot(hours, pv_real.values, color='black', linewidth=2.5,
            marker='o', markersize=6, label='PV Real observado')

    ax.set_xlabel('Hora del día [h]', fontsize=12)
    ax.set_ylabel('Potencia FV [kW]', fontsize=12)
    archetype_display = archetype_name.replace('_', ' ').title()
    ax.set_title(
        f'Escenarios PV vs. Realidad — {archetype_display} - {date}\n'
        f'Lat: {lat}, Lon: {lon}',
        fontsize=13, fontweight='bold'
    )
    ax.set_xlim(-0.5, 23.5)
    ax.set_xticks(range(0, 24, 2))
    ax.legend(fontsize=10, loc='upper left')
    ax.grid(True, alpha=0.3, linestyle='--')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_kpis_table(
    all_kpis: dict,
    lat: float,
    lon: float,
    date: str,
    output_path_png: Path,
    output_path_csv: Path
) -> None:
    """
    10.3 Tabla comparativa cross-archetype de KPIs (LP vs MPC).

    Genera heatmap en PNG y CSV con:
    ENS_LP, ENS_MPC, delta_ENS_pct, Curt_LP, Curt_MPC, delta_Curt_pct,
    Util_LP, Util_MPC, Cost_LP, Cost_MPC, delta_Cost_pct, coverage_ratio_real.

    Args:
        all_kpis: dict {archetype_name: df_kpis} donde df_kpis tiene columnas (metric, value)
    """
    archetypes = list(all_kpis.keys())
    rows = []

    for arch in archetypes:
        df_k = all_kpis[arch]
        kd = dict(zip(df_k['metric'], df_k['value']))

        ens_lp   = kd.get('ENS_LP_kWh', 0.0)
        ens_mpc  = kd.get('ENS_MPC_kWh', 0.0)
        curt_lp  = kd.get('Curtail_LP_kWh', 0.0)
        curt_mpc = kd.get('Curtail_MPC_kWh', 0.0)
        util_lp  = kd.get('Util_BESS_LP_kWh', 0.0)
        util_mpc = kd.get('Util_BESS_MPC_kWh', 0.0)
        cost_lp  = kd.get('Cost_LP', 0.0)
        cost_mpc = kd.get('Cost_MPC', 0.0)
        cr_real  = kd.get('coverage_ratio_real', float('nan'))

        delta_ens  = (ens_lp - ens_mpc)  / ens_lp  * 100 if ens_lp  > 0 else (0.0 if ens_mpc == 0 else -100.0)
        delta_curt = (curt_mpc - curt_lp) / max(curt_lp, 0.01) * 100
        delta_cost = (cost_lp - cost_mpc) / cost_lp * 100 if cost_lp > 0 else 0.0

        rows.append({
            'Arquetipo': arch.replace('_', ' ').title(),
            'ENS_LP': round(ens_lp, 3),
            'ENS_MPC': round(ens_mpc, 3),
            'dENS%': round(delta_ens, 1),
            'Curt_LP': round(curt_lp, 3),
            'Curt_MPC': round(curt_mpc, 3),
            'dCurt%': round(delta_curt, 1),
            'Util_LP': round(util_lp, 2),
            'Util_MPC': round(util_mpc, 2),
            'Cost_LP': round(cost_lp, 1),
            'Cost_MPC': round(cost_mpc, 1),
            'dCost%': round(delta_cost, 1),
            'CR_real': round(cr_real, 2) if not np.isnan(cr_real) else float('nan'),
        })

    df_table = pd.DataFrame(rows).set_index('Arquetipo')
    df_table.to_csv(output_path_csv)

    # Figura: tabla como imagen con heatmap en columnas delta
    fig, ax = plt.subplots(figsize=(16, 4))
    ax.axis('off')

    col_labels = list(df_table.columns)
    cell_text = [[str(v) for v in row] for row in df_table.values]

    tbl = ax.table(
        cellText=cell_text,
        colLabels=col_labels,
        rowLabels=df_table.index,
        cellLoc='center',
        loc='center'
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1.2, 1.8)

    # Colorear celdas delta: verde si mejora, rojo si empeora
    delta_cols = {'dENS%': True, 'dCurt%': False, 'dCost%': True}
    for (row_idx, col_idx), cell in tbl.get_celld().items():
        if row_idx == 0:
            cell.set_facecolor('#2c3e50')
            cell.set_text_props(color='white', fontweight='bold')
            continue
        if col_idx < 0:
            cell.set_facecolor('#ecf0f1')
            continue
        col_name = col_labels[col_idx]
        if col_name in delta_cols:
            try:
                val = float(cell_text[row_idx - 1][col_idx])
                higher_is_better = delta_cols[col_name]
                if (higher_is_better and val > 0) or (not higher_is_better and val <= 0):
                    cell.set_facecolor('#d5f5e3')
                else:
                    cell.set_facecolor('#fadbd8')
            except (ValueError, IndexError):
                pass

    ax.set_title(
        f'Comparativa de KPIs LP vs MPC — {date} | Lat: {lat}, Lon: {lon}',
        fontsize=13, fontweight='bold', pad=12
    )

    plt.tight_layout()
    plt.savefig(output_path_png, dpi=300, bbox_inches='tight')
    plt.close()


def plot_soc_duration_curve(
    df_lp: pd.DataFrame,
    df_mpc: pd.DataFrame,
    archetype_name: str,
    lat: float,
    lon: float,
    date: str,
    system_cfg: dict,
    output_path: Path
) -> None:
    """
    10.4 Curva de duración del SoC (LP vs MPC).

    SoC ordenado de mayor a menor frente al porcentaje del tiempo.
    Indica si el BESS está sub o sobredimensionado.
    """
    soc_lp  = np.sort(df_lp['soc_kwh'].values)[::-1]
    soc_mpc = np.sort(df_mpc['soc_kwh'].values)[::-1]
    pct = np.linspace(0, 100, len(soc_lp))

    soc_min_kwh = system_cfg['battery']['capacity_kwh'] * system_cfg['battery']['soc_min']
    soc_max_kwh = system_cfg['battery']['capacity_kwh'] * system_cfg['battery']['soc_max']

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(pct, soc_lp,  color='#1f77b4', linewidth=2, label='LP')
    ax.plot(pct, soc_mpc, color='#d62728', linewidth=2, linestyle='--', label='MPC')
    ax.axhline(soc_min_kwh, color='gray', linestyle=':', linewidth=1.5,
               label=f'SoC_min={soc_min_kwh:.0f} kWh')
    ax.axhline(soc_max_kwh, color='gray', linestyle='-', linewidth=1.5,
               label=f'SoC_max={soc_max_kwh:.0f} kWh')

    ax.set_xlabel('Porcentaje del tiempo [%]', fontsize=12)
    ax.set_ylabel('Estado de carga [kWh]', fontsize=12)
    archetype_display = archetype_name.replace('_', ' ').title()
    ax.set_title(
        f'Curva de duración del SoC — {archetype_display} - {date}\n'
        f'Lat: {lat}, Lon: {lon}',
        fontsize=13, fontweight='bold'
    )
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, linestyle='--')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

