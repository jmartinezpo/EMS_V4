"""
Runner para el módulo de optimización lineal (LP).
"""
import pandas as pd
import numpy as np
import json
import yaml
from pathlib import Path
import matplotlib.pyplot as plt
import sys

# Configuración visual consistente para todas las figuras del módulo LP
plt.rcParams.update({
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.labelsize': 12,
    'legend.fontsize': 10,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.titlesize': 14,
})

# Agregar el directorio raíz al path para imports
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from core.lp.model import run_lp_for_archetype
from core.lp.eval import compute_lp_kpis

# Razones de cobertura solar deseada por arquetipo (basadas en energía)
COVERAGE_RATIOS = {
    "residencial": 0.70,
    "rural": 0.75,
    "mixto_urbano": 0.75,
    "institucional_diurno": 0.80,
    "institucional_critico": 0.85,
}


def load_site_config() -> dict:
    """Carga configuración del sitio desde site_config.json."""
    site_config_path = ROOT / "data" / "raw" / "site_config.json"
    if not site_config_path.exists():
        raise FileNotFoundError(
            f"Archivo de configuracion del sitio no encontrado: {site_config_path}\n"
            "Ejecuta primero: python runners/labeling.py --lat X --lon Y --date YYYY-MM-DD"
        )
    
    with open(site_config_path, 'r') as f:
        site_config = json.load(f)
    
    return site_config


def load_system_config() -> dict:
    """Carga configuración del sistema desde system.yaml."""
    config_path = ROOT / "config" / "system.yaml"
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def load_pv_da_operational() -> pd.Series:
    """
    Carga el pronóstico DA operativo para el día objetivo.
    
    Returns:
        Serie de 24 valores de PV pronosticado (kW)
    """
    # Leer métricas para determinar modelo operativo
    metrics_path = ROOT / "results" / "forecast" / "metrics_dayahead.json"
    if not metrics_path.exists():
        raise FileNotFoundError(
            f"Archivo de metricas de forecast no encontrado: {metrics_path}\n"
            "Ejecuta primero: python runners/forecast.py"
        )
    
    with open(metrics_path, 'r') as f:
        metrics = json.load(f)
    
    best_model = metrics['best_model']
    
    # Leer pronósticos DA
    pv_da_path = ROOT / "data" / "processed" / "pv_DA_hat.parquet"
    if not pv_da_path.exists():
        raise FileNotFoundError(
            f"Archivo de pronostico DA no encontrado: {pv_da_path}\n"
            "Ejecuta primero: python runners/forecast.py"
        )
    
    pv_da_df = pd.read_parquet(pv_da_path)
    
    # Seleccionar columna del modelo operativo
    if best_model == 'persistence':
        col_name = 'pv_DA_persistence'
    elif best_model == 'sarimax':
        col_name = 'pv_DA_sarimax'
    else:
        raise ValueError(f"Modelo operativo desconocido: {best_model}")
    
    if col_name not in pv_da_df.columns:
        raise ValueError(f"Columna {col_name} no encontrada en pv_DA_hat.parquet")
    
    pv_da_series = pv_da_df[col_name].copy()
    
    # Verificar que tenga 24 valores
    if len(pv_da_series) != 24:
        raise ValueError(f"pv_DA_hat debe tener 24 valores, tiene {len(pv_da_series)}")
    
    return pv_da_series


def load_archetype_load(archetype_name: str) -> pd.Series:
    """
    Carga el perfil de carga de un arquetipo.
    
    Args:
        archetype_name: Nombre del arquetipo (sin extensión .csv)
    
    Returns:
        Serie de 24 valores de demanda (kW)
    """
    archetype_path = ROOT / "data" / "archetypes" / f"{archetype_name}.csv"
    
    if not archetype_path.exists():
        raise FileNotFoundError(f"Arquetipo no encontrado: {archetype_path}")
    
    df = pd.read_csv(archetype_path)
    
    if 'load_kw' not in df.columns:
        raise ValueError(f"Columna 'load_kw' no encontrada en {archetype_path}")
    
    load_series = pd.Series(df['load_kw'].values)
    
    if len(load_series) != 24:
        raise ValueError(f"Arquetipo debe tener 24 valores, tiene {len(load_series)}")
    
    return load_series


def plot_lp_dispatch(df: pd.DataFrame, archetype_name: str, 
                    lat: float, lon: float, date: str, 
                    pv_scaled_kw: float, output_path: Path):
    """
    Genera gráfica del despacho LP.
    
    Args:
        df: DataFrame con resultados del LP
        archetype_name: Nombre del arquetipo
        lat: Latitud
        lon: Longitud
        date: Fecha objetivo
        pv_scaled_kw: Capacidad PV escalada (kW)
        output_path: Ruta donde guardar la figura
    """
    fig, ax1 = plt.subplots(figsize=(14, 8))
    
    hours = df['hour'].values
    
    # Eje izquierdo: Potencia (kW)
    # PV pronosticado
    ax1.plot(hours, df['pv_da_kw'], 'b-', linewidth=2, marker='o', 
             markersize=6, label='PV DA Forecast', zorder=3)
    
    # Demanda
    ax1.plot(hours, df['load_kw'], color='#ff7f0e', linewidth=2.5, 
             marker='s', markersize=6, label='Load', zorder=3)
    
    # Carga BESS (barras verdes)
    ax1.bar(hours, df['p_ch_kw'], width=0.6, alpha=0.6, 
            color='green', label='BESS Charge', zorder=2)
    
    # Descarga BESS (barras rojas)
    ax1.bar(hours, -df['p_dis_kw'], width=0.6, alpha=0.6, 
            color='red', label='BESS Discharge', zorder=2)
    
    ax1.set_xlabel('Hora del día [h]', fontsize=12)
    ax1.set_ylabel('Potencia [kW]', fontsize=12, color='black')
    ax1.set_xlim(-0.5, 23.5)
    ax1.set_xticks(range(0, 24, 2))
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.legend(loc='upper left', fontsize=10)
    
    # Eje derecho: SoC (kWh)
    ax2 = ax1.twinx()
    ax2.plot(hours, df['soc_kwh'], color='purple', linewidth=2, 
             linestyle='--', marker='^', markersize=5, label='SoC', zorder=3)
    ax2.set_ylabel('Estado de carga [kWh]', fontsize=12, color='purple')
    ax2.tick_params(axis='y', labelcolor='purple')
    ax2.legend(loc='upper right', fontsize=10)
    
    # Título con PV escalado
    archetype_display = archetype_name.replace('_', ' ').title()
    ax1.set_title(f'LP Dispatch - {archetype_display} - {date}\n'
                  f'Lat: {lat}, Lon: {lon} | PV escalado = {pv_scaled_kw:.2f} kW', 
                  fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def calculate_pv_scaled_energy_based(
    load_profile: pd.Series,
    pv_da_operational: pd.Series,
    nominal_kw: float,
    archetype_name: str,
    timestep_hours: float = 1.0
) -> tuple[float, float]:
    """
    Calcula la capacidad PV escalada basada en energía diaria para un arquetipo.
    
    Args:
        load_profile: Serie de 24 valores de demanda (kW)
        pv_da_operational: Serie de 24 valores de pronóstico DA operativo (kW)
        nominal_kw: Potencia nominal FV base (kW)
        archetype_name: Nombre del arquetipo
        timestep_hours: Paso temporal en horas (default: 1.0)
    
    Returns:
        Tuple (pv_scaled_kw, coverage_ratio)
            - pv_scaled_kw: Capacidad PV escalada (kW)
            - coverage_ratio: Ratio de cobertura usado
    """
    dt = timestep_hours
    
    # Calcular energía generada por 1 kW FV en ese día
    E_pv_unit = pv_da_operational.sum() * dt / nominal_kw  # kWh por kW FV
    
    # Calcular energía diaria de demanda
    E_load = load_profile.sum() * dt  # kWh de demanda diaria
    
    # Obtener ratio de cobertura
    ratio = COVERAGE_RATIOS.get(archetype_name, 0.75)
    
    # Calcular PV escalado
    if E_pv_unit <= 0:
        # Fallback defensivo: no escalar PV si algo salió mal
        pv_scaled_kw = nominal_kw
    else:
        # Energía diaria FV esperada = ratio * E_load
        # pv_scaled_kw = (ratio * E_load) / E_pv_unit
        pv_scaled_kw = ratio * E_load / E_pv_unit  # kW nominales FV
    
    # Limitar a un rango razonable [0.5 * nominal_kw, 2.0 * nominal_kw]
    pv_scaled_kw = max(0.5 * nominal_kw, min(2.0 * nominal_kw, pv_scaled_kw))
    
    return pv_scaled_kw, ratio


def create_scaled_system_config(system_cfg: dict, pv_scaled_kw: float) -> dict:
    """
    Crea configuración del sistema con parámetros escalados.
    
    Ajusta la potencia máxima de carga/descarga del BESS según el PV escalado,
    limitándola al mínimo entre la potencia base del BESS y el PV escalado.
    
    Args:
        system_cfg: Configuración base del sistema
        pv_scaled_kw: Capacidad PV escalada (kW)
    
    Returns:
        Diccionario con configuración escalada
    """
    # Hacer copia profunda para no modificar el original
    import copy
    scaled_cfg = copy.deepcopy(system_cfg)
    
    base_batt = system_cfg['battery']
    
    # Escalar potencia de carga/descarga en función del PV escalado
    # Limitarla al mínimo entre la potencia base y el PV escalado
    charge_power_limit_kw = min(base_batt['charge_power_kw'], pv_scaled_kw)
    discharge_power_limit_kw = min(base_batt['discharge_power_kw'], pv_scaled_kw)
    
    # Actualizar parámetros escalados
    scaled_cfg['battery']['charge_power_kw'] = charge_power_limit_kw
    scaled_cfg['battery']['discharge_power_kw'] = discharge_power_limit_kw
    
    # Mantener capacidad, eficiencias y SoC del config original
    # (ya están en scaled_cfg por la copia profunda)
    
    # Guardar valores escalados para referencia
    scaled_cfg['pv_scaled_kw'] = pv_scaled_kw
    
    return scaled_cfg


def main():
    """Función principal."""
    print("=" * 60)
    print("MÓDULO DE OPTIMIZACIÓN (LP) - EMS_V4")
    print("=" * 60)
    
    # 1. Cargar configuración del sitio
    print("\nCargando configuración del sitio...")
    try:
        site_config = load_site_config()
        lat = site_config['lat']
        lon = site_config['lon']
        date = site_config['date']
        print(f"  Latitud: {lat}")
        print(f"  Longitud: {lon}")
        print(f"  Fecha objetivo: {date}")
    except FileNotFoundError as e:
        print(f"\n[ERROR] {e}")
        sys.exit(1)
    
    # 2. Cargar configuración del sistema
    print("\nCargando configuración del sistema...")
    system_cfg = load_system_config()
    print(f"  Capacidad BESS: {system_cfg['battery']['capacity_kwh']} kWh")
    print(f"  Capacidad PV nominal: {system_cfg['pv']['nominal_kw']} kW")
    
    # 3. Cargar pronóstico DA operativo
    print("\nCargando pronóstico DA operativo...")
    try:
        pv_da_operational = load_pv_da_operational()
        print(f"  Modelo operativo cargado: {len(pv_da_operational)} horas")
        print(f"  PV DA promedio: {pv_da_operational.mean():.2f} kW")
    except Exception as e:
        print(f"[ERROR] Error al cargar pronostico DA: {e}")
        print("  Asegurate de haber ejecutado: python runners/forecast.py")
        sys.exit(1)
    
    # 4. Definir arquetipos
    archetypes = [
        'residencial',
        'rural',
        'mixto_urbano',
        'institucional_diurno',
        'institucional_critico'
    ]
    
    # 5. Crear directorios de salida
    lp_dir = ROOT / "data" / "processed" / "lp"
    figures_dir = ROOT / "results" / "figures" / "lp"
    lp_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    
    # 6. Ejecutar LP para cada arquetipo con escalado FV
    print(f"\n=== Ejecutando LP para {len(archetypes)} arquetipos (con escalado FV) ===")
    
    summary_data = []
    system_scaled_dict = {}
    
    for archetype_name in archetypes:
        print(f"\n  Procesando: {archetype_name}")
        
        try:
            # Cargar perfil de carga
            load_profile = load_archetype_load(archetype_name)
            print(f"    Carga promedio: {load_profile.mean():.2f} kW")
            print(f"    Carga pico: {load_profile.max():.2f} kW")
            
            # Calcular PV escalado basado en energía
            nominal_kw = system_cfg['pv']['nominal_kw']
            timestep_hours = system_cfg['general']['timestep_hours']
            
            pv_scaled_kw, coverage_ratio = calculate_pv_scaled_energy_based(
                load_profile=load_profile,
                pv_da_operational=pv_da_operational,
                nominal_kw=nominal_kw,
                archetype_name=archetype_name,
                timestep_hours=timestep_hours
            )

            # Calcular cobertura real alcanzada (puede diferir del objetivo si el cap está activo)
            dt = timestep_hours
            E_pv_unit = pv_da_operational.sum() * dt / nominal_kw  # kWh por kW FV instalado
            E_load = load_profile.sum() * dt                       # kWh de demanda diaria
            coverage_ratio_real = (pv_scaled_kw * E_pv_unit) / E_load if E_load > 0 else coverage_ratio

            print(f"    PV escalado: {pv_scaled_kw:.2f} kW (target={coverage_ratio:.2f}, real={coverage_ratio_real:.2f})")
            
            # Guardar en diccionario para system_scaled.json
            key_name = f"pv_scaled_kw_{archetype_name.upper()}"
            system_scaled_dict[key_name] = pv_scaled_kw
            
            # Crear configuración escalada (ajusta potencia BESS según PV escalado)
            scaled_system_cfg = create_scaled_system_config(system_cfg, pv_scaled_kw)
            
            # Escalar el pronóstico PV DA proporcionalmente
            scale_factor_pv = pv_scaled_kw / nominal_kw
            pv_da_scaled = pv_da_operational * scale_factor_pv
            
            # Ejecutar LP con parámetros escalados
            df_dispatch = run_lp_for_archetype(
                archetype_name=archetype_name,
                load_profile=load_profile,
                pv_da_forecast=pv_da_scaled,
                system_cfg=scaled_system_cfg
            )
            
            print(f"    [OK] LP resuelto exitosamente")
            
            # Guardar despacho horario en data/processed/lp/
            dispatch_filename = f"lp_dispatch_{archetype_name}.csv"
            dispatch_path = lp_dir / dispatch_filename
            df_dispatch.to_csv(dispatch_path, index=False)
            print(f"    [OK] Guardado: {dispatch_path.name}")
            
            # Calcular KPIs (con cobertura objetivo y real)
            df_kpis = compute_lp_kpis(
                df_dispatch,
                scaled_system_cfg,
                pv_scaled_kw=pv_scaled_kw,
                coverage_ratio=coverage_ratio,
                coverage_ratio_real=coverage_ratio_real
            )
            
            # Guardar KPIs en data/processed/lp/
            kpis_filename = f"kpis_lp_{archetype_name}.csv"
            kpis_path = lp_dir / kpis_filename
            df_kpis.to_csv(kpis_path, index=False)
            print(f"    [OK] Guardado: {kpis_path.name}")
            
            # Generar gráfica
            figure_filename = f"lp_dispatch_{archetype_name}_{lat}_{lon}_{date}.png"
            figure_path = figures_dir / figure_filename
            plot_lp_dispatch(df_dispatch, archetype_name, lat, lon, 
                           date, pv_scaled_kw, figure_path)
            print(f"    [OK] Grafica: {figure_path.name}")
            
            # Guardar datos para resumen
            ens_kwh = df_kpis[df_kpis['metric'] == 'ENS_kWh']['value'].values[0]
            curt_kwh = df_kpis[df_kpis['metric'] == 'Curtail_kWh']['value'].values[0]
            soc_min = df_kpis[df_kpis['metric'] == 'SoC_min_kWh']['value'].values[0]
            soc_max = df_kpis[df_kpis['metric'] == 'SoC_max_kWh']['value'].values[0]
            util_bess = df_kpis[df_kpis['metric'] == 'Util_BESS_kWh']['value'].values[0]
            
            summary_data.append({
                'archetype': archetype_name,
                'pv_scaled_kw': pv_scaled_kw,
                'coverage_ratio': coverage_ratio,
                'ens_kwh': ens_kwh,
                'curt_kwh': curt_kwh,
                'soc_min_kwh': soc_min,
                'soc_max_kwh': soc_max,
                'util_bess_kwh': util_bess
            })
            
        except Exception as e:
            print(f"    [ERROR] Error procesando {archetype_name}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # 7. Guardar system_scaled.json
    system_scaled_path = ROOT / "data" / "processed" / "system_scaled.json"
    # Redondear valores para evitar problemas de precisión
    system_scaled_dict_rounded = {k: round(v, 2) for k, v in system_scaled_dict.items()}
    with open(system_scaled_path, 'w') as f:
        json.dump(system_scaled_dict_rounded, f, indent=2)
    print(f"\n[OK] Configuracion escalada guardada: {system_scaled_path.name}")
    
    # 8. Resumen final
    print("\n" + "=" * 60)
    print("RESUMEN FINAL")
    print("=" * 60)
    
    for data in summary_data:
        print(f"\n{data['archetype'].replace('_', ' ').title()}:")
        print(f"  PV escalado: {data['pv_scaled_kw']:.2f} kW (coverage: {data['coverage_ratio']:.2f})")
        print(f"  ENS: {data['ens_kwh']:.3f} kWh")
        print(f"  Curtailment: {data['curt_kwh']:.3f} kWh")
        print(f"  SoC: [{data['soc_min_kwh']:.2f}, {data['soc_max_kwh']:.2f}] kWh")
        print(f"  Utilizacion BESS: {data['util_bess_kwh']:.2f} kWh")
    
    print(f"\nArchivos generados:")
    print(f"  [OK] Tablas en: {lp_dir}")
    print(f"  [OK] Figuras en: {figures_dir}")
    print(f"  [OK] Configuracion escalada: {system_scaled_path}")
    
    print("\n" + "=" * 60)
    print("[OK] LP completado para 5 arquetipos.")
    print("=" * 60)


if __name__ == "__main__":
    main()

