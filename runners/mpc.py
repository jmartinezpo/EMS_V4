"""
Runner para el módulo MPC (Model Predictive Control) multiescenario.
"""
import pandas as pd
import numpy as np
import json
import yaml
from pathlib import Path
import sys

# Agregar el directorio raíz al path para imports
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from core.mpc.scenario_generator import generate_pv_scenarios, compute_historical_errors
from core.mpc.model import run_mpc_for_archetype
from core.mpc.eval import (
    compute_mpc_kpis, plot_comparison, plot_mpc_dispatch, plot_kpi_bar_comparison,
    plot_forecast_error_histogram, plot_scenarios_fanchart,
    plot_kpis_table, plot_soc_duration_curve
)

# Reutilizar funciones auxiliares de lp.py
from runners.lp import (
    load_site_config,
    load_system_config,
    load_archetype_load,
    calculate_pv_scaled_energy_based,
    create_scaled_system_config,
    COVERAGE_RATIOS
)


def load_pv_id_forecast() -> pd.Series:
    """
    Carga el pronóstico intradía para el día objetivo.
    
    Returns:
        Serie de 24 valores de PV pronosticado intradía (kW)
    """
    pv_id_path = ROOT / "data" / "processed" / "pv_ID_hat.parquet"
    if not pv_id_path.exists():
        raise FileNotFoundError(
            f"Archivo de pronostico intradía no encontrado: {pv_id_path}\n"
            "Ejecuta primero: python runners/forecast.py"
        )
    
    pv_id_df = pd.read_parquet(pv_id_path)
    
    if 'pv_ID_hat' not in pv_id_df.columns:
        raise ValueError("Columna 'pv_ID_hat' no encontrada en pv_ID_hat.parquet")
    
    pv_id_series = pv_id_df['pv_ID_hat'].copy()
    
    # Verificar que tenga 24 valores
    if len(pv_id_series) != 24:
        raise ValueError(f"pv_ID_hat debe tener 24 valores, tiene {len(pv_id_series)}")
    
    return pv_id_series


def load_train_data() -> pd.DataFrame:
    """
    Carga datos de entrenamiento para calcular errores históricos.
    
    Returns:
        DataFrame con índice datetime y columnas ['pv_real']
    """
    train_path = ROOT / "data" / "processed" / "train.parquet"
    if not train_path.exists():
        raise FileNotFoundError(
            f"Archivo de datos de entrenamiento no encontrado: {train_path}\n"
            "Ejecuta primero: python runners/labeling.py"
        )
    
    train_df = pd.read_parquet(train_path)
    
    if 'pv_real' not in train_df.columns:
        raise ValueError("Columna 'pv_real' no encontrada en train.parquet")
    
    return train_df[['pv_real']].copy()


def load_lp_dispatch(archetype_name: str) -> pd.DataFrame:
    """
    Carga el despacho LP para un arquetipo.
    
    Args:
        archetype_name: Nombre del arquetipo
    
    Returns:
        DataFrame con despacho LP
    """
    lp_path = ROOT / "data" / "processed" / "lp" / f"lp_dispatch_{archetype_name}.csv"
    if not lp_path.exists():
        raise FileNotFoundError(
            f"Despacho LP no encontrado: {lp_path}\n"
            "Ejecuta primero: python runners/lp.py"
        )
    
    df_lp = pd.read_csv(lp_path)
    
    return df_lp


def load_lp_kpis(archetype_name: str) -> pd.DataFrame:
    """
    Carga los KPIs del LP para un arquetipo.
    
    Args:
        archetype_name: Nombre del arquetipo
    
    Returns:
        DataFrame con KPIs del LP
    """
    kpis_path = ROOT / "data" / "processed" / "lp" / f"kpis_lp_{archetype_name}.csv"
    if not kpis_path.exists():
        raise FileNotFoundError(
            f"KPIs LP no encontrados: {kpis_path}\n"
            "Ejecuta primero: python runners/lp.py"
        )
    
    df_kpis = pd.read_csv(kpis_path)
    
    return df_kpis


def load_scaled_system_config(archetype_name: str, system_cfg: dict) -> dict:
    """
    Carga o calcula configuración del sistema escalada para un arquetipo.
    
    Args:
        archetype_name: Nombre del arquetipo
        system_cfg: Configuración base del sistema
    
    Returns:
        Configuración escalada
    """
    # Intentar cargar desde system_scaled.json
    scaled_path = ROOT / "data" / "processed" / "system_scaled.json"
    
    if scaled_path.exists():
        with open(scaled_path, 'r') as f:
            scaled_dict = json.load(f)
        
        key_name = f"pv_scaled_kw_{archetype_name.upper()}"
        if key_name in scaled_dict:
            pv_scaled_kw = scaled_dict[key_name]
            scaled_cfg = create_scaled_system_config(system_cfg, pv_scaled_kw)
            return scaled_cfg
    
    # Si no existe, calcular desde pronóstico DA
    # Cargar pronóstico DA operativo (reutilizar lógica de lp.py)
    from runners.lp import load_pv_da_operational
    pv_da_operational = load_pv_da_operational()
    load_profile = load_archetype_load(archetype_name)
    
    nominal_kw = system_cfg['pv']['nominal_kw']
    timestep_hours = system_cfg['general']['timestep_hours']
    
    pv_scaled_kw, _ = calculate_pv_scaled_energy_based(
        load_profile=load_profile,
        pv_da_operational=pv_da_operational,
        nominal_kw=nominal_kw,
        archetype_name=archetype_name,
        timestep_hours=timestep_hours
    )
    
    scaled_cfg = create_scaled_system_config(system_cfg, pv_scaled_kw)
    return scaled_cfg


def main():
    """Función principal."""
    print("=" * 60)
    print("MÓDULO MPC (MODEL PREDICTIVE CONTROL) - EMS_V4")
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
    
    # 3. Cargar pronóstico intradía
    print("\nCargando pronóstico intradía...")
    try:
        pv_id_forecast = load_pv_id_forecast()
        print(f"  Pronóstico intradía cargado: {len(pv_id_forecast)} horas")
        print(f"  PV ID promedio: {pv_id_forecast.mean():.2f} kW")
    except Exception as e:
        print(f"[ERROR] Error al cargar pronóstico intradía: {e}")
        print("  Asegurate de haber ejecutado: python runners/forecast.py")
        sys.exit(1)
    
    # 4. Cargar datos de entrenamiento (para errores históricos)
    print("\nCargando datos de entrenamiento...")
    try:
        train_df = load_train_data()
        print(f"  Train: {len(train_df)} registros")
    except Exception as e:
        print(f"[WARNING] No se pudieron cargar datos de entrenamiento: {e}")
        print("  Los escenarios se generarán con distribución simple")
        train_df = None
    
    # 5. Obtener capacidad PV para validación
    pv_capacity_kw = system_cfg['pv']['nominal_kw']

    # Cargar PV real del día de prueba para fan charts
    test_day_path = ROOT / "data" / "processed" / "test_day.parquet"
    try:
        test_day_df = pd.read_parquet(test_day_path)
        pv_real_series = pd.Series(test_day_df['pv_real'].values)
    except Exception as e:
        print(f"  [WARNING] No se pudo cargar PV real del día de prueba: {e}")
        pv_real_series = None

    # Acumulador de KPIs para la tabla cross-archetype
    all_kpis_for_table = {}

    # 6. Definir arquetipos
    archetypes = [
        'residencial',
        'rural',
        'mixto_urbano',
        'institucional_diurno',
        'institucional_critico'
    ]
    
    # 7. Crear directorios de salida
    mpc_dir = ROOT / "data" / "processed" / "mpc"
    results_dir = ROOT / "results" / "mpc"
    figures_mpc_dir = ROOT / "results" / "figures" / "mpc"
    mpc_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_mpc_dir.mkdir(parents=True, exist_ok=True)
    
    # 8. Parámetros del MPC
    num_scenarios = 10
    scenario_method = "quantile"
    current_hour = 0
    horizon_hours = 24
    alpha_tracking = 0.05
    
    print(f"\n=== Ejecutando MPC para {len(archetypes)} arquetipos ===")
    print(f"  Número de escenarios: {num_scenarios}")
    print(f"  Método de escenarios: {scenario_method}")
    print(f"  Hora inicial: {current_hour}")
    print(f"  Horizonte: {horizon_hours} horas")
    print(f"  Alpha tracking: {alpha_tracking}")
    
    # 9. Ejecutar MPC para cada arquetipo
    for archetype_name in archetypes:
        print(f"\n  Procesando: {archetype_name}")
        
        try:
            # Cargar perfil de carga
            load_profile = load_archetype_load(archetype_name)
            print(f"    Carga promedio: {load_profile.mean():.2f} kW")
            
            # Cargar configuración escalada
            scaled_system_cfg = load_scaled_system_config(archetype_name, system_cfg)
            pv_scaled_kw = scaled_system_cfg.get('pv_scaled_kw', pv_capacity_kw)
            print(f"    PV escalado: {pv_scaled_kw:.2f} kW")
            
            # Escalar pronóstico intradía proporcionalmente
            scale_factor_pv = pv_scaled_kw / pv_capacity_kw
            pv_id_scaled = pv_id_forecast * scale_factor_pv
            
            # Generar escenarios
            print(f"    Generando escenarios...")
            pv_scenarios = generate_pv_scenarios(
                pv_forecast=pv_id_scaled,
                num_scenarios=num_scenarios,
                method=scenario_method,
                train_df=train_df,
                pv_capacity_kw=pv_scaled_kw,
                random_state=42
            )
            print(f"    Escenarios generados: {pv_scenarios.shape[0]} horas × {pv_scenarios.shape[1]} escenarios")
            
            # SoC inicial del sistema escalado
            soc_initial = scaled_system_cfg['battery']['soc_init_kwh']
            
            # Cargar despacho LP como referencia
            try:
                df_lp = load_lp_dispatch(archetype_name)
                print(f"    Despacho LP cargado como referencia")
            except FileNotFoundError:
                print(f"    [WARNING] Despacho LP no encontrado, MPC se ejecutará sin tracking")
                df_lp = None
            
            # Ejecutar MPC
            print(f"    Resolviendo MPC...")
            df_mpc = run_mpc_for_archetype(
                archetype_name=archetype_name,
                load_profile=load_profile,
                pv_scenarios=pv_scenarios,
                system_cfg=scaled_system_cfg,
                soc_initial=soc_initial,
                current_hour=current_hour,
                horizon_hours=horizon_hours,
                scenario_weights=None,  # Uniforme
                lp_reference=df_lp,
                alpha_tracking=alpha_tracking
            )
            print(f"    [OK] MPC resuelto exitosamente")
            
            # Guardar despacho MPC
            dispatch_filename = f"mpc_dispatch_{archetype_name}.csv"
            dispatch_path = mpc_dir / dispatch_filename
            df_mpc.to_csv(dispatch_path, index=False)
            print(f"    [OK] Guardado: {dispatch_path.name}")
            
            # Generar gráfica de despacho MPC (MPC dispatch plotting)
            print(f"    Generando gráfica de despacho MPC...")
            dispatch_figure_filename = f"mpc_dispatch_{archetype_name}_{lat}_{lon}_{date}.png"
            dispatch_figure_path = figures_mpc_dir / dispatch_figure_filename
            plot_mpc_dispatch(
                df_mpc_dispatch=df_mpc,
                archetype_name=archetype_name,
                pv_id_forecast=pv_id_scaled,  # Pronóstico intradía escalado usado en MPC
                lat=lat,
                lon=lon,
                date=date,
                pv_scaled_kw=pv_scaled_kw,
                output_path=dispatch_figure_path
            )
            print(f"    [OK] Gráfica de despacho: {dispatch_figure_path.name}")
            
            # Calcular KPIs y comparar con LP
            if df_lp is not None:
                print(f"    Calculando KPIs y comparando con LP...")
                df_kpis = compute_mpc_kpis(df_mpc, df_lp, scaled_system_cfg)
                
                # Guardar KPIs
                kpis_filename = f"kpis_mpc_{archetype_name}.csv"
                kpis_path = mpc_dir / kpis_filename
                df_kpis.to_csv(kpis_path, index=False)
                print(f"    [OK] Guardado: {kpis_path.name}")
                
                # Generar gráfica comparativa (líneas ENS/Curtail/SoC)
                figure_filename = f"comparison_{archetype_name}_{lat}_{lon}_{date}.png"
                figure_path = results_dir / figure_filename
                plot_comparison(df_mpc, df_lp, archetype_name, lat, lon, date, figure_path)
                print(f"    [OK] Gráfica comparativa (líneas): {figure_path.name}")
                
                # Generar gráfica comparativa de barras (KPI bar comparison LP vs MPC)
                print(f"    Generando gráfica de barras comparativa de KPIs...")
                try:
                    df_kpis_lp = load_lp_kpis(archetype_name)
                    bar_figure_filename = f"comparison_bars_{archetype_name}_{lat}_{lon}_{date}.png"
                    bar_figure_path = results_dir / bar_figure_filename
                    plot_kpi_bar_comparison(
                        archetype_name=archetype_name,
                        kpis_lp=df_kpis_lp,
                        kpis_mpc=df_kpis,
                        lat=lat,
                        lon=lon,
                        date=date,
                        output_path=bar_figure_path
                    )
                    print(f"    [OK] Gráfica de barras: {bar_figure_path.name}")
                except Exception as e:
                    print(f"    [WARNING] No se pudo generar gráfica de barras: {e}")
                
                # Mostrar resumen de KPIs
                ens_mpc = df_kpis[df_kpis['metric'] == 'ENS_MPC_kWh']['value'].values[0]
                ens_lp = df_kpis[df_kpis['metric'] == 'ENS_LP_kWh']['value'].values[0]
                ens_imp = df_kpis[df_kpis['metric'] == 'ENS_improvement_pct']['value'].values[0]

                print(f"    Resumen:")
                print(f"      ENS MPC: {ens_mpc:.3f} kWh")
                print(f"      ENS LP:  {ens_lp:.3f} kWh")
                print(f"      Mejora:  {ens_imp:.2f}%")

                # Acumular KPIs para la tabla consolidada (añadir coverage_ratio_real si existe)
                try:
                    df_kpis_lp_full = load_lp_kpis(archetype_name)
                    # Fusionar LP + MPC KPIs en un único DF para la tabla
                    lp_dict = dict(zip(df_kpis_lp_full['metric'], df_kpis_lp_full['value']))
                    mpc_dict = dict(zip(df_kpis['metric'], df_kpis['value']))
                    combined = {**lp_dict, **mpc_dict}
                    df_combined = pd.DataFrame([{'metric': k, 'value': v} for k, v in combined.items()])
                    all_kpis_for_table[archetype_name] = df_combined
                except Exception as e:
                    all_kpis_for_table[archetype_name] = df_kpis

                # Fan chart (10.2)
                if pv_real_series is not None:
                    try:
                        fan_filename = f"scenarios_fanchart_{archetype_name}_{lat}_{lon}_{date}.png"
                        fan_path = figures_mpc_dir / fan_filename
                        pv_real_scaled = pv_real_series * (pv_scaled_kw / pv_capacity_kw)
                        plot_scenarios_fanchart(
                            pv_scenarios=pv_scenarios,
                            pv_id_forecast=pv_id_scaled,
                            pv_real=pv_real_scaled,
                            archetype_name=archetype_name,
                            lat=lat, lon=lon, date=date,
                            output_path=fan_path
                        )
                        print(f"    [OK] Fan chart: {fan_path.name}")
                    except Exception as e:
                        print(f"    [WARNING] Fan chart falló: {e}")

                # Curva de duración del SoC (10.4)
                try:
                    soc_dur_filename = f"soc_duration_curve_{archetype_name}_{lat}_{lon}_{date}.png"
                    soc_dur_path = figures_mpc_dir / soc_dur_filename
                    plot_soc_duration_curve(
                        df_lp=df_lp, df_mpc=df_mpc,
                        archetype_name=archetype_name,
                        lat=lat, lon=lon, date=date,
                        system_cfg=scaled_system_cfg,
                        output_path=soc_dur_path
                    )
                    print(f"    [OK] Curva duración SoC: {soc_dur_path.name}")
                except Exception as e:
                    print(f"    [WARNING] Curva duración SoC falló: {e}")

            else:
                print(f"    [WARNING] No se calcularon KPIs (falta despacho LP)")
            
        except Exception as e:
            print(f"    [ERROR] Error procesando {archetype_name}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # 10. Figuras post-loop

    # Histograma de errores de pronóstico (10.1)
    if train_df is not None:
        print("\n  Generando histograma de distribución de errores...")
        try:
            hist_errors = compute_historical_errors(train_df, pv_capacity_kw)
            hist_filename = f"forecast_error_histogram_{lat}_{lon}_{date}.png"
            hist_path = ROOT / "results" / "figures" / "forecast" / hist_filename
            plot_forecast_error_histogram(hist_errors, lat, lon, date, hist_path)
            print(f"  [OK] Histograma de errores: {hist_path.name}")
        except Exception as e:
            print(f"  [WARNING] Histograma de errores falló: {e}")

    # Tabla comparativa cross-archetype (10.3)
    if all_kpis_for_table:
        print("\n  Generando tabla comparativa cross-archetype...")
        try:
            table_png = results_dir / f"kpis_comparison_table_{lat}_{lon}_{date}.png"
            table_csv = results_dir / f"kpis_comparison_table_{lat}_{lon}_{date}.csv"
            plot_kpis_table(all_kpis_for_table, lat, lon, date, table_png, table_csv)
            print(f"  [OK] Tabla de KPIs: {table_png.name} y {table_csv.name}")
        except Exception as e:
            print(f"  [WARNING] Tabla de KPIs falló: {e}")
            import traceback
            traceback.print_exc()

    # 11. Resumen final
    print("\n" + "=" * 60)
    print("RESUMEN FINAL")
    print("=" * 60)
    
    print(f"\nArchivos generados:")
    print(f"  [OK] Despachos MPC en: {mpc_dir}")
    print(f"  [OK] KPIs y gráficas comparativas en: {results_dir}")
    print(f"  [OK] Gráficas de despacho MPC en: {figures_mpc_dir}")
    
    print("\n" + "=" * 60)
    print("[OK] MPC completado para 5 arquetipos.")
    print("=" * 60)


if __name__ == "__main__":
    main()

