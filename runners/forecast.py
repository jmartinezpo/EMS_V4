"""
Runner para el módulo de pronóstico day-ahead e intradía.
"""
import pandas as pd
import numpy as np
import json
import yaml
from pathlib import Path
import matplotlib.pyplot as plt
import sys

# Configuración visual consistente para todas las figuras del módulo de pronóstico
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

from core.forecast.dayahead import run_dayahead_forecast
from core.forecast.intraday import intraday_blocked
from core.forecast.metrics import rmse, mae, mape


def load_data():
    """Carga los datos necesarios para el pronóstico."""
    # Leer configuración del sitio
    site_config_path = ROOT / "data" / "raw" / "site_config.json"
    if not site_config_path.exists():
        raise FileNotFoundError(
            f"Archivo de configuracion del sitio no encontrado: {site_config_path}\n"
            "Ejecuta primero: python runners/labeling.py --lat X --lon Y --date YYYY-MM-DD"
        )
    
    with open(site_config_path, 'r') as f:
        site_config = json.load(f)
    
    lat = site_config['lat']
    lon = site_config['lon']
    fecha_n = site_config['date']
    
    # Leer configuración del sistema
    config_path = ROOT / "config" / "system.yaml"
    with open(config_path, 'r') as f:
        system_config = yaml.safe_load(f)
    
    # Leer datos
    train_df = pd.read_parquet(ROOT / "data" / "processed" / "train.parquet")
    test_df = pd.read_parquet(ROOT / "data" / "processed" / "test_day.parquet")
    
    pv_capacity_kw = system_config['pv']['nominal_kw']
    
    return train_df, test_df, pv_capacity_kw, lat, lon, fecha_n


def save_metrics(metrics_dict: dict, output_path: Path):
    """Guarda métricas en formato JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Convertir Series a listas si es necesario
    metrics_serializable = {}
    for key, value in metrics_dict.items():
        if isinstance(value, (pd.Series, pd.DataFrame)):
            metrics_serializable[key] = value.to_dict() if hasattr(value, 'to_dict') else value.tolist()
        elif isinstance(value, (np.integer, np.floating)):
            metrics_serializable[key] = float(value)
        elif isinstance(value, np.ndarray):
            metrics_serializable[key] = value.tolist()
        else:
            metrics_serializable[key] = value
    
    with open(output_path, 'w') as f:
        json.dump(metrics_serializable, f, indent=2)


def plot_forecast_da(test_df: pd.DataFrame, pv_DA_hat: pd.Series, 
                    lat: float, lon: float, fecha_n: str, output_path: Path):
    """Genera gráfica de pronóstico day-ahead vs real."""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    hours = test_df.index.hour
    
    # Línea negra: pv_real
    ax.plot(hours, test_df['pv_real'], 'k-', linewidth=2.5, marker='o', 
            markersize=8, label='PV Real', zorder=3)
    
    # Línea azul: pv_DA_hat
    ax.plot(hours, pv_DA_hat, 'b-', linewidth=2, marker='s', 
            markersize=6, label='PV Day-Ahead Forecast', zorder=2)
    
    # Banda gris con error absoluto
    error_abs = np.abs(test_df['pv_real'] - pv_DA_hat)
    ax.fill_between(hours, test_df['pv_real'] - error_abs, 
                    test_df['pv_real'] + error_abs, 
                    alpha=0.2, color='gray', label='Error absoluto', zorder=1)
    
    ax.set_xlabel('Hora del día [h]', fontsize=12)
    ax.set_ylabel('Potencia FV [kW]', fontsize=12)
    ax.set_title(f'Day-Ahead Forecast vs Real - {fecha_n}\nLat: {lat}, Lon: {lon}',
                 fontsize=14, fontweight='bold')
    ax.set_xlim(-0.5, 23.5)
    ax.set_xticks(range(0, 24, 2))
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.legend(loc='best', fontsize=10)
    
    # Agregar métricas en el gráfico
    rmse_val = rmse(test_df['pv_real'], pv_DA_hat)
    mae_val = mae(test_df['pv_real'], pv_DA_hat)
    mape_val = mape(test_df['pv_real'], pv_DA_hat)
    
    textstr = f'RMSE: {rmse_val:.3f} kW\nMAE: {mae_val:.3f} kW\nMAPE: {mape_val:.2f}%'
    ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_forecast_id(test_df: pd.DataFrame, pv_DA_hat: pd.Series, pv_ID_hat: pd.Series,
                    lat: float, lon: float, fecha_n: str, output_path: Path):
    """Genera gráfica de pronóstico intradía vs real."""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    hours = test_df.index.hour
    
    # Línea negra: pv_real
    ax.plot(hours, test_df['pv_real'], 'k-', linewidth=2.5, marker='o', 
            markersize=8, label='PV Real', zorder=3)
    
    # Línea azul: pv_DA_hat
    ax.plot(hours, pv_DA_hat, 'b--', linewidth=2, marker='s', 
            markersize=6, label='PV Day-Ahead', alpha=0.7, zorder=2)
    
    # Línea naranja: pv_ID_hat
    ax.plot(hours, pv_ID_hat, color='#ff7f0e', linewidth=2.5, marker='^', 
            markersize=6, label='PV Intraday', zorder=2)
    
    ax.set_xlabel('Hora del día [h]', fontsize=12)
    ax.set_ylabel('Potencia FV [kW]', fontsize=12)
    ax.set_title(f'Intraday Forecast vs Real - {fecha_n}\nLat: {lat}, Lon: {lon}',
                 fontsize=14, fontweight='bold')
    ax.set_xlim(-0.5, 23.5)
    ax.set_xticks(range(0, 24, 2))
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.legend(loc='best', fontsize=10)
    
    # Agregar métricas en el gráfico
    rmse_da = rmse(test_df['pv_real'], pv_DA_hat)
    rmse_id = rmse(test_df['pv_real'], pv_ID_hat)
    mae_da = mae(test_df['pv_real'], pv_DA_hat)
    mae_id = mae(test_df['pv_real'], pv_ID_hat)
    
    textstr = (f'Day-Ahead:\n'
               f'  RMSE: {rmse_da:.3f} kW\n'
               f'  MAE: {mae_da:.3f} kW\n\n'
               f'Intraday:\n'
               f'  RMSE: {rmse_id:.3f} kW\n'
               f'  MAE: {mae_id:.3f} kW')
    ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def main():
    """Función principal."""
    print("=" * 60)
    print("MÓDULO DE PRONÓSTICO - EMS_V4")
    print("=" * 60)
    
    # 1. Cargar datos (lee automáticamente de site_config.json)
    print("\nCargando datos...")
    try:
        train_df, test_df, pv_capacity_kw, lat, lon, fecha_n = load_data()
    except FileNotFoundError as e:
        print(f"\n[ERROR] {e}")
        sys.exit(1)
    print(f"  Train: {len(train_df)} registros")
    print(f"  Test: {len(test_df)} registros")
    print(f"  Capacidad FV: {pv_capacity_kw} kW")
    print(f"  Fecha objetivo: {fecha_n}")
    
    # 2. Ejecutar pronóstico day-ahead
    da_results = run_dayahead_forecast(train_df, test_df, pv_capacity_kw)
    
    # Recuperar modelo operativo (solo entre persistence y sarimax)
    best_model = da_results['best_model']
    oracle_model = da_results['oracle_model']
    
    print(f"\n✓ Modelo DA operativo (para EMS): {best_model}")
    print(f"✓ Modelo oracle (solo referencia): {oracle_model}")
    
    # 3. Extraer pronóstico del modelo operativo
    pv_DA_hat_best = da_results['models'][best_model]['y_hat']
    
    # Asegurar que tiene el mismo índice que test_df
    pv_DA_hat_best.index = test_df.index
    
    # 4. Guardar pronóstico day-ahead
    output_dir = ROOT / "data" / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Crear DataFrame con todos los pronósticos
    # pv_DA_hat es SIEMPRE el modelo operativo
    pv_DA_df = pd.DataFrame({
        'pv_real': test_df['pv_real'],
        'pv_DA_hat': pv_DA_hat_best,  # Modelo operativo
        'pv_DA_persistence': da_results['models']['persistence']['y_hat'],
        'pv_DA_sarimax': da_results['models']['sarimax']['y_hat'],
        'pv_DA_ghi_regression': da_results['models']['ghi_regression']['y_hat']  # Oracle
    })
    pv_DA_df.to_parquet(output_dir / "pv_DA_hat.parquet")
    print(f"\n✓ Guardado: {output_dir / 'pv_DA_hat.parquet'}")
    
    # 5. Guardar métricas day-ahead
    # Calcular métricas del modelo operativo para el día objetivo
    metrics_operational = da_results['models'][best_model]['metrics_test']
    
    metrics_da = {
        'best_model': best_model,
        'operational_models': da_results['operational_models'],
        'oracle_model': da_results['oracle_model'],
        'backtest_metrics': {
            model_name: model_data['metrics_backtest']
            for model_name, model_data in da_results['models'].items()
        },
        'test_metrics': {
            model_name: model_data['metrics_test']
            for model_name, model_data in da_results['models'].items()
        },
        'test_metrics_operational': metrics_operational  # Métricas del modelo operativo
    }
    
    results_dir = ROOT / "results" / "forecast"
    results_dir.mkdir(parents=True, exist_ok=True)
    save_metrics(metrics_da, results_dir / "metrics_dayahead.json")
    print(f"✓ Guardado: {results_dir / 'metrics_dayahead.json'}")
    
    # 6. Generar gráfica day-ahead (usando modelo operativo)
    figures_dir = ROOT / "results" / "figures" / "forecast"
    figures_dir.mkdir(parents=True, exist_ok=True)
    
    figure_name_da = f"forecast_vs_real_DA_{lat}_{lon}_{fecha_n}.png"
    plot_forecast_da(test_df, pv_DA_hat_best, lat, lon, fecha_n, 
                     figures_dir / figure_name_da)
    print(f"✓ Gráfica DA: {figures_dir / figure_name_da}")
    
    # 7. Corrección intradía (usando modelo operativo)
    print("\n=== Intraday Correction (Blocked Updates) ===")
    print(f"  Usando modelo operativo: {best_model}")
    
    # Asegurar que usamos el modelo operativo
    pv_da_operational = pv_DA_df['pv_DA_hat']  # Modelo operativo
    pv_real = pv_DA_df['pv_real']
    
    # Horas de actualización intradía (en horas 0-23)
    update_hours = [6, 9, 12]
    print(f"  Horas de actualización: {update_hours}")
    
    pv_ID_hat = intraday_blocked(
        pv_da=pv_da_operational,
        pv_real=pv_real,
        pv_capacity_kw=pv_capacity_kw,
        update_hours=update_hours,
    )
    
    # 8. Guardar pronóstico intradía
    pv_ID_df = pd.DataFrame({
        'pv_real': pv_real,
        'pv_DA_hat': pv_da_operational,  # Modelo operativo
        'pv_ID_hat': pv_ID_hat
    })
    pv_ID_df.to_parquet(output_dir / "pv_ID_hat.parquet")
    print(f"✓ Guardado: {output_dir / 'pv_ID_hat.parquet'}")
    
    # 9. Calcular métricas intradía (comparando pv_ID_hat vs pv_real)
    metrics_id = {
        'rmse': rmse(pv_real, pv_ID_hat),
        'mae': mae(pv_real, pv_ID_hat),
        'mape': mape(pv_real, pv_ID_hat),
        'operational_model': best_model
    }
    save_metrics(metrics_id, results_dir / "metrics_intraday.json")
    print(f"✓ Guardado: {results_dir / 'metrics_intraday.json'}")
    
    # 10. Generar gráfica intradía
    figure_name_id = f"forecast_vs_real_ID_{lat}_{lon}_{fecha_n}.png"
    plot_forecast_id(test_df, pv_da_operational, pv_ID_hat, lat, lon, fecha_n,
                     figures_dir / figure_name_id)
    print(f"✓ Gráfica ID: {figures_dir / figure_name_id}")
    
    # 11. Resumen final
    print("\n" + "=" * 60)
    print("RESUMEN FINAL")
    print("=" * 60)
    print(f"\nModelo DA operativo (para EMS): {best_model}")
    print(f"Modelo oracle (solo referencia): {oracle_model}")
    
    print(f"\nMétricas de backtest (promedio):")
    for model_name, model_data in da_results['models'].items():
        metrics = model_data['metrics_backtest']
        model_type = " (operational)" if model_name in da_results['operational_models'] else " (oracle)"
        print(f"  {model_name}{model_type}:")
        print(f"    RMSE: {metrics['rmse']:.3f} kW")
        print(f"    MAE: {metrics['mae']:.3f} kW")
        print(f"    MAPE: {metrics['mape']:.2f}%")
    
    print(f"\nMétricas del día objetivo (Day-Ahead - Modelo Operativo):")
    metrics_operational = da_results['models'][best_model]['metrics_test']
    print(f"  {best_model}:")
    print(f"    RMSE: {metrics_operational['rmse']:.3f} kW")
    print(f"    MAE: {metrics_operational['mae']:.3f} kW")
    print(f"    MAPE: {metrics_operational['mape']:.2f}%")
    
    print(f"\nMétricas del día objetivo (Intraday):")
    print(f"  RMSE: {metrics_id['rmse']:.3f} kW")
    print(f"  MAE: {metrics_id['mae']:.3f} kW")
    print(f"  MAPE: {metrics_id['mape']:.2f}%")
    
    print(f"\nArchivos generados:")
    print(f"  ✓ data/processed/pv_DA_hat.parquet")
    print(f"  ✓ data/processed/pv_ID_hat.parquet")
    print(f"  ✓ results/forecast/metrics_dayahead.json")
    print(f"  ✓ results/forecast/metrics_intraday.json")
    print(f"  ✓ results/figures/forecast/{figure_name_da}")
    print(f"  ✓ results/figures/forecast/{figure_name_id}")
    
    print("\n" + "=" * 60)
    print("✅ FORECAST module completed: day-ahead and intraday forecasts generated.")
    print("=" * 60)


if __name__ == "__main__":
    main()

