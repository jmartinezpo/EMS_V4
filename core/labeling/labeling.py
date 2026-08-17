"""
Módulo para etiquetar días según características de radiación solar.
"""
import pandas as pd
import numpy as np
import json
import yaml
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple
import matplotlib.pyplot as plt


def calculate_daily_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calcula estadísticas diarias de GHI.
    
    Args:
        df: DataFrame con índice datetime y columna 'ghi'
    
    Returns:
        DataFrame con estadísticas por día
    """
    daily_stats = []
    
    for date, day_data in df.groupby(df.index.date):
        ghi_values = day_data['ghi'].values
        
        # Integrar GHI del día (kWh/m²) - convertir de W/m² a kWh/m²
        daily_integral = ghi_values.sum() / 1000.0  # W/m² * horas / 1000 = kWh/m²
        
        # Estadísticas
        max_ghi = ghi_values.max()
        mean_ghi = ghi_values.mean()
        
        # Calcular std solo de horas diurnas (6-18) para criterio más físico
        hour_mask = (day_data.index.hour >= 6) & (day_data.index.hour <= 17)
        day_hours = day_data[hour_mask]
        if len(day_hours) > 0:
            std_ghi = day_hours['ghi'].std()
        else:
            std_ghi = 0.0
        
        daily_stats.append({
            'date': pd.Timestamp(date),
            'daily_integral': daily_integral,
            'max_ghi': max_ghi,
            'std_ghi': std_ghi,
            'mean_ghi': mean_ghi
        })
    
    return pd.DataFrame(daily_stats).set_index('date')


def label_days(daily_stats: pd.DataFrame) -> pd.DataFrame:
    """
    Etiqueta cada día como clear, partial o cloudy usando criterio físico.
    
    Criterio:
    - clear: integral > 5.5 kWh/m² y std < 0.35 * max_ghi (std calculada solo horas diurnas)
    - partial: integral > 3.5 kWh/m²
    - cloudy: integral <= 3.5 kWh/m²
    
    Args:
        daily_stats: DataFrame con estadísticas diarias
    
    Returns:
        DataFrame con columna 'label' agregada
    """
    stats = daily_stats.copy()
    
    # Etiquetar días usando criterio físico
    labels = []
    for idx, row in stats.iterrows():
        integral = row['daily_integral']
        max_ghi = row['max_ghi']
        std_ghi = row['std_ghi']
        
        # Usar 0.35 en lugar de 0.25 para ser más realista con la variabilidad natural
        if integral > 5.5 and std_ghi < 0.35 * max_ghi:
            label = 'clear'
        elif integral > 3.5:
            label = 'partial'
        else:
            label = 'cloudy'
        
        labels.append(label)
    
    stats['label'] = labels
    return stats


def split_train_test(df: pd.DataFrame, target_date: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Separa datos en entrenamiento y test sin leakage.
    
    Args:
        df: DataFrame completo con índice datetime
        target_date: Fecha objetivo en formato 'YYYY-MM-DD'
    
    Returns:
        Tuple (train_df, test_df)
    """
    # Convertir target_date a datetime.date
    target = pd.to_datetime(target_date).date()
    
    # Agregar columna 'date' para facilitar el filtrado
    df = df.copy()
    df['date'] = df.index.date
    
    # Train: todos los días anteriores a target_date
    train_df = df[df['date'] < target].copy()
    train_df = train_df.drop(columns=['date'])
    
    # Test: solo el día target_date
    test_df = df[df['date'] == target].copy()
    test_df = test_df.drop(columns=['date'])
    
    # Verificación: test debe tener exactamente 24 horas
    assert test_df.shape[0] == 24, f"Test tiene {test_df.shape[0]} horas, debería tener 24"
    
    return train_df, test_df


def run_labeling(df_year: pd.DataFrame, target_date: str, 
                 lat: float, lon: float,
                 output_dir: Path) -> Dict:
    """
    Ejecuta el proceso completo de etiquetado y separación.
    
    Args:
        df_year: DataFrame con datos del año completo
        target_date: Fecha objetivo en formato 'YYYY-MM-DD'
        lat: Latitud
        lon: Longitud
        output_dir: Directorio base para guardar resultados
    
    Returns:
        Diccionario con metadatos del proceso
    """
    print("\n=== Procesando etiquetado ===")
    
    # 0. Cargar configuración del sistema para obtener capacidad FV
    config_path = output_dir / "config" / "system.yaml"
    with open(config_path, 'r') as f:
        system_config = yaml.safe_load(f)
    pv_capacity_kw = system_config['pv']['nominal_kw']
    print(f"  Capacidad FV: {pv_capacity_kw} kW")
    
    # 1. Generar PV_real para todo el año
    df_year = df_year.copy()
    df_year['pv_real'] = pv_capacity_kw * (df_year['ghi'] / 1000.0)
    
    # 2. Separar train/test ANTES de calcular estadísticas
    train_df, test_df = split_train_test(df_year, target_date)
    
    print(f"  Train: {len(train_df)} registros ({train_df.index.min()} a {train_df.index.max()})")
    print(f"  Test: {len(test_df)} registros ({test_df.index.min()} a {test_df.index.max()})")
    
    # 3. Calcular estadísticas diarias SOLO del train (sin leakage)
    train_daily_stats = calculate_daily_stats(train_df)
    
    # 4. Etiquetar días del train
    train_daily_stats = label_days(train_daily_stats)
    
    # 5. Etiquetar el día test usando el mismo criterio físico
    test_daily_stats = calculate_daily_stats(test_df)
    if len(test_daily_stats) > 0:
        test_row = test_daily_stats.iloc[0]
        integral = test_row['daily_integral']
        max_ghi = test_row['max_ghi']
        std_ghi = test_row['std_ghi']
        
        if integral > 5.5 and std_ghi < 0.35 * max_ghi:
            test_label = 'clear'
        elif integral > 3.5:
            test_label = 'partial'
        else:
            test_label = 'cloudy'
        
        test_daily_stats.loc[test_daily_stats.index[0], 'label'] = test_label
    
    # 6. Agregar etiquetas a los DataFrames horarios
    # Crear mapeo de fecha a label para train
    train_label_map = train_daily_stats['label'].to_dict()
    
    # Agregar columna 'date' temporalmente para hacer el merge
    train_df = train_df.copy()
    train_df['date'] = train_df.index.date
    train_df['date_ts'] = pd.to_datetime(train_df['date'])
    train_df['label'] = train_df['date_ts'].map(train_label_map)
    train_df = train_df.drop(columns=['date', 'date_ts'])
    
    # Agregar label al test
    test_df = test_df.copy()
    if len(test_daily_stats) > 0:
        test_df['label'] = test_label
    
    # 7. Contar etiquetas
    label_counts = train_daily_stats['label'].value_counts().to_dict()
    label_counts['test'] = test_label if len(test_daily_stats) > 0 else None
    
    print(f"\n  Etiquetas en train:")
    for label, count in label_counts.items():
        if label != 'test':
            print(f"    {label}: {count} días")
    if label_counts.get('test'):
        print(f"  Etiqueta test: {label_counts['test']}")
    
    # 8. Guardar archivos
    raw_dir = output_dir / "data" / "raw"
    processed_dir = output_dir / "data" / "processed"
    figures_dir = output_dir / "results" / "figures" / "labeling"
    
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    
    # Guardar datos raw (sin pv_real ni label)
    df_year_raw = df_year[['ghi']].copy()
    df_year_raw.to_parquet(raw_dir / "year_raw.parquet")
    print(f"\n  Guardado: {raw_dir / 'year_raw.parquet'}")
    
    # Guardar train y test con ghi, pv_real y label
    train_df.to_parquet(processed_dir / "train.parquet")
    test_df.to_parquet(processed_dir / "test_day.parquet")
    print(f"  Guardado: {processed_dir / 'train.parquet'}")
    print(f"  Guardado: {processed_dir / 'test_day.parquet'}")
    
    # Guardar metadata
    metadata = {
        "lat": lat,
        "lon": lon,
        "fecha_n": target_date,
        "fecha_train_inicio": str(train_df.index.min().date()),
        "fecha_train_fin": str(train_df.index.max().date()),
        "fecha_test": str(test_df.index.min().date()) if len(test_df) > 0 else None,
        "num_dias_clear": label_counts.get('clear', 0),
        "num_dias_partial": label_counts.get('partial', 0),
        "num_dias_cloudy": label_counts.get('cloudy', 0),
        "label_test": label_counts.get('test'),
        "version": "1.0"
    }
    
    with open(processed_dir / "label_meta.json", 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"  Guardado: {processed_dir / 'label_meta.json'}")
    
    # 8. Generar gráficos
    plot_year_heatmap(df_year, figures_dir / "year_heatmap.png")
    if len(test_df) > 0:
        plot_target_day(test_df, figures_dir / "target_day.png")
    
    print(f"\n  Gráficos guardados en: {figures_dir}")
    
    return metadata


def plot_year_heatmap(df: pd.DataFrame, output_path: Path):
    """
    Genera heatmap de GHI del año completo.
    """
    # Preparar datos para heatmap: día del año vs hora del día
    df_plot = df.copy()
    df_plot['day_of_year'] = df_plot.index.dayofyear
    df_plot['hour'] = df_plot.index.hour
    
    # Crear matriz para heatmap
    pivot_data = df_plot.pivot_table(
        values='ghi',
        index='day_of_year',
        columns='hour',
        aggfunc='mean'
    )
    
    # Crear figura
    fig, ax = plt.subplots(figsize=(14, 8))
    im = ax.imshow(pivot_data.values, aspect='auto', cmap='YlOrRd', 
                   vmin=0, vmax=1000, origin='lower', interpolation='nearest')
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('GHI (W/m²)', fontsize=11)
    
    ax.set_xlabel('Hora del día', fontsize=12)
    ax.set_ylabel('Día del año', fontsize=12)
    ax.set_title('Heatmap de GHI - Año Completo', fontsize=14, fontweight='bold')
    
    # Ajustar ticks del eje X (horas)
    ax.set_xticks(range(0, 24, 2))
    ax.set_xticklabels(range(0, 24, 2))
    
    # Ajustar ticks del eje Y (días del año - mostrar algunos puntos clave)
    num_days = len(pivot_data)
    y_ticks = np.linspace(0, num_days-1, min(12, num_days), dtype=int)
    ax.set_yticks(y_ticks)
    ax.set_yticklabels([pivot_data.index[i] for i in y_ticks])
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"    {output_path.name}")


def plot_target_day(df: pd.DataFrame, output_path: Path):
    """
    Grafica la curva de GHI y PV_real del día objetivo.
    """
    fig, ax1 = plt.subplots(figsize=(12, 6))
    
    hours = df.index.hour
    
    # Eje izquierdo para GHI
    color_ghi = '#d62728'
    ax1.set_xlabel('Hora del día', fontsize=12)
    ax1.set_ylabel('GHI (W/m²)', fontsize=12, color=color_ghi)
    line1 = ax1.plot(hours, df['ghi'], marker='o', linewidth=2, markersize=6, 
                     color=color_ghi, label='GHI')
    ax1.fill_between(hours, 0, df['ghi'], alpha=0.2, color=color_ghi)
    ax1.tick_params(axis='y', labelcolor=color_ghi)
    ax1.set_xlim(-0.5, 23.5)
    ax1.set_xticks(range(0, 24, 2))
    ax1.grid(True, alpha=0.3, linestyle='--')
    
    # Eje derecho para PV_real
    ax2 = ax1.twinx()
    color_pv = '#1f77b4'
    ax2.set_ylabel('PV Real (kW)', fontsize=12, color=color_pv)
    line2 = ax2.plot(hours, df['pv_real'], marker='s', linewidth=2, markersize=6, 
                     color=color_pv, label='PV Real', linestyle='--')
    ax2.tick_params(axis='y', labelcolor=color_pv)
    
    # Título
    ax1.set_title(f'GHI y PV Real del día objetivo - {df.index[0].date()}', 
                  fontsize=14, fontweight='bold')
    
    # Estadísticas
    max_ghi = df['ghi'].max()
    mean_ghi = df['ghi'].mean()
    daily_integral_ghi = df['ghi'].sum() / 1000.0  # kWh/m²
    max_pv = df['pv_real'].max()
    mean_pv = df['pv_real'].mean()
    daily_energy_pv = df['pv_real'].sum()  # kWh
    
    textstr = (f'GHI:\n'
               f'  Max: {max_ghi:.0f} W/m²\n'
               f'  Promedio: {mean_ghi:.0f} W/m²\n'
               f'  Integral: {daily_integral_ghi:.2f} kWh/m²\n\n'
               f'PV Real:\n'
               f'  Max: {max_pv:.2f} kW\n'
               f'  Promedio: {mean_pv:.2f} kW\n'
               f'  Energía: {daily_energy_pv:.2f} kWh')
    
    ax1.text(0.02, 0.98, textstr, transform=ax1.transAxes, fontsize=9,
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))
    
    # Leyenda combinada
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='upper right', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"    {output_path.name}")

