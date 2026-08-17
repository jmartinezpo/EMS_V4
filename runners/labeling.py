"""
Runner para descargar, procesar y etiquetar datos de radiación solar.
Punto de entrada del usuario.
"""
import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path
import sys

# Agregar el directorio raíz al path para imports
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from core.data_io.nasa_loader import get_ghi_year
from core.labeling.labeling import run_labeling


def parse_arguments():
    """Parsea argumentos de línea de comandos."""
    parser = argparse.ArgumentParser(
        description='Descarga y etiqueta datos de radiación solar desde NASA POWER'
    )
    parser.add_argument('--lat', type=float, required=True,
                       help='Latitud en grados decimales')
    parser.add_argument('--lon', type=float, required=True,
                       help='Longitud en grados decimales')
    parser.add_argument('--date', type=str, required=True,
                       help='Fecha objetivo en formato YYYY-MM-DD')
    
    return parser.parse_args()


def main():
    """Función principal."""
    args = parse_arguments()
    
    # Validar y convertir fecha
    try:
        target_date = datetime.strptime(args.date, '%Y-%m-%d')
    except ValueError:
        print(f"Error: Fecha inválida '{args.date}'. Use formato YYYY-MM-DD")
        sys.exit(1)
    
    # Calcular rango de descarga
    start_date = target_date - timedelta(days=365)
    start_str = start_date.strftime('%Y-%m-%d')
    target_str = target_date.strftime('%Y-%m-%d')
    
    print("=" * 60)
    print("MÓDULO DE ETIQUETADO - EMS_V4")
    print("=" * 60)
    print(f"\nParámetros:")
    print(f"  Latitud: {args.lat}")
    print(f"  Longitud: {args.lon}")
    print(f"  Fecha objetivo (n): {target_str}")
    print(f"  Rango descarga: {start_str} a {target_str}")
    print()
    
    # 1. Descargar datos
    try:
        df_year = get_ghi_year(args.lat, args.lon, start_str, target_str)
    except Exception as e:
        print(f"\n❌ Error al descargar datos: {e}")
        sys.exit(1)
    
    # 2. Guardar configuración del sitio
    raw_dir = ROOT / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    
    site_config = {
        "lat": args.lat,
        "lon": args.lon,
        "date": target_str
    }
    
    site_config_path = raw_dir / "site_config.json"
    with open(site_config_path, 'w') as f:
        json.dump(site_config, f, indent=2)
    print(f"\n[OK] Configuración del sitio guardada: {site_config_path}")
    
    # 3. Procesar y etiquetar
    try:
        metadata = run_labeling(
            df_year=df_year,
            target_date=target_str,
            lat=args.lat,
            lon=args.lon,
            output_dir=ROOT
        )
    except Exception as e:
        print(f"\n[ERROR] Error en el procesamiento: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # 3. Resumen final
    print("\n" + "=" * 60)
    print("RESUMEN FINAL")
    print("=" * 60)
    print(f"\nRango descargado:")
    print(f"  Inicio: {start_str}")
    print(f"  Fin: {target_str}")
    print(f"  Total registros: {len(df_year)}")
    
    print(f"\nEtiquetas (train):")
    print(f"  Clear: {metadata['num_dias_clear']} días")
    print(f"  Partial: {metadata['num_dias_partial']} días")
    print(f"  Cloudy: {metadata['num_dias_cloudy']} días")
    print(f"  Test label: {metadata['label_test']}")
    
    print(f"\nArchivos guardados:")
    print(f"  [OK] data/raw/site_config.json")
    print(f"  [OK] data/raw/year_raw.parquet")
    print(f"  [OK] data/processed/train.parquet")
    print(f"  [OK] data/processed/test_day.parquet")
    print(f"  [OK] data/processed/label_meta.json")
    
    print(f"\nFiguras generadas:")
    print(f"  [OK] results/figures/labeling/year_heatmap.png")
    print(f"  [OK] results/figures/labeling/target_day.png")
    
    print("\n" + "=" * 60)
    print("[OK] PROCESO COMPLETADO EXITOSAMENTE")
    print("=" * 60)
    print("\nLos datos estan listos para el modulo FORECAST.")
    print("Ejecuta: python runners/forecast.py")


if __name__ == "__main__":
    main()

