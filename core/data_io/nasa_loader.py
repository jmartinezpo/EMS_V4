"""
Módulo para descargar y procesar datos de radiación solar desde NASA POWER.
"""
import pandas as pd
import requests
import numpy as np
from datetime import datetime, timedelta
from typing import Tuple
import time


def get_ghi_year(lat: float, lon: float, start_date: str, end_date: str) -> pd.DataFrame:
    """
    Descarga datos NASA POWER desde start_date hasta end_date.
    Devuelve DataFrame horario con columna 'ghi'.
    
    Args:
        lat: Latitud en grados decimales
        lon: Longitud en grados decimales
        start_date: Fecha inicio en formato 'YYYY-MM-DD'
        end_date: Fecha fin en formato 'YYYY-MM-DD' (inclusive)
    
    Returns:
        DataFrame con índice datetime (sin timezone, hora local) y columna 'ghi' en W/m²
    """
    # Convertir fechas a datetime
    start = pd.to_datetime(start_date)
    end = pd.to_datetime(end_date)
    
    # NASA POWER API endpoint
    base_url = "https://power.larc.nasa.gov/api/temporal/hourly/point"
    
    # Parámetros de la solicitud
    params = {
        "parameters": "ALLSKY_SFC_SW_DWN",
        "community": "RE",
        "longitude": lon,
        "latitude": lat,
        "start": start.strftime("%Y%m%d"),
        "end": end.strftime("%Y%m%d"),
        "format": "JSON"
    }
    
    print(f"Descargando datos NASA POWER...")
    print(f"  Lat: {lat}, Lon: {lon}")
    print(f"  Período: {start_date} a {end_date}")
    
    # Realizar solicitud
    try:
        response = requests.get(base_url, params=params, timeout=120)
        response.raise_for_status()
        data = response.json()
    except requests.exceptions.RequestException as e:
        raise Exception(f"Error al descargar datos de NASA POWER: {e}")
    
    # Debug: verificar estructura básica
    if "messages" in data:
        print(f"  Mensajes de la API: {data['messages']}")
    
    # Extraer datos y metadatos
    if "properties" not in data:
        raise Exception("Respuesta de NASA POWER no contiene 'properties'")
    
    props = data["properties"]
    
    # La estructura puede variar, intentar diferentes formas
    if "parameter" in props:
        parameter_data = props.get("parameter", {}).get("ALLSKY_SFC_SW_DWN", {})
    elif "parameters" in props:
        parameter_data = props.get("parameters", {}).get("ALLSKY_SFC_SW_DWN", {})
    else:
        # Intentar acceso directo
        parameter_data = props.get("ALLSKY_SFC_SW_DWN", {})
    
    if not parameter_data:
        # Debug: mostrar qué claves hay disponibles
        available_keys = list(props.keys()) if isinstance(props, dict) else []
        raise Exception(f"No se encontraron datos de ALLSKY_SFC_SW_DWN. Claves disponibles: {available_keys}")
    
    # Construir DataFrame desde los datos
    # NASA POWER devuelve datos en hora local (local solar time)
    # La estructura es: clave = "YYYYMMDDHH", valor = número
    records = []
    for datetime_str, value in parameter_data.items():
        try:
            # datetime_str formato: "YYYYMMDDHH" (10 dígitos)
            if len(datetime_str) == 10 and datetime_str.isdigit():
                # Parsear fecha y hora directamente como hora local
                year = int(datetime_str[0:4])
                month = int(datetime_str[4:6])
                day = int(datetime_str[6:8])
                hour = int(datetime_str[8:10])
                
                if hour < 0 or hour > 23:
                    continue
                
                # Crear datetime sin timezone (hora local)
                dt_local = pd.Timestamp(year, month, day, hour)
                
                # Convertir value a float
                try:
                    ghi_val = float(value) if value is not None and value != "" else np.nan
                except (ValueError, TypeError):
                    ghi_val = np.nan
                
                records.append({
                    'datetime': dt_local,
                    'ghi': ghi_val
                })
            else:
                # Intentar parsing alternativo
                try:
                    dt_local = pd.to_datetime(datetime_str, format="%Y%m%d%H")
                    # Asegurar que no tenga timezone
                    if dt_local.tz is not None:
                        dt_local = dt_local.tz_localize(None)
                    
                    ghi_val = float(value) if value is not None and value != "" else np.nan
                    
                    records.append({
                        'datetime': dt_local,
                        'ghi': ghi_val
                    })
                except:
                    continue
        except (ValueError, TypeError, KeyError) as e:
            # Si falla el parsing, saltar este registro
            continue
    
    if not records:
        raise Exception("No se pudieron extraer registros de la respuesta de NASA POWER. Verifique la estructura de datos.")
    
    df = pd.DataFrame(records)
    if len(df) == 0:
        raise Exception("DataFrame vacío después de procesar datos de NASA POWER")
    
    df = df.set_index('datetime').sort_index()
    
    # Asegurar que no hay valores negativos
    df['ghi'] = df['ghi'].clip(lower=0)
    
    # Resampleo a 1 hora (por si hay duplicados o faltantes)
    df = df.resample('1h').mean()
    
    # Interpolación suave para valores faltantes (máximo 2 horas consecutivas)
    df['ghi'] = df['ghi'].interpolate(method='linear', limit=2, limit_direction='both')
    
    # Rellenar cualquier NaN restante con 0
    df['ghi'] = df['ghi'].fillna(0)
    
    # Aplicar control de calidad: valores fuera de rango razonable
    df.loc[df['ghi'] > 1400, 'ghi'] = 1400  # Máximo físico razonable
    df.loc[df['ghi'] < 0, 'ghi'] = 0
    
    # Asegurar que el rango cubra exactamente desde start 00:00 hasta end 23:00
    # Reindexar para tener 24 horas por día
    date_range = pd.date_range(start=start.normalize(), end=end.normalize() + pd.Timedelta(hours=23), freq='1h')
    df = df.reindex(date_range, fill_value=0)
    
    # Asegurar que no hay valores negativos después del reindex
    df['ghi'] = df['ghi'].clip(lower=0)
    
    print(f"  Datos descargados: {len(df)} registros horarios")
    print(f"  Rango temporal: {df.index.min()} a {df.index.max()}")
    
    return df


def _test_nasa_loader():
    """Función de prueba para verificar el loader."""
    lat, lon = 5.07, -75.5
    start = "2023-07-20"
    end = "2024-07-20"
    
    df = get_ghi_year(lat, lon, start, end)
    print(f"\nDataFrame shape: {df.shape}")
    print(f"\nPrimeras filas:")
    print(df.head(10))
    print(f"\nEstadísticas:")
    print(df.describe())


if __name__ == "__main__":
    _test_nasa_loader()

