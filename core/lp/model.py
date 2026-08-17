"""
Formulación y resolución del problema de programación lineal (LP) para despacho óptimo.
"""
import pandas as pd
import numpy as np
from typing import Dict
from scipy.optimize import linprog
import warnings
warnings.filterwarnings('ignore')


def run_lp_for_archetype(
    archetype_name: str,
    load_profile: pd.Series,
    pv_da_forecast: pd.Series,
    system_cfg: Dict,
) -> pd.DataFrame:
    """
    Resuelve el LP para un día y un arquetipo.
    
    Args:
        archetype_name: Nombre del arquetipo (para logging)
        load_profile: Serie de 24 valores de demanda (kW)
        pv_da_forecast: Serie de 24 valores de PV pronosticado DA (kW)
        system_cfg: Diccionario con parámetros del sistema desde system.yaml
    
    Returns:
        DataFrame con columnas:
            hour, load_kw, pv_da_kw,
            p_ch_kw, p_dis_kw, ens_kw, curt_kw,
            soc_kwh
    """
    T = 24  # Horizonte temporal (horas)
    
    # Verificar que las series tengan 24 valores
    if len(load_profile) != T or len(pv_da_forecast) != T:
        raise ValueError(f"Las series deben tener exactamente {T} valores")
    
    # Extraer parámetros del sistema
    bess_capacity_kwh = system_cfg['battery']['capacity_kwh']
    bess_soc_min = system_cfg['battery']['soc_min']
    bess_soc_max = system_cfg['battery']['soc_max']
    bess_charge_power_kw = system_cfg['battery']['charge_power_kw']
    bess_discharge_power_kw = system_cfg['battery']['discharge_power_kw']
    bess_eff_charge = system_cfg['battery']['eff_charge']
    bess_eff_discharge = system_cfg['battery']['eff_discharge']
    soc_init_kwh = system_cfg['battery']['soc_init_kwh']
    
    # Calcular límites de SOC en kWh
    soc_min_kwh = bess_soc_min * bess_capacity_kwh
    soc_max_kwh = bess_soc_max * bess_capacity_kwh
    
    # Convertir series a arrays para facilitar el trabajo
    L = load_profile.values  # Demanda (kW)
    P = pv_da_forecast.values  # PV pronosticado (kW)
    
    # Variables de decisión (todas >= 0):
    # Para cada t: p_ch[t], p_dis[t], ens[t], curt[t]
    # Para cada t: soc[t] (SOC al inicio de la hora t, t=0..24)
    # Total: 4*T + (T+1) = 5*T + 1 variables
    
    n_vars = 5 * T + 1  # 4*T (p_ch, p_dis, ens, curt) + (T+1) (soc)
    
    # Índices de variables:
    # 0..T-1: p_ch[0..T-1]
    # T..2*T-1: p_dis[0..T-1]
    # 2*T..3*T-1: ens[0..T-1]
    # 3*T..4*T-1: curt[0..T-1]
    # 4*T..5*T: soc[0..T]
    
    # Función objetivo: minimizar C_ens * sum(ens) + C_curt * sum(curt) + C_cycle * sum(p_ch + p_dis)
    C_ens = 100.0
    C_curt = 1.0
    C_cycle = 0.1  # Penalización aumentada para desincentivar ciclos innecesarios
    
    c = np.zeros(n_vars)
    # Coeficientes para ens
    c[2*T:3*T] = C_ens
    # Coeficientes para curt
    c[3*T:4*T] = C_curt
    # Coeficientes para p_ch y p_dis (penalización de ciclos)
    c[0:T] = C_cycle
    c[T:2*T] = C_cycle
    
    # Restricciones de igualdad (A_eq * x = b_eq)
    # 1. Balance de potencia para cada hora t
    #    P[t] + p_dis[t] = (L[t] - ens[t]) + p_ch[t] + curt[t]
    #    Reordenando: P[t] + p_dis[t] - L[t] + ens[t] - p_ch[t] - curt[t] = 0
    
    A_eq = np.zeros((T, n_vars))
    b_eq = np.zeros(T)
    
    for t in range(T):
        # p_dis[t]
        A_eq[t, T + t] = 1.0
        # ens[t]
        A_eq[t, 2*T + t] = 1.0
        # p_ch[t]
        A_eq[t, t] = -1.0
        # curt[t]
        A_eq[t, 3*T + t] = -1.0
        # Término independiente
        b_eq[t] = L[t] - P[t]
    
    # 2. Dinámica del SOC
    #    soc[t+1] = soc[t] + eta_ch * p_ch[t] * dt - (1/eta_dis) * p_dis[t] * dt
    #    Reordenando: soc[t+1] - soc[t] - eta_ch * p_ch[t] * dt + (1/eta_dis) * p_dis[t] * dt = 0
    
    dt = 1.0  # 1 hora
    eta_ch = bess_eff_charge
    eta_dis = bess_eff_discharge
    
    A_eq_soc = np.zeros((T, n_vars))
    b_eq_soc = np.zeros(T)
    
    for t in range(T):
        # soc[t+1]
        A_eq_soc[t, 4*T + t + 1] = 1.0
        # soc[t]
        A_eq_soc[t, 4*T + t] = -1.0
        # p_ch[t]
        A_eq_soc[t, t] = -eta_ch * dt
        # p_dis[t]
        A_eq_soc[t, T + t] = (1.0 / eta_dis) * dt
    
    # Combinar todas las restricciones de igualdad
    A_eq_full = np.vstack([A_eq, A_eq_soc])
    b_eq_full = np.hstack([b_eq, b_eq_soc])
    
    # Restricciones de desigualdad (A_ub * x <= b_ub)
    # 1. Límites de SOC: soc_min <= soc[t] <= soc_max
    #    -soc[t] <= -soc_min  ->  soc[t] >= soc_min
    #    soc[t] <= soc_max
    
    A_ub_soc = np.zeros((2*(T+1), n_vars))
    b_ub_soc = np.zeros(2*(T+1))
    
    for t in range(T+1):
        # soc[t] >= soc_min  ->  -soc[t] <= -soc_min
        A_ub_soc[t, 4*T + t] = -1.0
        b_ub_soc[t] = -soc_min_kwh
        # soc[t] <= soc_max
        A_ub_soc[T+1 + t, 4*T + t] = 1.0
        b_ub_soc[T+1 + t] = soc_max_kwh
    
    # 2. Límites de potencia BESS
    #    0 <= p_ch[t] <= P_ch_max
    #    0 <= p_dis[t] <= P_dis_max
    
    A_ub_power = np.zeros((2*T, n_vars))
    b_ub_power = np.zeros(2*T)
    
    for t in range(T):
        # p_ch[t] <= P_ch_max
        A_ub_power[t, t] = 1.0
        b_ub_power[t] = bess_charge_power_kw
        # p_dis[t] <= P_dis_max
        A_ub_power[T + t, T + t] = 1.0
        b_ub_power[T + t] = bess_discharge_power_kw
    
    # 3. Límites físicos superiores para ENS y Curtailment
    #    ENS[t] <= load_profile[t] (no puede ser mayor que la demanda)
    #    curt[t] <= max(pv_profile[t], 0.0) (no puede ser mayor que la generación FV)
    
    A_ub_ens_curt = np.zeros((2*T, n_vars))
    b_ub_ens_curt = np.zeros(2*T)
    
    for t in range(T):
        # ens[t] <= load_profile[t]
        A_ub_ens_curt[t, 2*T + t] = 1.0  # ens[t]
        b_ub_ens_curt[t] = L[t]
        # curt[t] <= max(pv_profile[t], 0.0)
        A_ub_ens_curt[T + t, 3*T + t] = 1.0  # curt[t]
        b_ub_ens_curt[T + t] = max(P[t], 0.0)
    
    # Combinar todas las restricciones de desigualdad
    A_ub_full = np.vstack([A_ub_soc, A_ub_power, A_ub_ens_curt])
    b_ub_full = np.hstack([b_ub_soc, b_ub_power, b_ub_ens_curt])
    
    # Límites inferiores (todas las variables >= 0)
    bounds = [(0, None) for _ in range(n_vars)]
    
    # Condición inicial del SOC: soc[0] = soc_init_kwh
    # Esto se puede hacer agregando una restricción de igualdad adicional
    A_eq_init = np.zeros((1, n_vars))
    A_eq_init[0, 4*T] = 1.0  # soc[0]
    b_eq_init = np.array([soc_init_kwh])
    
    # Agregar a las restricciones de igualdad
    A_eq_full = np.vstack([A_eq_full, A_eq_init])
    b_eq_full = np.hstack([b_eq_full, b_eq_init])
    
    # Restricción suave para SOC final (soc[T] >= soc_init_kwh * 0.5)
    # Condición suave para evitar terminar con la batería totalmente vacía,
    # pero sin forzar ciclo diario perfecto
    A_ub_soc_final = np.zeros((1, n_vars))
    A_ub_soc_final[0, 4*T + T] = -1.0  # -soc[T] <= -soc_init_kwh * 0.5  ->  soc[T] >= soc_init_kwh * 0.5
    b_ub_soc_final = np.array([-soc_init_kwh * 0.5])
    
    # Agregar a las restricciones de desigualdad
    A_ub_full = np.vstack([A_ub_full, A_ub_soc_final])
    b_ub_full = np.hstack([b_ub_full, b_ub_soc_final])
    
    # Resolver el problema LP
    try:
        result = linprog(
            c=c,
            A_ub=A_ub_full,
            b_ub=b_ub_full,
            A_eq=A_eq_full,
            b_eq=b_eq_full,
            bounds=bounds,
            method='highs',
            options={'disp': False}
        )
        
        if not result.success:
            raise ValueError(f"LP no convergió para {archetype_name}: {result.message}")
        
        x = result.x
        
        # Extraer variables
        p_ch = x[0:T]
        p_dis = x[T:2*T]
        ens = x[2*T:3*T]
        curt = x[3*T:4*T]
        soc = x[4*T:5*T+1]
        
        # Construir DataFrame de resultados
        df_result = pd.DataFrame({
            'hour': range(T),
            'load_kw': L,
            'pv_da_kw': P,
            'p_ch_kw': p_ch,
            'p_dis_kw': p_dis,
            'ens_kw': ens,
            'curt_kw': curt,
            'soc_kwh': soc[:-1]  # SOC al inicio de cada hora (0..23)
        })
        
        return df_result
        
    except Exception as e:
        raise RuntimeError(f"Error al resolver LP para {archetype_name}: {str(e)}")

