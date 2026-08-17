"""
Formulación y resolución del problema MPC multiescenario.
"""
import pandas as pd
import numpy as np
from typing import Dict, Optional
from scipy.optimize import linprog
import warnings
warnings.filterwarnings('ignore')

from core.mpc.solver import solve_stochastic_lp


def validate_inputs_mpc(
    load_profile: pd.Series,
    pv_scenarios: pd.DataFrame,
    system_cfg: Dict,
    soc_initial: float,
    current_hour: int,
    horizon_hours: int
) -> None:
    """
    Valida inputs del MPC antes de optimizar.
    
    Args:
        load_profile: Serie de carga
        pv_scenarios: DataFrame de escenarios PV
        system_cfg: Configuración del sistema
        soc_initial: SoC inicial
        current_hour: Hora actual
        horizon_hours: Horizonte de predicción
    
    Raises:
        ValueError: Si algún input es inválido
    """
    # Validar load_profile
    if load_profile.isna().any():
        raise ValueError("load_profile contiene NaN")
    if np.isinf(load_profile).any():
        raise ValueError("load_profile contiene valores infinitos")
    if (load_profile < 0).any():
        raise ValueError("load_profile contiene valores negativos")
    
    # Validar pv_scenarios
    if pv_scenarios.isna().any().any():
        raise ValueError("pv_scenarios contiene NaN")
    if np.isinf(pv_scenarios.values).any():
        raise ValueError("pv_scenarios contiene valores infinitos")
    if (pv_scenarios < 0).any().any():
        raise ValueError("pv_scenarios contiene valores negativos")
    
    # Validar tamaños
    if len(load_profile) < current_hour + horizon_hours:
        raise ValueError(
            f"load_profile debe tener al menos {current_hour + horizon_hours} valores, "
            f"tiene {len(load_profile)}"
        )
    
    if pv_scenarios.shape[0] != horizon_hours:
        raise ValueError(
            f"pv_scenarios debe tener {horizon_hours} filas (horizonte), "
            f"tiene {pv_scenarios.shape[0]}"
        )
    
    # Validar soc_initial
    bess_capacity_kwh = system_cfg['battery']['capacity_kwh']
    bess_soc_min = system_cfg['battery']['soc_min']
    bess_soc_max = system_cfg['battery']['soc_max']
    
    soc_min_kwh = bess_soc_min * bess_capacity_kwh
    soc_max_kwh = bess_soc_max * bess_capacity_kwh
    
    if soc_initial < soc_min_kwh or soc_initial > soc_max_kwh:
        raise ValueError(
            f"soc_initial ({soc_initial}) debe estar en [{soc_min_kwh}, {soc_max_kwh}]"
        )
    
    # Validar parámetros del sistema
    if bess_capacity_kwh <= 0:
        raise ValueError("bess_capacity_kwh debe ser > 0")
    if bess_soc_min >= bess_soc_max:
        raise ValueError("bess_soc_min debe ser < bess_soc_max")
    if system_cfg['battery']['charge_power_kw'] <= 0:
        raise ValueError("charge_power_kw debe ser > 0")
    if system_cfg['battery']['discharge_power_kw'] <= 0:
        raise ValueError("discharge_power_kw debe ser > 0")
    
    # Validar horizonte
    if horizon_hours <= 0:
        raise ValueError("horizon_hours debe ser > 0")
    if current_hour < 0 or current_hour >= 24:
        raise ValueError("current_hour debe estar en [0, 23]")


def run_mpc_for_archetype(
    archetype_name: str,
    load_profile: pd.Series,
    pv_scenarios: pd.DataFrame,
    system_cfg: Dict,
    soc_initial: float,
    current_hour: int = 0,
    horizon_hours: int = 24,
    scenario_weights: Optional[np.ndarray] = None,
    lp_reference: Optional[pd.DataFrame] = None,
    alpha_tracking: float = 0.05
) -> pd.DataFrame:
    """
    Resuelve el MPC multiescenario para un arquetipo.
    
    Args:
        archetype_name: Nombre del arquetipo (para logging)
        load_profile: Serie de 24 valores de demanda (kW)
        pv_scenarios: DataFrame de escenarios PV (horizon_hours × num_scenarios)
        system_cfg: Diccionario con parámetros del sistema
        soc_initial: SoC inicial medido (kWh)
        current_hour: Hora actual (0-23)
        horizon_hours: Horizonte de predicción (horas)
        scenario_weights: Pesos de escenarios (opcional, uniforme si None)
        lp_reference: DataFrame con despacho LP para tracking (opcional)
        alpha_tracking: Peso de penalización de tracking al LP
    
    Returns:
        DataFrame con columnas:
            hour, load_kw, pv_expected_kw,
            p_ch_kw, p_dis_kw, ens_kw, curt_kw,
            soc_kwh
    """
    H = horizon_hours
    N = pv_scenarios.shape[1]  # Número de escenarios
    
    # Validar inputs
    validate_inputs_mpc(
        load_profile, pv_scenarios, system_cfg,
        soc_initial, current_hour, H
    )
    
    # Extraer carga para el horizonte
    load_horizon = load_profile.iloc[current_hour:current_hour + H].values
    
    # Extraer parámetros del sistema
    bess_capacity_kwh = system_cfg['battery']['capacity_kwh']
    bess_soc_min = system_cfg['battery']['soc_min']
    bess_soc_max = system_cfg['battery']['soc_max']
    bess_charge_power_kw = system_cfg['battery']['charge_power_kw']
    bess_discharge_power_kw = system_cfg['battery']['discharge_power_kw']
    bess_eff_charge = system_cfg['battery']['eff_charge']
    bess_eff_discharge = system_cfg['battery']['eff_discharge']
    
    # Calcular límites de SOC en kWh
    soc_min_kwh = bess_soc_min * bess_capacity_kwh
    soc_max_kwh = bess_soc_max * bess_capacity_kwh
    
    # Convertir escenarios a array
    P_scenarios = pv_scenarios.values  # H × N
    
    # Pesos de escenarios (uniforme si no se proporciona)
    if scenario_weights is None:
        w = np.ones(N) / N
    else:
        w = scenario_weights / scenario_weights.sum()  # Normalizar
    
    # Costos
    C_ens = 100.0
    C_curt = 1.0
    C_cycle = 0.1
    
    # Variables de decisión:
    # Here-and-now:
    #   p_ch[t] para t = 0..H-1           (H variables)
    #   p_dis[t] para t = 0..H-1          (H variables)
    #   soc[t] para t = 0..H              (H+1 variables)
    # Wait-and-see (por escenario):
    #   ens[t,ω] para cada t y ω          (H*N variables)
    #   curt[t,ω] para cada t y ω         (H*N variables)
    # Tracking (linealizado con desviaciones):
    #   d_ch_pos[t], d_ch_neg[t]          (2*H variables, si hay LP reference)
    #   d_dis_pos[t], d_dis_neg[t]        (2*H variables, si hay LP reference)
    
    use_tracking = lp_reference is not None
    
    if use_tracking:
        n_vars_hn = 3*H + 1 + 4*H  # Here-and-now + tracking
        n_vars_ws = 2*H*N           # Wait-and-see
    else:
        n_vars_hn = 3*H + 1        # Here-and-now
        n_vars_ws = 2*H*N           # Wait-and-see
    
    n_vars = n_vars_hn + n_vars_ws
    
    # Índices de variables:
    # 0..H-1: p_ch[0..H-1]
    # H..2*H-1: p_dis[0..H-1]
    # 2*H..3*H: soc[0..H]
    # Tracking (si aplica):
    #   3*H+1..4*H: d_ch_pos[0..H-1]
    #   4*H+1..5*H: d_ch_neg[0..H-1]
    #   5*H+1..6*H: d_dis_pos[0..H-1]
    #   6*H+1..7*H: d_dis_neg[0..H-1]
    # Wait-and-see:
    #   idx_ens = n_vars_hn
    #   idx_curt = n_vars_hn + H*N
    
    # Calcular índices de variables wait-and-see (una sola vez)
    if use_tracking:
        idx_ens_start = 3*H + 1 + 4*H  # Después de here-and-now + tracking
    else:
        idx_ens_start = 3*H + 1  # Después de here-and-now
    
    idx_curt_start = idx_ens_start + H*N
    
    # Función objetivo
    c = np.zeros(n_vars)
    
    # Coeficientes para ens (esperanza ponderada)
    for t in range(H):
        for omega in range(N):
            idx_ens = idx_ens_start + t * N + omega
            c[idx_ens] = w[omega] * C_ens
    
    # Coeficientes para curt (esperanza ponderada)
    for t in range(H):
        for omega in range(N):
            idx_curt = idx_curt_start + t * N + omega
            c[idx_curt] = w[omega] * C_curt
    
    # Coeficientes para ciclos BESS
    c[0:H] = C_cycle  # p_ch
    c[H:2*H] = C_cycle  # p_dis
    
    # Coeficientes para tracking (si aplica)
    if use_tracking:
        idx_tracking_start = 3*H + 1
        # d_ch_pos, d_ch_neg, d_dis_pos, d_dis_neg
        c[idx_tracking_start:idx_tracking_start + 4*H] = alpha_tracking
    
    # Construir restricciones
    # Restricciones replicadas por escenario
    A_eq_list = []
    b_eq_list = []
    A_ub_list = []
    b_ub_list = []
    
    dt = 1.0
    eta_ch = bess_eff_charge
    eta_dis = bess_eff_discharge
    
    # Para cada escenario ω
    for omega in range(N):
        P_omega = P_scenarios[:, omega]  # PV para escenario ω
        
        # Restricciones de igualdad para escenario ω
        # 1. Balance de potencia para cada hora t
        A_eq_balance = np.zeros((H, n_vars))
        b_eq_balance = np.zeros(H)
        
        for t in range(H):
            # p_dis[t]
            A_eq_balance[t, H + t] = 1.0
            # ens[t,ω]
            idx_ens = idx_ens_start + t * N + omega
            A_eq_balance[t, idx_ens] = 1.0
            # p_ch[t]
            A_eq_balance[t, t] = -1.0
            # curt[t,ω]
            idx_curt = idx_curt_start + t * N + omega
            A_eq_balance[t, idx_curt] = -1.0
            # Término independiente
            b_eq_balance[t] = load_horizon[t] - P_omega[t]
        
        A_eq_list.append(A_eq_balance)
        b_eq_list.append(b_eq_balance)
        
        # 2. Restricciones de desigualdad para escenario ω
        A_ub_omega = np.zeros((2*H, n_vars))
        b_ub_omega = np.zeros(2*H)
        
        for t in range(H):
            # ens[t,ω] <= load_horizon[t]
            idx_ens = idx_ens_start + t * N + omega
            A_ub_omega[t, idx_ens] = 1.0
            b_ub_omega[t] = load_horizon[t]
            
            # curt[t,ω] <= P_omega[t]
            idx_curt = idx_curt_start + t * N + omega
            A_ub_omega[H + t, idx_curt] = 1.0
            b_ub_omega[H + t] = max(P_omega[t], 0.0)
        
        A_ub_list.append(A_ub_omega)
        b_ub_list.append(b_ub_omega)
    
    # Combinar restricciones por escenario
    A_eq_scenarios = np.vstack(A_eq_list)
    b_eq_scenarios = np.hstack(b_eq_list)
    A_ub_scenarios = np.vstack(A_ub_list)
    b_ub_scenarios = np.hstack(b_ub_list)
    
    # Restricciones comunes (no dependen del escenario)
    
    # 1. Dinámica del SOC
    A_eq_soc = np.zeros((H, n_vars))
    b_eq_soc = np.zeros(H)
    
    for t in range(H):
        # soc[t+1]
        A_eq_soc[t, 2*H + t + 1] = 1.0
        # soc[t]
        A_eq_soc[t, 2*H + t] = -1.0
        # p_ch[t]
        A_eq_soc[t, t] = -eta_ch * dt
        # p_dis[t]
        A_eq_soc[t, H + t] = (1.0 / eta_dis) * dt
    
    # 2. Condición inicial SOC
    A_eq_init = np.zeros((1, n_vars))
    A_eq_init[0, 2*H] = 1.0  # soc[0]
    b_eq_init = np.array([soc_initial])
    
    # 3. Límites de SOC
    A_ub_soc = np.zeros((2*(H+1), n_vars))
    b_ub_soc = np.zeros(2*(H+1))
    
    for t in range(H+1):
        # soc[t] >= soc_min
        A_ub_soc[t, 2*H + t] = -1.0
        b_ub_soc[t] = -soc_min_kwh
        # soc[t] <= soc_max
        A_ub_soc[H+1 + t, 2*H + t] = 1.0
        b_ub_soc[H+1 + t] = soc_max_kwh
    
    # 4. Límites de potencia BESS
    A_ub_power = np.zeros((2*H, n_vars))
    b_ub_power = np.zeros(2*H)
    
    for t in range(H):
        # p_ch[t] <= P_ch_max
        A_ub_power[t, t] = 1.0
        b_ub_power[t] = bess_charge_power_kw
        # p_dis[t] <= P_dis_max
        A_ub_power[H + t, H + t] = 1.0
        b_ub_power[H + t] = bess_discharge_power_kw
    
    # 5. Restricciones de tracking (linealización de penalización cuadrática)
    if use_tracking:
        # Extraer referencia LP para el horizonte
        lp_ref_horizon = lp_reference.iloc[current_hour:current_hour + H].copy()
        p_ch_lp = lp_ref_horizon['p_ch_kw'].values
        p_dis_lp = lp_ref_horizon['p_dis_kw'].values
        
        # p_ch[t] - p_ch_LP[t] = d_ch_pos[t] - d_ch_neg[t]
        # p_dis[t] - p_dis_LP[t] = d_dis_pos[t] - d_dis_neg[t]
        A_eq_tracking = np.zeros((2*H, n_vars))
        b_eq_tracking = np.zeros(2*H)
        
        idx_tracking = 3*H + 1
        
        for t in range(H):
            # Para p_ch: p_ch[t] - d_ch_pos[t] + d_ch_neg[t] = p_ch_LP[t]
            A_eq_tracking[t, t] = 1.0  # p_ch[t]
            A_eq_tracking[t, idx_tracking + t] = -1.0  # -d_ch_pos[t]
            A_eq_tracking[t, idx_tracking + H + t] = 1.0  # +d_ch_neg[t]
            b_eq_tracking[t] = p_ch_lp[t]
            
            # Para p_dis: p_dis[t] - d_dis_pos[t] + d_dis_neg[t] = p_dis_LP[t]
            A_eq_tracking[H + t, H + t] = 1.0  # p_dis[t]
            A_eq_tracking[H + t, idx_tracking + 2*H + t] = -1.0  # -d_dis_pos[t]
            A_eq_tracking[H + t, idx_tracking + 3*H + t] = 1.0  # +d_dis_neg[t]
            b_eq_tracking[H + t] = p_dis_lp[t]
        
        # Combinar todas las restricciones de igualdad
        A_eq_full = np.vstack([
            A_eq_soc,
            A_eq_init,
            A_eq_tracking,
            A_eq_scenarios
        ])
        b_eq_full = np.hstack([
            b_eq_soc,
            b_eq_init,
            b_eq_tracking,
            b_eq_scenarios
        ])
    else:
        # Combinar todas las restricciones de igualdad (sin tracking)
        A_eq_full = np.vstack([
            A_eq_soc,
            A_eq_init,
            A_eq_scenarios
        ])
        b_eq_full = np.hstack([
            b_eq_soc,
            b_eq_init,
            b_eq_scenarios
        ])
    
    # Combinar todas las restricciones de desigualdad
    A_ub_full = np.vstack([
        A_ub_soc,
        A_ub_power,
        A_ub_scenarios
    ])
    b_ub_full = np.hstack([
        b_ub_soc,
        b_ub_power,
        b_ub_scenarios
    ])
    
    # Restricción suave para SOC final
    A_ub_soc_final = np.zeros((1, n_vars))
    A_ub_soc_final[0, 3*H] = -1.0  # -soc[H] <= -soc_initial * 0.5
    b_ub_soc_final = np.array([-soc_initial * 0.5])
    
    A_ub_full = np.vstack([A_ub_full, A_ub_soc_final])
    b_ub_full = np.hstack([b_ub_full, b_ub_soc_final])
    
    # Límites inferiores
    bounds = [(0, None) for _ in range(n_vars)]
    
    # Resolver usando solver estocástico
    result = solve_stochastic_lp(
        c=c,
        A_eq=A_eq_full,
        b_eq=b_eq_full,
        A_ub=A_ub_full,
        b_ub=b_ub_full,
        bounds=bounds
    )
    
    if not result['success']:
        raise ValueError(f"MPC no convergió para {archetype_name}: {result.get('message', 'Unknown error')}")
    
    x = result['x']
    
    # Extraer variables
    p_ch = x[0:H]
    p_dis = x[H:2*H]
    soc = x[2*H:3*H+1]
    
    # Calcular esperanza de ens y curt sobre escenarios
    ens_expected = np.zeros(H)
    curt_expected = np.zeros(H)
    
    for t in range(H):
        ens_scenarios = []
        curt_scenarios = []
        for omega in range(N):
            idx_ens = idx_ens_start + t * N + omega
            idx_curt = idx_curt_start + t * N + omega
            ens_scenarios.append(w[omega] * x[idx_ens])
            curt_scenarios.append(w[omega] * x[idx_curt])
        ens_expected[t] = sum(ens_scenarios)
        curt_expected[t] = sum(curt_scenarios)
    
    # PV esperado (promedio de escenarios)
    pv_expected = np.mean(P_scenarios, axis=1)
    
    # Construir DataFrame de resultados
    df_result = pd.DataFrame({
        'hour': range(current_hour, current_hour + H),
        'load_kw': load_horizon,
        'pv_expected_kw': pv_expected,
        'p_ch_kw': p_ch,
        'p_dis_kw': p_dis,
        'ens_kw': ens_expected,
        'curt_kw': curt_expected,
        'soc_kwh': soc[:-1]  # SOC al inicio de cada hora
    })
    
    return df_result

