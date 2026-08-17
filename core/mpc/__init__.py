"""
Módulo MPC (Model Predictive Control) multiescenario para EMS.
"""
from core.mpc.scenario_generator import generate_pv_scenarios
from core.mpc.model import run_mpc_for_archetype, validate_inputs_mpc
from core.mpc.solver import solve_stochastic_lp
from core.mpc.eval import compute_mpc_kpis, plot_comparison, plot_mpc_dispatch, plot_kpi_bar_comparison

__all__ = [
    'generate_pv_scenarios',
    'run_mpc_for_archetype',
    'validate_inputs_mpc',
    'solve_stochastic_lp',
    'compute_mpc_kpis',
    'plot_comparison',
    'plot_mpc_dispatch',
    'plot_kpi_bar_comparison',
]

