"""
Solver para problemas de optimización estocástica (LP multiescenario).
"""
import numpy as np
from scipy.optimize import linprog
import warnings
warnings.filterwarnings('ignore')


def solve_stochastic_lp(
    c: np.ndarray,
    A_eq: np.ndarray,
    b_eq: np.ndarray,
    A_ub: np.ndarray,
    b_ub: np.ndarray,
    bounds: list
) -> dict:
    """
    Resuelve un problema LP estocástico usando scipy.optimize.linprog.
    
    Esta función es un wrapper alrededor de linprog que construye el problema
    multiescenario completo antes de resolverlo.
    
    Args:
        c: Vector de costos (función objetivo)
        A_eq: Matriz de restricciones de igualdad
        b_eq: Vector de términos independientes (igualdad)
        A_ub: Matriz de restricciones de desigualdad
        b_ub: Vector de términos independientes (desigualdad)
        bounds: Límites de variables
    
    Returns:
        Dict con:
            'success': bool
            'x': array con solución óptima
            'message': str (mensaje del solver)
            'fun': float (valor de la función objetivo)
    """
    try:
        result = linprog(
            c=c,
            A_ub=A_ub,
            b_ub=b_ub,
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=bounds,
            method='highs',
            options={'disp': False}
        )
        
        return {
            'success': result.success,
            'x': result.x if result.success else None,
            'message': result.message,
            'fun': result.fun if result.success else None
        }
    
    except Exception as e:
        return {
            'success': False,
            'x': None,
            'message': str(e),
            'fun': None
        }

