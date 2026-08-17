"""
Runner para graficar los arquetipos de carga.
"""
import pandas as pd
import matplotlib.pyplot as plt
import os
from pathlib import Path

# Rutas
ROOT = Path(__file__).parent.parent
ARCHETYPES_DIR = ROOT / "data" / "archetypes"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# Archivos de arquetipos
ARCHETYPE_FILES = [
    "residencial.csv",
    "rural.csv",
    "mixto_urbano.csv",
    "institucional_diurno.csv",
    "institucional_critico.csv"
]

def load_archetype(filename):
    """Carga un arquetipo desde CSV."""
    filepath = ARCHETYPES_DIR / filename
    df = pd.read_csv(filepath)
    return df

def plot_archetypes():
    """Grafica todos los arquetipos y guarda el resultado."""
    # Crear directorio para gráficas individuales
    archetypes_figures_dir = RESULTS_DIR / "figures" / "archetypes"
    archetypes_figures_dir.mkdir(parents=True, exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    
    for i, filename in enumerate(ARCHETYPE_FILES):
        df = load_archetype(filename)
        name = filename.replace('.csv', '').replace('_', ' ').title()
        name_simple = filename.replace('.csv', '')  # Para nombre de archivo
        
        # Generar horas automáticamente (0-23)
        hours = range(len(df))
        
        # Gráfica conjunta
        ax.plot(hours, df['load_kw'], 
                marker='o', label=name, linewidth=2, 
                markersize=6, color=colors[i])
        
        # Calcular y mostrar estadísticas
        max_val = df['load_kw'].max()
        avg_val = df['load_kw'].mean()
        print(f"{name}:")
        print(f"  Máximo: {max_val:.2f} kW")
        print(f"  Promedio: {avg_val:.2f} kW")
        print()
        
        # Gráfica individual
        fig_individual, ax_individual = plt.subplots(figsize=(10, 6))
        ax_individual.plot(hours, df['load_kw'], 
                          marker='o', linewidth=2, 
                          markersize=8, color=colors[i])
        ax_individual.fill_between(hours, 0, df['load_kw'], alpha=0.3, color=colors[i])
        ax_individual.set_xlabel('Hora del día', fontsize=12)
        ax_individual.set_ylabel('Carga (kW)', fontsize=12)
        ax_individual.set_title(name, fontsize=14, fontweight='bold')
        ax_individual.set_xlim(-0.5, 23.5)
        ax_individual.set_xticks(range(0, 24, 2))
        ax_individual.grid(True, alpha=0.3, linestyle='--')
        
        # Agregar estadísticas en el gráfico
        textstr = f'Máximo: {max_val:.2f} kW\nPromedio: {avg_val:.2f} kW'
        ax_individual.text(0.02, 0.98, textstr, transform=ax_individual.transAxes, 
                          fontsize=10, verticalalignment='top',
                          bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        
        # Guardar figura individual
        individual_path = archetypes_figures_dir / f"{name_simple}.png"
        plt.savefig(individual_path, dpi=300, bbox_inches='tight')
        plt.close(fig_individual)
        print(f"  Gráfico individual guardado: {individual_path}")
    
    # Finalizar gráfica conjunta
    ax.set_xlabel('Hora del día', fontsize=12)
    ax.set_ylabel('Carga (kW)', fontsize=12)
    ax.set_title('Perfiles de Carga - Arquetipos', fontsize=14, fontweight='bold')
    ax.set_xlim(-0.5, 23.5)
    ax.set_xticks(range(0, 24, 2))
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.legend(loc='best', fontsize=10)
    
    plt.tight_layout()
    
    # Guardar figura conjunta
    output_path = RESULTS_DIR / "archetypes.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\nGráfico conjunto guardado en: {output_path}")
    
    plt.close()

if __name__ == "__main__":
    print("Generando gráfico de arquetipos...\n")
    plot_archetypes()
    print("¡Completado!")

