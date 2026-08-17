"""
Selección de los 24 días representativos para el experimento multi-sitio EMS V4.

Criterios de selección:
  - Clear  (clear)  : menor desviación estándar horaria de GHI (días más estables)
  - Partial (partial): integral diaria más cercana a la mediana del grupo partial
  - Cloudy  (cloudy) : menor integral diaria total (días más desafiantes)

Restricciones:
  - Separación mínima de 7 días entre días seleccionados del mismo grupo
  - Balanceo trimestral por trimestre calendario (Q1, Q2, Q3, Q4) – soft constraint
  - Si el balanceo no puede aplicarse, se respeta el criterio principal y se documenta

Diseño:
  - Bogotá  (lat=4.638633,  lon=-74.085440) : 5 clear + 5 partial + 5 cloudy = 15 días
  - Guajira (lat=11.514112, lon=-72.866626) : 3 clear + 3 partial + 3 cloudy =  9 días
  Total: 24 días

Uso:
    python experiments/select_days.py
"""

import pandas as pd
import numpy as np
from pathlib import Path

# ---------------------------------------------------------------------------
# Rutas
# ---------------------------------------------------------------------------
ROOT = Path(__file__).parent.parent
EXP  = Path(__file__).parent

BOGOTA_PARQUET  = EXP / "bogota"  / "year_labeled_bogota.parquet"
GUAJIRA_PARQUET = EXP / "guajira" / "year_labeled_guajira.parquet"
OUTPUT_CSV      = EXP / "selected_days.csv"

# ---------------------------------------------------------------------------
# Parámetros de diseño
# ---------------------------------------------------------------------------
TARGETS = {
    "bogota":  {"clear": 5, "partial": 5, "cloudy": 5},
    "guajira": {"clear": 3, "partial": 3, "cloudy": 3},
}

MIN_GAP_DAYS  = 7   # mínimo 7 días entre días del mismo grupo
YEAR          = 2024

# ---------------------------------------------------------------------------
# Función de selección con balanceo trimestral (soft constraint)
# ---------------------------------------------------------------------------
def select_days(df_labeled: pd.DataFrame, label: str, n: int,
                metric_col: str, ascending: bool = True,
                min_gap: int = MIN_GAP_DAYS) -> tuple[list, dict]:
    """
    Selecciona n días de la categoría 'label' minimizando metric_col
    con restricción de separación mínima y balanceo trimestral best-effort.

    Returns
    -------
    selected_dates : list[pd.Timestamp]
        Fechas seleccionadas, ordenadas cronológicamente.
    notes : dict
        Observaciones sobre balanceo y empates.
    """
    notes = {}

    # Filtrar categoría y solo año de interés
    pool = df_labeled[
        (df_labeled["label"] == label) &
        (df_labeled.index.year == YEAR)
    ].copy()

    if len(pool) < n:
        raise ValueError(
            f"Solo hay {len(pool)} días de '{label}' en {YEAR}, se necesitan {n}."
        )

    pool = pool.sort_values(metric_col, ascending=ascending)
    pool["quarter"] = pool.index.quarter

    # --- Fase 1: Selección greedy por métrica con gap mínimo ---
    selected: list[pd.Timestamp] = []
    for idx in pool.index:
        gap_ok = all(abs((idx - s).days) >= min_gap for s in selected)
        if gap_ok:
            selected.append(idx)
        if len(selected) == n:
            break

    if len(selected) < n:
        notes["aviso"] = (
            f"Solo se pudo seleccionar {len(selected)}/{n} días cumpliendo "
            f"el gap de {min_gap} días."
        )
        return sorted(selected), notes

    # --- Fase 2: Intentar mejorar balance trimestral (soft) ---
    quarters_selected = [d.quarter for d in selected]
    q_count = {q: quarters_selected.count(q) for q in range(1, 5)}
    missing_qs = {q for q, c in q_count.items() if c == 0}
    over_q = max(q_count, key=q_count.get)

    if missing_qs and q_count[over_q] >= 3:
        # Buscar el peor día del trimestre sobrerepresentado
        over_days = [s for s in selected if s.quarter == over_q]
        # "Peor" = mayor métrica si ascending, menor si descending
        worst_day = max(over_days, key=lambda d: pool.loc[d, metric_col]
                        if ascending else -pool.loc[d, metric_col])

        for mq in sorted(missing_qs):
            mq_pool = pool[pool["quarter"] == mq]
            for idx in mq_pool.index:
                if idx in selected:
                    continue
                # Verificar gap con todos los seleccionados excepto worst_day
                others = [s for s in selected if s != worst_day]
                gap_ok = all(abs((idx - s).days) >= min_gap for s in others)
                if gap_ok:
                    selected.remove(worst_day)
                    selected.append(idx)
                    notes["swap_trimestral"] = (
                        f"Swap: {worst_day.date()} (Q{over_q}) "
                        f"→ {idx.date()} (Q{mq})"
                    )
                    break
            if "swap_trimestral" in notes:
                break

    # --- Reporte de balance ---
    quarters_final = [d.quarter for d in selected]
    q_final = {q: quarters_final.count(q) for q in range(1, 5)}
    missing_final = {q for q, c in q_final.items() if c == 0}
    if missing_final:
        notes["trimestres_sin_repr"] = list(missing_final)

    return sorted(selected), notes


# ---------------------------------------------------------------------------
# Construcción de la fila del CSV para un día seleccionado
# ---------------------------------------------------------------------------
def build_row(site: str, category: str, index: int,
              date: pd.Timestamp, stats_row: pd.Series, n_total: int) -> dict:
    """Construye una fila del selected_days.csv."""
    quarter = date.quarter
    folder  = f"{category}_{index:02d}_{date.date()}"
    return {
        "site":        site,
        "category":    category,
        "index":       index,
        "date":        str(date.date()),
        "ghi_total":   round(stats_row["daily_integral"], 4),
        "ghi_max":     round(stats_row["max_ghi"], 4),
        "ghi_std":     round(stats_row["std_ghi"], 4),
        "quarter":     f"Q{quarter}",
        "folder_name": folder,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("=" * 65)
    print("  SELECCIÓN DE DÍAS PARA EXPERIMENTO MULTI-SITIO — EMS V4")
    print("=" * 65)

    # Cargar parquets etiquetados
    bog = pd.read_parquet(BOGOTA_PARQUET)
    gua = pd.read_parquet(GUAJIRA_PARQUET)

    sites = {
        "bogota":  bog,
        "guajira": gua,
    }

    all_rows = []
    all_notes = {}

    for site_name, df_labeled in sites.items():
        print(f"\n{'-'*65}")
        print(f"  SITIO: {site_name.upper()}")
        print(f"{'-'*65}")

        label_counts = (
            df_labeled[df_labeled.index.year == YEAR]["label"]
            .value_counts().to_dict()
        )
        print(f"  Disponibles: clear={label_counts.get('clear',0)}, "
              f"partial={label_counts.get('partial',0)}, "
              f"cloudy={label_counts.get('cloudy',0)}")

        targets = TARGETS[site_name]
        site_notes = {}

        # ── Clear ──────────────────────────────────────────────────────────
        n_clear = targets["clear"]
        clear_days, notes_c = select_days(
            df_labeled, label="clear", n=n_clear,
            metric_col="std_ghi", ascending=True
        )
        site_notes["clear"] = notes_c

        print(f"\n  Clear seleccionados ({n_clear}):")
        for i, d in enumerate(clear_days, 1):
            row = df_labeled.loc[d]
            print(f"    {i}. {d.date()}  "
                  f"integral={row['daily_integral']:.2f} kWh/m²  "
                  f"max={row['max_ghi']:.0f} W/m²  "
                  f"std={row['std_ghi']:.1f}  Q{d.quarter}")
            all_rows.append(build_row(site_name, "clear", i, d, row, n_clear))

        # ── Partial ────────────────────────────────────────────────────────
        n_partial = targets["partial"]
        pool_partial = df_labeled[
            (df_labeled["label"] == "partial") &
            (df_labeled.index.year == YEAR)
        ]
        median_integral = pool_partial["daily_integral"].median()
        df_labeled_partial = df_labeled.copy()
        df_labeled_partial["_abs_dev"] = (
            df_labeled_partial["daily_integral"] - median_integral
        ).abs()

        partial_days, notes_p = select_days(
            df_labeled_partial, label="partial", n=n_partial,
            metric_col="_abs_dev", ascending=True
        )
        site_notes["partial"] = notes_p

        print(f"\n  Partial seleccionados ({n_partial})  "
              f"[mediana integral grupo = {median_integral:.2f} kWh/m²]:")
        for i, d in enumerate(partial_days, 1):
            row = df_labeled.loc[d]
            print(f"    {i}. {d.date()}  "
                  f"integral={row['daily_integral']:.2f} kWh/m²  "
                  f"max={row['max_ghi']:.0f} W/m²  "
                  f"std={row['std_ghi']:.1f}  Q{d.quarter}")
            all_rows.append(build_row(site_name, "partial", i, d, row, n_partial))

        # ── Cloudy ─────────────────────────────────────────────────────────
        n_cloudy = targets["cloudy"]
        cloudy_days, notes_cl = select_days(
            df_labeled, label="cloudy", n=n_cloudy,
            metric_col="daily_integral", ascending=True
        )
        site_notes["cloudy"] = notes_cl

        print(f"\n  Cloudy seleccionados ({n_cloudy}):")
        for i, d in enumerate(cloudy_days, 1):
            row = df_labeled.loc[d]
            print(f"    {i}. {d.date()}  "
                  f"integral={row['daily_integral']:.2f} kWh/m²  "
                  f"max={row['max_ghi']:.0f} W/m²  "
                  f"std={row['std_ghi']:.1f}  Q{d.quarter}")
            all_rows.append(build_row(site_name, "cloudy", i, d, row, n_cloudy))

        all_notes[site_name] = site_notes

    # ── Guardar CSV ────────────────────────────────────────────────────────
    df_out = pd.DataFrame(all_rows)
    df_out.to_csv(OUTPUT_CSV, index=False)

    print(f"\n{'='*65}")
    print(f"  CSV guardado: {OUTPUT_CSV}")
    print(f"  Total filas:  {len(df_out)} (esperado: 24)")
    print(f"{'='*65}")

    # ── Resumen trimestral ──────────────────────────────────────────────────
    print("\n  Distribución por trimestre:")
    for site in ["bogota", "guajira"]:
        site_df = df_out[df_out["site"] == site]
        for cat in ["clear", "partial", "cloudy"]:
            cat_df = site_df[site_df["category"] == cat]
            q_counts = cat_df["quarter"].value_counts().sort_index().to_dict()
            print(f"    {site:<10} {cat:<8}: {q_counts}")

    # ── Notas ──────────────────────────────────────────────────────────────
    print("\n  Notas de selección:")
    for site, cats in all_notes.items():
        for cat, notes in cats.items():
            if notes:
                print(f"    [{site}/{cat}]: {notes}")

    return df_out


if __name__ == "__main__":
    main()
