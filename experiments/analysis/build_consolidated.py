"""
build_consolidated.py
======================
Consolida los resultados de las 24 corridas (15 Bogotá + 9 Guajira) × 5 arquetipos
en un único DataFrame de 120 filas.

Salidas:
    experiments/analysis/consolidated_results.csv
    experiments/analysis/consolidated_results.parquet
    experiments/analysis/consolidation_report.txt

Uso:
    python experiments/analysis/build_consolidated.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = ROOT / "experiments"
ANALYSIS_DIR = EXP_DIR / "analysis"
ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

ARQUETIPOS = [
    "residencial",
    "rural",
    "mixto_urbano",
    "institucional_diurno",
    "institucional_critico",
]

SITES = ["bogota", "guajira"]


def _read_kpi_csv(path: Path) -> dict[str, float]:
    """Lee un CSV metric,value y devuelve dict."""
    df = pd.read_csv(path)
    return {row["metric"]: float(row["value"]) for _, row in df.iterrows()}


def _safe_pct(num: float, den: float) -> float:
    if den is None or pd.isna(den) or abs(den) < 1e-9:
        return np.nan
    return (num / den) * 100.0


def _load_dispatch(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    return pd.read_csv(path)


def build_row(site: str, folder_name: str, arquetipo: str, selected_meta: dict) -> dict:
    folder = EXP_DIR / site / folder_name
    label_meta = json.loads((folder / "data" / "label_meta.json").read_text(encoding="utf-8"))
    metrics_da = json.loads(
        (folder / "results" / "forecast" / "metrics_dayahead.json").read_text(encoding="utf-8")
    )
    metrics_id = json.loads(
        (folder / "results" / "forecast" / "metrics_intraday.json").read_text(encoding="utf-8")
    )
    best_model = metrics_da["best_model"]
    bt_best = metrics_da["backtest_metrics"][best_model]
    test_op = metrics_da.get("test_metrics_operational", metrics_da["test_metrics"][best_model])

    kpis_lp = _read_kpi_csv(folder / "data" / "lp" / f"kpis_lp_{arquetipo}.csv")
    kpis_mpc = _read_kpi_csv(folder / "data" / "mpc" / f"kpis_mpc_{arquetipo}.csv")

    disp_lp = _load_dispatch(folder / "data" / "lp" / f"lp_dispatch_{arquetipo}.csv")
    disp_mpc = _load_dispatch(folder / "data" / "mpc" / f"mpc_dispatch_{arquetipo}.csv")

    # Demanda observada (a partir de despacho LP, que tiene la carga real escalada)
    if disp_lp is not None:
        load_total = float(disp_lp["load_kw"].sum())  # kWh (paso 1h)
        load_peak = float(disp_lp["load_kw"].max())
        load_avg = float(disp_lp["load_kw"].mean())
    else:
        load_total = load_peak = load_avg = np.nan

    # KPIs LP
    ens_lp = kpis_lp.get("ENS_kWh", np.nan)
    curt_lp = kpis_lp.get("Curtail_kWh", np.nan)
    util_lp = kpis_lp.get("Util_BESS_kWh", np.nan)
    soc_min_lp = kpis_lp.get("SoC_min_kWh", np.nan)
    soc_max_lp = kpis_lp.get("SoC_max_kWh", np.nan)
    pv_scaled_kw = kpis_lp.get("pv_scaled_kw", np.nan)
    coverage_target = kpis_lp.get("coverage_ratio_target", np.nan)
    coverage_real = kpis_lp.get("coverage_ratio_real", np.nan)
    cap_active = bool(coverage_real > coverage_target + 1e-6) if not pd.isna(coverage_real) else False

    # SoC final LP no está en kpis_lp; lo derivo del despacho
    soc_final_lp = float(disp_lp["soc_kwh"].iloc[-1]) if disp_lp is not None else np.nan

    # KPIs MPC (incluye también la repetición de KPIs LP usados como referencia)
    ens_mpc = kpis_mpc.get("ENS_MPC_kWh", np.nan)
    curt_mpc = kpis_mpc.get("Curtail_MPC_kWh", np.nan)
    util_mpc = kpis_mpc.get("Util_BESS_MPC_kWh", np.nan)
    soc_min_mpc = kpis_mpc.get("SoC_min_MPC_kWh", np.nan)
    soc_max_mpc = kpis_mpc.get("SoC_max_MPC_kWh", np.nan)
    soc_final_mpc = kpis_mpc.get("SoC_final_MPC_kWh", np.nan)
    cost_mpc = kpis_mpc.get("Cost_MPC", np.nan)
    cost_lp = kpis_mpc.get("Cost_LP", np.nan)

    # Diferencias absolutas (MPC − LP)
    dens_abs = ens_mpc - ens_lp
    dcurt_abs = curt_mpc - curt_lp
    dutil_abs = util_mpc - util_lp
    dcost_abs = cost_mpc - cost_lp

    # Diferencias relativas (% sobre LP, manejando denominador cero)
    dens_pct = _safe_pct(dens_abs, ens_lp)
    dcurt_pct = _safe_pct(dcurt_abs, curt_lp)
    dutil_pct = _safe_pct(dutil_abs, util_lp)
    dcost_pct = _safe_pct(dcost_abs, cost_lp)

    # Tracking LP↔MPC: distancia L2 promedio entre p_dis − p_ch
    if disp_lp is not None and disp_mpc is not None:
        net_lp = (disp_lp["p_dis_kw"] - disp_lp["p_ch_kw"]).values
        net_mpc = (disp_mpc["p_dis_kw"] - disp_mpc["p_ch_kw"]).values
        tracking_rmse = float(np.sqrt(np.mean((net_lp - net_mpc) ** 2)))
        tracking_mae = float(np.mean(np.abs(net_lp - net_mpc)))
    else:
        tracking_rmse = tracking_mae = np.nan

    return {
        # Identificación
        "site": site,
        "category_planned": selected_meta["category"],
        "category_observed": label_meta["label_test"],
        "date": label_meta["fecha_test"],
        "archetype": arquetipo,
        "quarter": selected_meta["quarter"],
        "folder_name": folder_name,
        # Climatología
        "ghi_total": selected_meta["ghi_total"],
        "ghi_max": selected_meta["ghi_max"],
        "ghi_std": selected_meta["ghi_std"],
        # Forecast
        "forecast_model_selected": best_model,
        "rmse_da_backtest": bt_best["rmse"],
        "mae_da_backtest": bt_best["mae"],
        "mape_da_backtest": bt_best["mape"],
        "rmse_da_test": test_op["rmse"],
        "mae_da_test": test_op["mae"],
        "mape_da_test": test_op["mape"],
        "rmse_id_test": metrics_id["rmse"],
        "mae_id_test": metrics_id["mae"],
        "mape_id_test": metrics_id["mape"],
        # Dimensionamiento
        "pv_scaled_kw": pv_scaled_kw,
        "coverage_target": coverage_target,
        "coverage_real": coverage_real,
        "cap_active": cap_active,
        # Demanda
        "load_total_kwh": load_total,
        "load_peak_kw": load_peak,
        "load_avg_kw": load_avg,
        # KPIs LP
        "ens_lp": ens_lp,
        "curt_lp": curt_lp,
        "util_bess_lp": util_lp,
        "cost_lp": cost_lp,
        "soc_min_lp": soc_min_lp,
        "soc_max_lp": soc_max_lp,
        "soc_final_lp": soc_final_lp,
        # KPIs MPC
        "ens_mpc": ens_mpc,
        "curt_mpc": curt_mpc,
        "util_bess_mpc": util_mpc,
        "cost_mpc": cost_mpc,
        "soc_min_mpc": soc_min_mpc,
        "soc_max_mpc": soc_max_mpc,
        "soc_final_mpc": soc_final_mpc,
        # Diferencias
        "dens_abs": dens_abs,
        "dcurt_abs": dcurt_abs,
        "dutil_abs": dutil_abs,
        "dcost_abs": dcost_abs,
        "dens_pct": dens_pct,
        "dcurt_pct": dcurt_pct,
        "dutil_pct": dutil_pct,
        "dcost_pct": dcost_pct,
        # Tracking
        "tracking_rmse_kw": tracking_rmse,
        "tracking_mae_kw": tracking_mae,
    }


def main() -> None:
    selected = pd.read_csv(EXP_DIR / "selected_days.csv")
    rows: list[dict] = []
    incidencias: list[str] = []

    for _, row in selected.iterrows():
        site = row["site"]
        folder_name = row["folder_name"]
        folder = EXP_DIR / site / folder_name

        # Verificación básica de la carpeta
        if not (folder / "_SUCCESS.flag").exists():
            incidencias.append(f"FALTA _SUCCESS.flag: {site}/{folder_name}")
            continue

        for arq in ARQUETIPOS:
            kpi_lp_path = folder / "data" / "lp" / f"kpis_lp_{arq}.csv"
            kpi_mpc_path = folder / "data" / "mpc" / f"kpis_mpc_{arq}.csv"
            if not kpi_lp_path.exists() or not kpi_mpc_path.exists():
                incidencias.append(f"FALTA KPI {arq}: {site}/{folder_name}")
                continue
            try:
                rows.append(build_row(site, folder_name, arq, row.to_dict()))
            except Exception as exc:  # noqa: BLE001
                incidencias.append(f"ERROR {site}/{folder_name}/{arq}: {exc}")

    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["site", "category_planned", "date", "archetype"]).reset_index(drop=True)

    out_csv = ANALYSIS_DIR / "consolidated_results.csv"
    out_pq = ANALYSIS_DIR / "consolidated_results.parquet"
    df.to_csv(out_csv, index=False)
    df.to_parquet(out_pq, index=False)

    # Reporte de consolidación
    lines = []
    lines.append("=" * 72)
    lines.append(" REPORTE DE CONSOLIDACIÓN ")
    lines.append("=" * 72)
    lines.append(f"Filas totales: {len(df)} (esperado 120)")
    lines.append(f"Días únicos: {df['folder_name'].nunique()} (esperado 24)")
    lines.append(f"Arquetipos únicos: {df['archetype'].nunique()} (esperado 5)")
    lines.append("")
    lines.append("Distribución por sitio × categoría_planeada:")
    lines.append(
        df.groupby(["site", "category_planned"])["folder_name"].nunique().to_string()
    )
    lines.append("")
    lines.append("Coincidencia categoría planeada vs observada:")
    coincidencia = (df["category_planned"] == df["category_observed"]).mean() * 100
    lines.append(f"  {coincidencia:.1f}% de filas con etiqueta coincidente")
    mismatch = df[df["category_planned"] != df["category_observed"]][
        ["site", "folder_name", "category_planned", "category_observed"]
    ].drop_duplicates()
    if not mismatch.empty:
        lines.append("  Días con discrepancia (planeado → observado):")
        lines.append(mismatch.to_string(index=False))
    lines.append("")
    lines.append("NaN por columna (solo las que tienen NaN):")
    nan_cnt = df.isna().sum()
    nan_cnt = nan_cnt[nan_cnt > 0]
    if nan_cnt.empty:
        lines.append("  (ninguna)")
    else:
        lines.append(nan_cnt.to_string())
    lines.append("")
    lines.append("Estadísticas descriptivas (KPIs principales):")
    desc_cols = [
        "ens_lp", "ens_mpc", "curt_lp", "curt_mpc",
        "util_bess_lp", "util_bess_mpc", "cost_lp", "cost_mpc",
        "rmse_da_test", "rmse_id_test",
    ]
    lines.append(df[desc_cols].describe().round(3).to_string())
    lines.append("")
    if incidencias:
        lines.append("Incidencias detectadas:")
        for x in incidencias:
            lines.append(f"  - {x}")
    else:
        lines.append("Sin incidencias.")

    rep_path = ANALYSIS_DIR / "consolidation_report.txt"
    rep_path.write_text("\n".join(lines), encoding="utf-8")

    print("\n".join(lines))
    print(f"\nGuardado: {out_csv}")
    print(f"Guardado: {out_pq}")
    print(f"Reporte:  {rep_path}")


if __name__ == "__main__":
    main()
