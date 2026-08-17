"""
Iteración: Descomposición del costo del aseguramiento (Fase C - addendum).

Toma consolidated_results.csv, descompone cost_lp y cost_mpc en sus 3 componentes
(ENS, curtailment, cycling) usando los pesos confirmados desde el código del EMS,
valida consistencia, agrega columnas, regenera la tabla por sitio×categoría y
produce la figura 13 con barras apiladas.

NO modifica nada fuera de experiments/analysis/.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Pesos confirmados desde core/lp/model.py:72-74 y core/mpc/model.py:163-165
C_ENS = 100.0
C_CURT = 1.0
C_CYCLE = 0.1

ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "consolidated_results.csv"
PARQUET_PATH = ROOT / "consolidated_results.parquet"
TABLES_DIR = ROOT / "tables"
FIGS_DIR = ROOT / "figures"
STATS_PATH = ROOT / "decomposition_stats.txt"


def main() -> None:
    df = pd.read_csv(CSV_PATH)
    n = len(df)
    assert n == 120, f"Se esperaban 120 filas, hay {n}"

    # === PASO 1: descomposición ===
    df["cost_ens_lp"] = C_ENS * df["ens_lp"]
    df["cost_curt_lp"] = C_CURT * df["curt_lp"]
    df["cost_cycle_lp"] = C_CYCLE * df["util_bess_lp"]

    df["cost_ens_mpc"] = C_ENS * df["ens_mpc"]
    df["cost_curt_mpc"] = C_CURT * df["curt_mpc"]
    df["cost_cycle_mpc"] = C_CYCLE * df["util_bess_mpc"]

    df["dcost_ens_abs"] = df["cost_ens_mpc"] - df["cost_ens_lp"]
    df["dcost_curt_abs"] = df["cost_curt_mpc"] - df["cost_curt_lp"]
    df["dcost_cycle_abs"] = df["cost_cycle_mpc"] - df["cost_cycle_lp"]

    # === Validación de consistencia ===
    sum_lp = df["cost_ens_lp"] + df["cost_curt_lp"] + df["cost_cycle_lp"]
    sum_mpc = df["cost_ens_mpc"] + df["cost_curt_mpc"] + df["cost_cycle_mpc"]
    diff_lp = (sum_lp - df["cost_lp"]).abs()
    diff_mpc = (sum_mpc - df["cost_mpc"]).abs()
    tol = 1e-3
    bad_lp = (diff_lp > tol).sum()
    bad_mpc = (diff_mpc > tol).sum()
    if bad_lp or bad_mpc:
        idx = df.index[(diff_lp > tol) | (diff_mpc > tol)].tolist()
        sample = df.loc[idx[:5], ["site", "archetype", "category_observed",
                                  "cost_lp", "cost_mpc"]].to_string()
        raise SystemExit(
            f"Validación falló: {bad_lp} casos LP y {bad_mpc} casos MPC "
            f"con |suma−total| > {tol} USD.\nMuestra:\n{sample}"
        )

    # Validación adicional: dcost_ens + dcost_curt + dcost_cycle == dcost_abs
    sum_dcost = df["dcost_ens_abs"] + df["dcost_curt_abs"] + df["dcost_cycle_abs"]
    diff_d = (sum_dcost - df["dcost_abs"]).abs()
    bad_d = (diff_d > tol).sum()
    if bad_d:
        raise SystemExit(f"Validación dcost falló: {bad_d} casos > {tol} USD")

    print(f"[OK] Validación 120/120 LP y MPC: max |Δ| = "
          f"{max(diff_lp.max(), diff_mpc.max()):.2e} USD")
    print(f"[OK] Validación dcost: max |Δ| = {diff_d.max():.2e} USD")

    # === Persistir CSV y parquet ===
    df.to_csv(CSV_PATH, index=False)
    df.to_parquet(PARQUET_PATH, index=False)
    print(f"[OK] {CSV_PATH.name} actualizado: {len(df)} filas, {df.shape[1]} columnas")

    # === PASO 2: estadísticas de descomposición ===
    write_stats(df)

    # === PASO 3: figura 13 ===
    plot_stacked_cost(df, log_y=False)
    plot_stacked_cost(df, log_y=True)

    # === PASO 5: tabla por sitio × categoría ===
    update_site_category_table(df)

    print("\n[OK] Iteración completada.")


def write_stats(df: pd.DataFrame) -> None:
    lines: list[str] = []
    add = lines.append

    add("# Descomposición del costo (LP y MPC) - Estadísticas")
    add("# Pesos: C_ENS=100, C_curt=1, C_cycle=0.1  (USD/kWh)")
    add("")

    add("## 1. Composición media del costo total")
    for method in ("lp", "mpc"):
        tot = df[f"cost_{method}"].sum()
        ens_pct = 100 * df[f"cost_ens_{method}"].sum() / tot if tot else 0
        cur_pct = 100 * df[f"cost_curt_{method}"].sum() / tot if tot else 0
        cyc_pct = 100 * df[f"cost_cycle_{method}"].sum() / tot if tot else 0
        add(f"  - {method.upper()}: ENS={ens_pct:5.2f}%  Curt={cur_pct:5.2f}%  "
            f"Cycle={cyc_pct:5.2f}%   (cost_total Σ = {tot:,.1f} USD)")
    add("")

    add("## 2. Premio del aseguramiento (dcost = MPC − LP)")
    n = len(df)
    for col in ("dcost_ens_abs", "dcost_curt_abs", "dcost_cycle_abs", "dcost_abs"):
        pos = (df[col] > 0).sum()
        neg = (df[col] < 0).sum()
        zer = (df[col] == 0).sum()
        add(f"  - {col:<18s}  >0: {pos:3d}  <0: {neg:3d}  =0: {zer:3d}   "
            f"media={df[col].mean():+.2f}  mediana={df[col].median():+.2f}  "
            f"max={df[col].max():+.2f}  min={df[col].min():+.2f}")
    add("")

    add("## 3. Composición del premio por arquetipo")
    add(f"  {'arquetipo':<25s}  {'n':>3s}  {'ENS_LP':>8s}  {'Δens':>8s}  "
        f"{'Δcurt':>8s}  {'Δcycle':>8s}  {'Δcost':>8s}")
    for arche, sub in df.groupby("archetype"):
        add(f"  {arche:<25s}  {len(sub):>3d}  "
            f"{sub['ens_lp'].mean():>8.2f}  "
            f"{sub['dcost_ens_abs'].mean():>+8.2f}  "
            f"{sub['dcost_curt_abs'].mean():>+8.2f}  "
            f"{sub['dcost_cycle_abs'].mean():>+8.2f}  "
            f"{sub['dcost_abs'].mean():>+8.2f}")
    add("")

    add("## 4. Composición del premio por categoría climática")
    add(f"  {'categoría':<10s}  {'n':>3s}  {'Δens':>8s}  {'Δcurt':>8s}  "
        f"{'Δcycle':>8s}  {'Δcost':>8s}  | %ens   %curt  %cycle")
    for cat in ("clear", "partial", "cloudy"):
        sub = df[df["category_observed"] == cat]
        if sub.empty:
            continue
        d_ens = sub["dcost_ens_abs"].sum()
        d_cur = sub["dcost_curt_abs"].sum()
        d_cyc = sub["dcost_cycle_abs"].sum()
        tot_d = d_ens + d_cur + d_cyc
        if tot_d == 0:
            ens_p = cur_p = cyc_p = 0.0
        else:
            ens_p = 100 * d_ens / tot_d
            cur_p = 100 * d_cur / tot_d
            cyc_p = 100 * d_cyc / tot_d
        add(f"  {cat:<10s}  {len(sub):>3d}  "
            f"{sub['dcost_ens_abs'].mean():>+8.2f}  "
            f"{sub['dcost_curt_abs'].mean():>+8.2f}  "
            f"{sub['dcost_cycle_abs'].mean():>+8.2f}  "
            f"{sub['dcost_abs'].mean():>+8.2f}  | "
            f"{ens_p:5.1f}  {cur_p:5.1f}  {cyc_p:5.1f}")
    add("")

    add("## 5. Composición del premio: arquetipos sobredimensionados vs cortos")
    short = df[df["ens_lp"] > 0]
    over = df[df["ens_lp"] == 0]
    for label, sub in (("ENS_LP=0 (sobredimensionados)", over),
                       ("ENS_LP>0 (estructuralmente cortos)", short)):
        if sub.empty:
            continue
        d_ens = sub["dcost_ens_abs"].sum()
        d_cur = sub["dcost_curt_abs"].sum()
        d_cyc = sub["dcost_cycle_abs"].sum()
        tot_d = d_ens + d_cur + d_cyc
        if tot_d == 0:
            ens_p = cur_p = cyc_p = 0.0
        else:
            ens_p = 100 * d_ens / tot_d
            cur_p = 100 * d_cur / tot_d
            cyc_p = 100 * d_cyc / tot_d
        add(f"  {label:<40s}  n={len(sub):3d}   "
            f"%premio: ENS={ens_p:5.1f}  Curt={cur_p:5.1f}  Cycle={cyc_p:5.1f}   "
            f"Σ Δcost={tot_d:+.1f} USD")
    add("")

    add("## 6. Casos sobresalientes")
    add("### Top-5 mayor cycling extra del MPC (Δcycle):")
    for _, r in df.nlargest(5, "dcost_cycle_abs")[
        ["site", "archetype", "category_observed", "date",
         "dcost_ens_abs", "dcost_curt_abs", "dcost_cycle_abs", "dcost_abs"]
    ].iterrows():
        add(f"  {r['site']:<8s} {r['archetype']:<22s} {r['category_observed']:<8s} "
            f"{r['date']}  Δens={r['dcost_ens_abs']:+7.2f} Δcurt={r['dcost_curt_abs']:+7.2f} "
            f"Δcycle={r['dcost_cycle_abs']:+7.2f}  Δcost={r['dcost_abs']:+7.2f}")
    add("")
    add("### Top-5 mayor curtailment extra del MPC (Δcurt):")
    for _, r in df.nlargest(5, "dcost_curt_abs")[
        ["site", "archetype", "category_observed", "date",
         "dcost_ens_abs", "dcost_curt_abs", "dcost_cycle_abs", "dcost_abs"]
    ].iterrows():
        add(f"  {r['site']:<8s} {r['archetype']:<22s} {r['category_observed']:<8s} "
            f"{r['date']}  Δens={r['dcost_ens_abs']:+7.2f} Δcurt={r['dcost_curt_abs']:+7.2f} "
            f"Δcycle={r['dcost_cycle_abs']:+7.2f}  Δcost={r['dcost_abs']:+7.2f}")
    add("")
    add("### Top-5 mayor ENS extra del MPC (Δens):")
    for _, r in df.nlargest(5, "dcost_ens_abs")[
        ["site", "archetype", "category_observed", "date",
         "dcost_ens_abs", "dcost_curt_abs", "dcost_cycle_abs", "dcost_abs"]
    ].iterrows():
        add(f"  {r['site']:<8s} {r['archetype']:<22s} {r['category_observed']:<8s} "
            f"{r['date']}  Δens={r['dcost_ens_abs']:+7.2f} Δcurt={r['dcost_curt_abs']:+7.2f} "
            f"Δcycle={r['dcost_cycle_abs']:+7.2f}  Δcost={r['dcost_abs']:+7.2f}")

    STATS_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"[OK] {STATS_PATH.name} escrito ({len(lines)} líneas)")


def plot_stacked_cost(df: pd.DataFrame, log_y: bool = False) -> None:
    """Barras apiladas LP vs MPC, agrupadas por sitio × categoría."""
    sites = ["bogota", "guajira"]
    cats = ["clear", "partial", "cloudy"]
    groups = [(s, c) for s in sites for c in cats]

    rows = []
    for s, c in groups:
        sub = df[(df["site"] == s) & (df["category_observed"] == c)]
        if sub.empty:
            rows.append({"label": f"{s.capitalize()}\n{c}",
                         "lp_ens": 0, "lp_curt": 0, "lp_cyc": 0,
                         "mpc_ens": 0, "mpc_curt": 0, "mpc_cyc": 0, "n": 0})
            continue
        rows.append({
            "label": f"{s.capitalize()}\n{c} (n={len(sub)})",
            "lp_ens": sub["cost_ens_lp"].mean(),
            "lp_curt": sub["cost_curt_lp"].mean(),
            "lp_cyc": sub["cost_cycle_lp"].mean(),
            "mpc_ens": sub["cost_ens_mpc"].mean(),
            "mpc_curt": sub["cost_curt_mpc"].mean(),
            "mpc_cyc": sub["cost_cycle_mpc"].mean(),
            "n": len(sub),
        })
    g = pd.DataFrame(rows)

    n = len(g)
    x = np.arange(n)
    w = 0.38
    fig, ax = plt.subplots(figsize=(13, 7))

    color_cyc = "#bdbdbd"
    color_curt = "#ff8c2a"
    color_ens = "#d62728"

    # LP bars (left)
    ax.bar(x - w/2, g["lp_cyc"], w, label="Cycling (LP)", color=color_cyc,
           edgecolor="black", linewidth=0.4)
    ax.bar(x - w/2, g["lp_curt"], w, bottom=g["lp_cyc"], label="Curtailment (LP)",
           color=color_curt, edgecolor="black", linewidth=0.4)
    ax.bar(x - w/2, g["lp_ens"], w, bottom=g["lp_cyc"]+g["lp_curt"],
           label="ENS (LP)", color=color_ens, edgecolor="black", linewidth=0.4)

    # MPC bars (right) - hatched to distinguish
    ax.bar(x + w/2, g["mpc_cyc"], w, color=color_cyc, hatch="//",
           edgecolor="black", linewidth=0.4, label="Cycling (MPC)")
    ax.bar(x + w/2, g["mpc_curt"], w, bottom=g["mpc_cyc"], color=color_curt,
           hatch="//", edgecolor="black", linewidth=0.4, label="Curtailment (MPC)")
    ax.bar(x + w/2, g["mpc_ens"], w, bottom=g["mpc_cyc"]+g["mpc_curt"],
           color=color_ens, hatch="//", edgecolor="black", linewidth=0.4, label="ENS (MPC)")

    # Anotar costo total encima de cada barra
    lp_tot = g["lp_cyc"] + g["lp_curt"] + g["lp_ens"]
    mpc_tot = g["mpc_cyc"] + g["mpc_curt"] + g["mpc_ens"]
    if not log_y:
        ymax = max(lp_tot.max(), mpc_tot.max())
        offset = ymax * 0.015 if ymax > 0 else 0.5
        for i in range(n):
            if lp_tot.iloc[i] > 0:
                ax.text(x[i] - w/2, lp_tot.iloc[i] + offset,
                        f"{lp_tot.iloc[i]:.0f}", ha="center", va="bottom",
                        fontsize=8, color="#333")
            if mpc_tot.iloc[i] > 0:
                ax.text(x[i] + w/2, mpc_tot.iloc[i] + offset,
                        f"{mpc_tot.iloc[i]:.0f}", ha="center", va="bottom",
                        fontsize=8, color="#333")

    ax.set_xticks(x)
    ax.set_xticklabels(g["label"], fontsize=10)
    ax.set_ylabel("Costo medio diario (USD)" + (" — escala log" if log_y else ""))
    ax.set_xlabel("Sitio × categoría climática observada")
    title = ("Composición del costo del aseguramiento por sitio y categoría — "
             "LP (sólido) vs MPC (rayado)")
    if log_y:
        title += "\n(escala logarítmica en Y)"
    ax.set_title(title, fontsize=12)
    ax.legend(loc="upper left", ncol=2, fontsize=9, framealpha=0.9)
    ax.grid(axis="y", alpha=0.3)
    if log_y:
        ax.set_yscale("log")
        ax.set_ylim(bottom=0.01)

    fig.tight_layout()
    suffix = "_logy" if log_y else ""
    name = f"fig13_costo_descompuesto{suffix}.png"
    if log_y:
        name = "fig13b_costo_descompuesto_logy.png"
    out = FIGS_DIR / name
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"[OK] Figura: {out.name}")


def update_site_category_table(df: pd.DataFrame) -> None:
    """Re-escribe table_kpis_by_site_category.csv preservando el formato long
    original (Sitio × Categoría × Método) y añadiendo 3 columnas con los
    componentes ENS$, Curt$, Cycle$ del costo."""
    path = TABLES_DIR / "table_kpis_by_site_category.csv"

    site_label = {"bogota": "Bogotá", "guajira": "Guajira"}

    def fmt(s: pd.Series) -> str:
        return f"{s.mean():.2f} ± {s.std():.2f}"

    rows = []
    for (site, cat), g in df.groupby(["site", "category_observed"]):
        for method in ("LP", "MPC"):
            sfx = method.lower()
            rows.append({
                "Sitio": site_label.get(site, site),
                "Categoría": cat,
                "Método": method,
                "n": len(g),
                "ENS [kWh]": fmt(g[f"ens_{sfx}"]),
                "Curt [kWh]": fmt(g[f"curt_{sfx}"]),
                "Util. BESS [kWh]": fmt(g[f"util_bess_{sfx}"]),
                "Costo [USD]": fmt(g[f"cost_{sfx}"]),
                "Costo ENS [USD]": fmt(g[f"cost_ens_{sfx}"]),
                "Costo Curt [USD]": fmt(g[f"cost_curt_{sfx}"]),
                "Costo Cycle [USD]": fmt(g[f"cost_cycle_{sfx}"]),
            })
    out = pd.DataFrame(rows)
    out.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"[OK] {path.name} actualizada ({len(out)} filas, "
          f"{out.shape[1]} columnas)")


if __name__ == "__main__":
    main()
