"""
exploratory_analysis.py
========================
Análisis exploratorio del experimento multi-día EMS V4.

Lee experiments/analysis/consolidated_results.parquet y genera:
    - Figuras (12) en experiments/analysis/figures/  (DPI 300)
    - Tablas resumen   (4) en experiments/analysis/tables/

Uso:
    python experiments/analysis/exploratory_analysis.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# ---------------------------------------------------------------------------
# Configuración global
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = ROOT / "experiments"
ANALYSIS_DIR = EXP_DIR / "analysis"
FIG_DIR = ANALYSIS_DIR / "figures"
TAB_DIR = ANALYSIS_DIR / "tables"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 300,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.bbox": "tight",
    }
)

PALETTE_CATEGORY = {"clear": "#F5B400", "partial": "#3F8AC4", "cloudy": "#5C6770"}
PALETTE_SITE = {"bogota": "#C0392B", "guajira": "#16A085"}
PALETTE_METHOD = {"LP": "#1F77B4", "MPC": "#D62728"}

ARQUETIPO_LABEL = {
    "residencial": "Residencial",
    "rural": "Rural",
    "mixto_urbano": "Mixto urbano",
    "institucional_diurno": "Inst. diurno",
    "institucional_critico": "Inst. crítico",
}
ARQUETIPO_ORDER = list(ARQUETIPO_LABEL.keys())
CATEGORY_ORDER = ["clear", "partial", "cloudy"]


def _save(fig, name: str) -> Path:
    path = FIG_DIR / name
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"  · {name}")
    return path


def _annotate_n(ax, df, x_col, y, hue=None, fmt="n={}"):
    """Anota tamaño de muestra debajo de cada agrupación."""
    if hue is None:
        groups = df.groupby(x_col)[y].count()
        for i, (k, v) in enumerate(groups.items()):
            ax.text(i, ax.get_ylim()[0], fmt.format(int(v)), ha="center", va="top",
                    fontsize=7, color="#555")


# ---------------------------------------------------------------------------
# Carga
# ---------------------------------------------------------------------------
df = pd.read_parquet(ANALYSIS_DIR / "consolidated_results.parquet")
df["category"] = pd.Categorical(df["category_planned"], CATEGORY_ORDER, ordered=True)
df["archetype_label"] = df["archetype"].map(ARQUETIPO_LABEL)
df["site_label"] = df["site"].map({"bogota": "Bogotá", "guajira": "Guajira"})

# Métrica derivada: ENS normalizado por demanda (%)
df["ens_pct_load_lp"] = 100.0 * df["ens_lp"] / df["load_total_kwh"]
df["ens_pct_load_mpc"] = 100.0 * df["ens_mpc"] / df["load_total_kwh"]
# Curtailment normalizado por util_bess_lp (referencia de uso)
df["curt_per_load_lp"] = 100.0 * df["curt_lp"] / df["load_total_kwh"]
df["curt_per_load_mpc"] = 100.0 * df["curt_mpc"] / df["load_total_kwh"]
# Cycling extra del MPC (kWh)
df["cycling_extra_mpc"] = df["util_bess_mpc"] - df["util_bess_lp"]
# Costo del aseguramiento (USD extra del MPC)
df["assurance_cost"] = df["cost_mpc"] - df["cost_lp"]

# ---------------------------------------------------------------------------
# FIGURA 1 — Validación del muestreo y elección de modelo de pronóstico
# ---------------------------------------------------------------------------
print("Generando figuras...")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

# Panel A: distribución de GHI total por sitio × categoría
days_df = df.drop_duplicates("folder_name").copy()
sns.boxplot(
    data=days_df, x="category", y="ghi_total", hue="site_label",
    palette=PALETTE_SITE.values(), ax=axes[0], width=0.6,
)
sns.stripplot(
    data=days_df, x="category", y="ghi_total", hue="site_label",
    palette=PALETTE_SITE.values(), ax=axes[0], dodge=True, size=4,
    alpha=0.7, edgecolor="k", linewidth=0.5, legend=False,
)
axes[0].set_title("(a) GHI total por sitio × categoría")
axes[0].set_xlabel("Categoría planeada")
axes[0].set_ylabel("GHI total [kWh/m²/día]")
axes[0].legend(title="Sitio", loc="lower left")

# Panel B: modelo seleccionado en backtesting
sel = df.drop_duplicates("folder_name").groupby(
    ["site_label", "category", "forecast_model_selected"], observed=True
).size().reset_index(name="n")
piv = sel.pivot_table(
    index=["site_label", "category"], columns="forecast_model_selected",
    values="n", fill_value=0, observed=True,
)
piv.plot(kind="bar", stacked=True, ax=axes[1],
         color=["#3498DB", "#E67E22"])
axes[1].set_title("(b) Modelo elegido por backtesting")
axes[1].set_ylabel("Días")
axes[1].set_xlabel("Sitio × Categoría")
axes[1].legend(title="Modelo")
axes[1].tick_params(axis="x", rotation=45)
plt.setp(axes[1].get_xticklabels(), ha="right")

fig.suptitle("Figura 1 — Validación del muestreo climatológico y selección de modelo")
fig.tight_layout()
_save(fig, "fig01_muestreo_y_modelo.png")

# ---------------------------------------------------------------------------
# FIGURA 2 — Calidad del pronóstico Day-Ahead vs Intra-Day
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

m = days_df.melt(
    id_vars=["site_label", "category"],
    value_vars=["rmse_da_test", "rmse_id_test"],
    var_name="horizonte", value_name="rmse",
)
m["horizonte"] = m["horizonte"].map({"rmse_da_test": "Day-Ahead", "rmse_id_test": "Intra-Day"})
sns.boxplot(
    data=m, x="category", y="rmse", hue="horizonte",
    palette=["#7B68EE", "#FF8C00"], ax=axes[0],
)
axes[0].set_title("(a) RMSE PV: Day-Ahead vs Intra-Day por categoría")
axes[0].set_xlabel("Categoría")
axes[0].set_ylabel("RMSE [kW]")
axes[0].legend(title="Horizonte")

# Panel B: mejora intra-day por día (DA − ID)
days_df["mejora_id"] = days_df["rmse_da_test"] - days_df["rmse_id_test"]
days_df["mejora_id_pct"] = 100.0 * days_df["mejora_id"] / days_df["rmse_da_test"]
sns.scatterplot(
    data=days_df, x="rmse_da_test", y="rmse_id_test",
    hue="category", style="site_label",
    palette=PALETTE_CATEGORY, ax=axes[1], s=80, edgecolor="k",
)
mx = max(days_df["rmse_da_test"].max(), days_df["rmse_id_test"].max()) * 1.05
axes[1].plot([0, mx], [0, mx], "k--", lw=1, alpha=0.6, label="y=x")
axes[1].set_xlim(0, mx)
axes[1].set_ylim(0, mx)
axes[1].set_xlabel("RMSE Day-Ahead [kW]")
axes[1].set_ylabel("RMSE Intra-Day [kW]")
axes[1].set_title("(b) Corrección intra-day vs day-ahead")
axes[1].legend(loc="best", fontsize=8)

fig.suptitle("Figura 2 — Calidad del pronóstico fotovoltaico")
fig.tight_layout()
_save(fig, "fig02_calidad_forecast.png")

# ---------------------------------------------------------------------------
# FIGURA 3 — KPIs del LP por sitio × categoría
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
metrics_lp = [
    ("ens_lp", "ENS LP [kWh]"),
    ("curt_lp", "Curtailment LP [kWh]"),
    ("util_bess_lp", "Util. BESS LP [kWh ciclados]"),
    ("cost_lp", "Costo LP [USD]"),
]
for ax, (col, lbl) in zip(axes.ravel(), metrics_lp):
    sns.boxplot(
        data=df, x="category", y=col, hue="site_label",
        palette=PALETTE_SITE.values(), ax=ax, width=0.6,
    )
    ax.set_title(lbl)
    ax.set_xlabel("Categoría")
    ax.set_ylabel(lbl)
    ax.legend(title="Sitio", fontsize=8)
fig.suptitle("Figura 3 — KPIs del LP (planificador determinista)", fontsize=12)
fig.tight_layout()
_save(fig, "fig03_kpis_lp.png")

# ---------------------------------------------------------------------------
# FIGURA 4 — KPIs del MPC por sitio × categoría
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
metrics_mpc = [
    ("ens_mpc", "ENS MPC [kWh]"),
    ("curt_mpc", "Curtailment MPC [kWh]"),
    ("util_bess_mpc", "Util. BESS MPC [kWh ciclados]"),
    ("cost_mpc", "Costo MPC [USD]"),
]
for ax, (col, lbl) in zip(axes.ravel(), metrics_mpc):
    sns.boxplot(
        data=df, x="category", y=col, hue="site_label",
        palette=PALETTE_SITE.values(), ax=ax, width=0.6,
    )
    ax.set_title(lbl)
    ax.set_xlabel("Categoría")
    ax.set_ylabel(lbl)
    ax.legend(title="Sitio", fontsize=8)
fig.suptitle("Figura 4 — KPIs del MPC (ejecutor estocástico)", fontsize=12)
fig.tight_layout()
_save(fig, "fig04_kpis_mpc.png")

# ---------------------------------------------------------------------------
# FIGURA 5 — Comparación LP vs MPC en los 4 KPIs (scatter con y=x)
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(11, 9))
pairs = [
    ("ens_lp", "ens_mpc", "ENS [kWh]"),
    ("curt_lp", "curt_mpc", "Curtailment [kWh]"),
    ("util_bess_lp", "util_bess_mpc", "Util. BESS [kWh]"),
    ("cost_lp", "cost_mpc", "Costo [USD]"),
]
for ax, (xc, yc, lbl) in zip(axes.ravel(), pairs):
    sns.scatterplot(
        data=df, x=xc, y=yc, hue="category", style="site_label",
        palette=PALETTE_CATEGORY, ax=ax, s=55, alpha=0.85, edgecolor="k", linewidth=0.4,
    )
    mx = max(df[xc].max(), df[yc].max()) * 1.05
    mn = min(df[xc].min(), df[yc].min())
    ax.plot([mn, mx], [mn, mx], "k--", lw=1, alpha=0.6)
    ax.set_xlabel(f"LP — {lbl}")
    ax.set_ylabel(f"MPC — {lbl}")
    ax.set_title(lbl)
    ax.legend(fontsize=7, loc="best")
fig.suptitle("Figura 5 — Comparación LP↔MPC en los 4 KPIs principales (línea y=x)",
             fontsize=12)
fig.tight_layout()
_save(fig, "fig05_lp_vs_mpc_scatter.png")

# ---------------------------------------------------------------------------
# FIGURA 6 — Diferencias absolutas MPC−LP por arquetipo
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
diff_metrics = [
    ("dens_abs", "ΔENS [kWh]  (MPC − LP)"),
    ("dcurt_abs", "ΔCurtailment [kWh]  (MPC − LP)"),
    ("dutil_abs", "ΔUtil. BESS [kWh]  (MPC − LP)"),
    ("dcost_abs", "ΔCosto [USD]  (MPC − LP)"),
]
for ax, (col, lbl) in zip(axes.ravel(), diff_metrics):
    sns.boxplot(
        data=df, x="archetype", y=col,
        order=ARQUETIPO_ORDER,
        palette="Set2", ax=ax, width=0.65,
    )
    ax.axhline(0, color="k", lw=1, ls="--", alpha=0.7)
    ax.set_title(lbl)
    ax.set_xlabel("Arquetipo")
    ax.set_ylabel(lbl)
    ax.set_xticklabels([ARQUETIPO_LABEL[a] for a in ARQUETIPO_ORDER], rotation=20, ha="right")
fig.suptitle("Figura 6 — Diferencias MPC−LP por arquetipo (cero = empate)", fontsize=12)
fig.tight_layout()
_save(fig, "fig06_diferencias_por_arquetipo.png")

# ---------------------------------------------------------------------------
# FIGURA 7 — Trayectorias del SoC (ejemplos LP vs MPC)
# ---------------------------------------------------------------------------
def _load_disp(site, folder, arq, kind):
    p = EXP_DIR / site / folder / "data" / kind / f"{kind}_dispatch_{arq}.csv"
    return pd.read_csv(p)


arq_demo = "institucional_critico"
demos = [
    ("bogota", "clear_01_2024-02-13", "Bogotá · clear"),
    ("bogota", "cloudy_01_2024-02-02", "Bogotá · cloudy"),
    ("guajira", "clear_01_2024-03-13", "Guajira · clear"),
    ("guajira", "cloudy_01_2024-02-07", "Guajira · cloudy"),
]
fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
for ax, (site, folder, ttl) in zip(axes.ravel(), demos):
    lp = _load_disp(site, folder, arq_demo, "lp")
    mpc = _load_disp(site, folder, arq_demo, "mpc")
    h = lp["hour"].values
    ax.plot(h, lp["soc_kwh"], color=PALETTE_METHOD["LP"], lw=2, label="SoC LP")
    ax.plot(h, mpc["soc_kwh"], color=PALETTE_METHOD["MPC"], lw=2, ls="--", label="SoC MPC")
    ax.fill_between(h, 0.2 * 60, 1.0 * 60, color="gray", alpha=0.07)
    ax.axhline(0.2 * 60, color="k", lw=0.7, ls=":", alpha=0.6)
    ax.axhline(1.0 * 60, color="k", lw=0.7, ls=":", alpha=0.6)
    ax2 = ax.twinx()
    ax2.bar(h, lp["pv_da_kw"], color="#F1C40F", alpha=0.45, width=0.8, label="PV pronóstico")
    ax2.set_ylabel("PV [kW]", color="#B7950B")
    ax2.grid(False)
    ax.set_title(f"{ttl} — arquetipo institucional crítico")
    ax.set_ylabel("SoC [kWh]")
    if ax in axes[1]:
        ax.set_xlabel("Hora")
    ax.legend(loc="upper left", fontsize=8)
fig.suptitle("Figura 7 — Trayectorias del SoC: LP vs MPC en 4 días representativos",
             fontsize=12)
fig.tight_layout()
_save(fig, "fig07_soc_trayectorias.png")

# ---------------------------------------------------------------------------
# FIGURA 8 — Tracking LP↔MPC vs calidad del forecast
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

sns.scatterplot(
    data=df, x="rmse_da_test", y="tracking_rmse_kw",
    hue="category", style="site_label",
    palette=PALETTE_CATEGORY, ax=axes[0], s=55, alpha=0.85, edgecolor="k", linewidth=0.4,
)
axes[0].set_xlabel("RMSE pronóstico Day-Ahead [kW]")
axes[0].set_ylabel("Desviación LP↔MPC en (p_dis − p_ch) [kW, RMSE]")
axes[0].set_title("(a) Mejor pronóstico ⇒ menor desviación del LP")
axes[0].legend(fontsize=7, ncol=2)

sns.scatterplot(
    data=df, x="rmse_id_test", y="tracking_rmse_kw",
    hue="category", style="site_label",
    palette=PALETTE_CATEGORY, ax=axes[1], s=55, alpha=0.85, edgecolor="k", linewidth=0.4,
)
axes[1].set_xlabel("RMSE pronóstico Intra-Day [kW]")
axes[1].set_ylabel("Desviación LP↔MPC [kW, RMSE]")
axes[1].set_title("(b) Tracking vs error intradía")
axes[1].legend(fontsize=7, ncol=2)
fig.suptitle("Figura 8 — Tracking LP↔MPC en función de la calidad del pronóstico",
             fontsize=12)
fig.tight_layout()
_save(fig, "fig08_tracking_vs_forecast.png")

# ---------------------------------------------------------------------------
# FIGURA 9 — Costo del aseguramiento del MPC: dónde se concentra
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

# (a) costo extra MPC vs GHI total
sns.scatterplot(
    data=df, x="ghi_total", y="assurance_cost",
    hue="category", style="archetype",
    palette=PALETTE_CATEGORY, ax=axes[0], s=55, alpha=0.85,
    edgecolor="k", linewidth=0.4,
)
axes[0].axhline(0, color="k", lw=0.8, ls="--", alpha=0.7)
axes[0].set_xlabel("GHI total [kWh/m²/día]")
axes[0].set_ylabel("Costo MPC − Costo LP [USD]")
axes[0].set_title("(a) Costo del aseguramiento vs GHI total")
axes[0].legend(fontsize=6, ncol=2)

# (b) cycling extra MPC vs GHI std
sns.scatterplot(
    data=df, x="ghi_std", y="cycling_extra_mpc",
    hue="category", style="archetype",
    palette=PALETTE_CATEGORY, ax=axes[1], s=55, alpha=0.85,
    edgecolor="k", linewidth=0.4,
)
axes[1].axhline(0, color="k", lw=0.8, ls="--", alpha=0.7)
axes[1].set_xlabel("Variabilidad GHI [W/m², σ horario]")
axes[1].set_ylabel("Util. BESS MPC − LP [kWh ciclados]")
axes[1].set_title("(b) Cycling extra del MPC vs variabilidad")
axes[1].legend(fontsize=6, ncol=2)

fig.suptitle("Figura 9 — Costo del aseguramiento estocástico: distribución condicional",
             fontsize=12)
fig.tight_layout()
_save(fig, "fig09_costo_aseguramiento.png")

# ---------------------------------------------------------------------------
# FIGURA 10 — Heatmap del comportamiento por (sitio, categoría, arquetipo)
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(12, 9))

heat_specs = [
    ("ens_pct_load_lp", "ENS LP / demanda [%]", "Reds"),
    ("ens_pct_load_mpc", "ENS MPC / demanda [%]", "Reds"),
    ("curt_per_load_lp", "Curtailment LP / demanda [%]", "Greens"),
    ("curt_per_load_mpc", "Curtailment MPC / demanda [%]", "Greens"),
]
for ax, (col, lbl, cmap) in zip(axes.ravel(), heat_specs):
    pivot = df.pivot_table(
        index=["site_label", "archetype_label"],
        columns="category",
        values=col,
        aggfunc="mean",
        observed=True,
    ).reindex(columns=CATEGORY_ORDER)
    sns.heatmap(
        pivot, annot=True, fmt=".1f", cmap=cmap, ax=ax,
        cbar_kws={"shrink": 0.8}, linewidths=0.4, linecolor="white",
    )
    ax.set_title(lbl)
    ax.set_xlabel("")
    ax.set_ylabel("")

fig.suptitle("Figura 10 — Heatmap: ENS y curtailment normalizados por demanda diaria",
             fontsize=12)
fig.tight_layout()
_save(fig, "fig10_heatmap_normalizados.png")

# ---------------------------------------------------------------------------
# FIGURA 11 — Efecto del cap PV (coverage_real vs coverage_target)
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

sns.scatterplot(
    data=df, x="coverage_target", y="coverage_real",
    hue="archetype", style="site_label",
    palette="Set1", ax=axes[0], s=55, alpha=0.9, edgecolor="k", linewidth=0.4,
)
mx = df["coverage_real"].max() * 1.05
axes[0].plot([0, mx], [0, mx], "k--", lw=1, alpha=0.7, label="real = objetivo")
axes[0].set_xlabel("Coverage objetivo (CR planeado)")
axes[0].set_ylabel("Coverage real (CR_real)")
axes[0].set_title("(a) ¿Se respeta la cobertura objetivo?")
axes[0].legend(fontsize=7, loc="lower right")

# Curtailment LP vs coverage_real
sns.scatterplot(
    data=df, x="coverage_real", y="curt_lp",
    hue="category", style="archetype",
    palette=PALETTE_CATEGORY, ax=axes[1], s=55, alpha=0.85,
    edgecolor="k", linewidth=0.4,
)
axes[1].set_xlabel("Coverage real")
axes[1].set_ylabel("Curtailment LP [kWh]")
axes[1].set_title("(b) Curtailment LP vs sobre-dimensionamiento PV")
axes[1].legend(fontsize=6, ncol=2)

fig.suptitle("Figura 11 — Cap PV activo y su efecto sobre el sistema", fontsize=12)
fig.tight_layout()
_save(fig, "fig11_cap_pv.png")

# ---------------------------------------------------------------------------
# FIGURA 12 — Desviación SoC final LP vs MPC + ranking arquetipos
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

df["soc_final_diff"] = df["soc_final_mpc"] - df["soc_final_lp"]

sns.boxplot(
    data=df, x="archetype", y="soc_final_diff",
    order=ARQUETIPO_ORDER, palette="Set3", ax=axes[0],
)
axes[0].axhline(0, color="k", ls="--", lw=1)
axes[0].set_xticklabels([ARQUETIPO_LABEL[a] for a in ARQUETIPO_ORDER], rotation=20, ha="right")
axes[0].set_xlabel("Arquetipo")
axes[0].set_ylabel("SoC final MPC − LP [kWh]")
axes[0].set_title("(a) Reserva remanente del MPC vs LP")

# Ranking arquetipos por dcost_abs medio
rank = df.groupby("archetype", observed=True)["assurance_cost"].agg(["mean", "std"]).reindex(ARQUETIPO_ORDER)
rank["label"] = [ARQUETIPO_LABEL[a] for a in rank.index]
axes[1].barh(
    rank["label"], rank["mean"], xerr=rank["std"],
    color="#9B59B6", alpha=0.85, error_kw={"alpha": 0.6, "lw": 1},
)
axes[1].axvline(0, color="k", lw=0.7)
axes[1].set_xlabel("Costo del aseguramiento medio (MPC − LP) [USD]")
axes[1].set_title("(b) Premio promedio MPC por arquetipo (±σ)")
fig.suptitle("Figura 12 — Comportamiento del MPC por arquetipo", fontsize=12)
fig.tight_layout()
_save(fig, "fig12_arquetipos_resumen.png")


# ===========================================================================
# TABLAS RESUMEN
# ===========================================================================
print("\nGenerando tablas...")


def fmt_mean_std(s: pd.Series) -> str:
    return f"{s.mean():.2f} ± {s.std():.2f}"


# ---- Tabla 1: KPIs por sitio × categoría × método --------------------------
rows_t1 = []
for (site, cat), g in df.groupby(["site_label", "category"], observed=True):
    rows_t1.append({
        "Sitio": site, "Categoría": cat, "Método": "LP", "n": len(g),
        "ENS [kWh]": fmt_mean_std(g["ens_lp"]),
        "Curt [kWh]": fmt_mean_std(g["curt_lp"]),
        "Util. BESS [kWh]": fmt_mean_std(g["util_bess_lp"]),
        "Costo [USD]": fmt_mean_std(g["cost_lp"]),
    })
    rows_t1.append({
        "Sitio": site, "Categoría": cat, "Método": "MPC", "n": len(g),
        "ENS [kWh]": fmt_mean_std(g["ens_mpc"]),
        "Curt [kWh]": fmt_mean_std(g["curt_mpc"]),
        "Util. BESS [kWh]": fmt_mean_std(g["util_bess_mpc"]),
        "Costo [USD]": fmt_mean_std(g["cost_mpc"]),
    })
t1 = pd.DataFrame(rows_t1)
t1.to_csv(TAB_DIR / "table_kpis_by_site_category.csv", index=False, encoding="utf-8-sig")
print("  · table_kpis_by_site_category.csv")

# ---- Tabla 2: KPIs por arquetipo × método ----------------------------------
rows_t2 = []
for arq in ARQUETIPO_ORDER:
    g = df[df["archetype"] == arq]
    rows_t2.append({
        "Arquetipo": ARQUETIPO_LABEL[arq], "Método": "LP", "n": len(g),
        "ENS [kWh]": fmt_mean_std(g["ens_lp"]),
        "Curt [kWh]": fmt_mean_std(g["curt_lp"]),
        "Util. BESS [kWh]": fmt_mean_std(g["util_bess_lp"]),
        "Costo [USD]": fmt_mean_std(g["cost_lp"]),
        "SoC final [kWh]": fmt_mean_std(g["soc_final_lp"]),
    })
    rows_t2.append({
        "Arquetipo": ARQUETIPO_LABEL[arq], "Método": "MPC", "n": len(g),
        "ENS [kWh]": fmt_mean_std(g["ens_mpc"]),
        "Curt [kWh]": fmt_mean_std(g["curt_mpc"]),
        "Util. BESS [kWh]": fmt_mean_std(g["util_bess_mpc"]),
        "Costo [USD]": fmt_mean_std(g["cost_mpc"]),
        "SoC final [kWh]": fmt_mean_std(g["soc_final_mpc"]),
    })
t2 = pd.DataFrame(rows_t2)
t2.to_csv(TAB_DIR / "table_kpis_by_archetype.csv", index=False, encoding="utf-8-sig")
print("  · table_kpis_by_archetype.csv")

# ---- Tabla 3: Calidad del forecast por sitio × categoría -------------------
rows_t3 = []
for (site, cat), g in days_df.groupby(["site_label", "category"], observed=True):
    modelos = g["forecast_model_selected"].value_counts().to_dict()
    modelo_top = max(modelos, key=modelos.get)
    rows_t3.append({
        "Sitio": site, "Categoría": cat, "n_días": len(g),
        "Modelo dominante (backtest)": f"{modelo_top} ({modelos[modelo_top]}/{len(g)})",
        "RMSE DA backtest [kW]": fmt_mean_std(g["rmse_da_backtest"]),
        "MAPE DA backtest [%]": fmt_mean_std(g["mape_da_backtest"]),
        "RMSE DA test [kW]": fmt_mean_std(g["rmse_da_test"]),
        "MAPE DA test [%]": fmt_mean_std(g["mape_da_test"]),
        "RMSE ID test [kW]": fmt_mean_std(g["rmse_id_test"]),
        "MAPE ID test [%]": fmt_mean_std(g["mape_id_test"]),
    })
t3 = pd.DataFrame(rows_t3)
t3.to_csv(TAB_DIR / "table_forecast_quality.csv", index=False, encoding="utf-8-sig")
print("  · table_forecast_quality.csv")

# ---- Tabla 4: Complementariedad por (día, arquetipo) -----------------------
rows_t4 = []
for _, r in df.iterrows():
    # Etiqueta de comportamiento dominante
    if abs(r["dens_abs"]) < 0.01 and abs(r["dcurt_abs"]) < 0.01:
        comp = "Convergen (LP≈MPC)"
    elif r["dens_abs"] > 0.5:
        comp = "MPC sacrifica continuidad (más ENS)"
    elif r["dens_abs"] < -0.5:
        comp = "MPC corrige al LP (menos ENS)"
    elif r["dcurt_abs"] > 1.0:
        comp = "MPC paga aseguramiento (más curtailment)"
    elif r["dcost_abs"] < 0:
        comp = "MPC mejora costo agregado"
    else:
        comp = "Diferencia marginal"

    rows_t4.append({
        "Sitio": r["site_label"],
        "Categoría": r["category_planned"],
        "Fecha": r["date"].strftime("%Y-%m-%d"),
        "Arquetipo": ARQUETIPO_LABEL[r["archetype"]],
        "ENS LP": round(r["ens_lp"], 2),
        "ENS MPC": round(r["ens_mpc"], 2),
        "Curt LP": round(r["curt_lp"], 2),
        "Curt MPC": round(r["curt_mpc"], 2),
        "Util LP": round(r["util_bess_lp"], 2),
        "Util MPC": round(r["util_bess_mpc"], 2),
        "ΔCosto (USD)": round(r["dcost_abs"], 2),
        "Tracking RMSE [kW]": round(r["tracking_rmse_kw"], 3),
        "Comportamiento": comp,
    })
t4 = pd.DataFrame(rows_t4)
t4.to_csv(TAB_DIR / "table_complementarity.csv", index=False, encoding="utf-8-sig")
print("  · table_complementarity.csv")

# ---------------------------------------------------------------------------
# Resumen estadístico inline para el reporte
# ---------------------------------------------------------------------------
summary_lines = []
summary_lines.append("=== Resumen estadístico para el reporte ===\n")

# 1. Forecast
summary_lines.append("[Forecast]")
summary_lines.append(f"  Persistence elegido en {(days_df['forecast_model_selected']=='persistence').sum()}/24 días")
summary_lines.append(f"  SARIMAX elegido en {(days_df['forecast_model_selected']=='sarimax').sum()}/24 días")
summary_lines.append(f"  RMSE DA test medio:  {days_df['rmse_da_test'].mean():.3f} kW")
summary_lines.append(f"  RMSE ID test medio:  {days_df['rmse_id_test'].mean():.3f} kW")
mejora_id = days_df["rmse_da_test"] - days_df["rmse_id_test"]
summary_lines.append(f"  Mejora ID−DA medio:  {mejora_id.mean():.3f} kW  (mediana {mejora_id.median():.3f})")
summary_lines.append(f"  Días donde ID empeora a DA: {(mejora_id<0).sum()}/24")
summary_lines.append("")

# 2. LP
summary_lines.append("[LP]")
summary_lines.append(f"  ENS LP > 0 en {(df['ens_lp']>0).sum()}/120 evaluaciones")
summary_lines.append(f"  Curt LP > 0 en {(df['curt_lp']>0).sum()}/120 evaluaciones")
summary_lines.append(f"  Días con ENS_LP > 0 (todos arquetipos): {df.loc[df['ens_lp']>0,'folder_name'].nunique()}")
summary_lines.append("")

# 3. MPC
summary_lines.append("[MPC]")
summary_lines.append(f"  ENS MPC > 0 en {(df['ens_mpc']>0).sum()}/120 evaluaciones")
summary_lines.append(f"  Curt MPC > 0 en {(df['curt_mpc']>0).sum()}/120 evaluaciones")
summary_lines.append(f"  MPC mejora costo (dcost<0):     {(df['dcost_abs']<0).sum()}/120")
summary_lines.append(f"  MPC mejora ENS (dens<0):        {(df['dens_abs']<0).sum()}/120")
summary_lines.append(f"  MPC empeora ENS (dens>0):       {(df['dens_abs']>0).sum()}/120")
summary_lines.append(f"  MPC empata ENS (dens=0):        {(df['dens_abs']==0).sum()}/120")
summary_lines.append(f"  Costo del aseguramiento medio:  {df['assurance_cost'].mean():.1f} USD (mediana {df['assurance_cost'].median():.1f})")
summary_lines.append("")

# 4. Correlaciones
corr_cols = [
    "ghi_total", "ghi_std",
    "rmse_da_test", "rmse_id_test",
    "tracking_rmse_kw",
    "dens_abs", "dcurt_abs", "dutil_abs", "dcost_abs",
    "cycling_extra_mpc", "assurance_cost",
    "coverage_real",
]
corr = df[corr_cols].corr().round(3)
summary_lines.append("[Matriz de correlación (clave)]")
summary_lines.append(corr.to_string())
summary_lines.append("")

# 5. ¿Quién es más sensible al tipo de día? (varianza relativa)
summary_lines.append("[Sensibilidad al tipo de día por arquetipo: σ ENS_MPC / μ ENS_MPC]")
for arq in ARQUETIPO_ORDER:
    g = df[df["archetype"] == arq]["ens_mpc"]
    cv = g.std() / max(g.mean(), 1e-6) if g.mean() > 0 else float("nan")
    summary_lines.append(f"  {ARQUETIPO_LABEL[arq]}: μ={g.mean():.2f}, σ={g.std():.2f}, CV={cv:.2f}")
summary_lines.append("")

# 6. Persistence vs SARIMAX cuándo gana
summary_lines.append("[Modelos por categoría]")
for cat in CATEGORY_ORDER:
    g = days_df[days_df["category"] == cat]["forecast_model_selected"].value_counts()
    summary_lines.append(f"  {cat}: {dict(g)}")

(ANALYSIS_DIR / "summary_stats.txt").write_text("\n".join(summary_lines), encoding="utf-8")
print("\n".join(summary_lines))
print("\nFiguras y tablas generadas correctamente.")
