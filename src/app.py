"""Simulador Interactivo de Marketing Mix Modeling (MMM) para Dirección."""

from __future__ import annotations

import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.optimize import minimize

st.set_page_config(page_title="MMM Hybrid Simulator", layout="wide")

QUARTER_WEEKS = 13
PARAMS_PATH = Path(__file__).resolve().parent.parent / "models" / "mmm_params.pkl"


@st.cache_resource
def load_params() -> dict | None:
    if not PARAMS_PATH.exists():
        return None
    with open(PARAMS_PATH, "rb") as f:
        return pickle.load(f)


def hill_response(weekly_spend: float, p: dict, y_scale: float) -> float:
    """Calcula la respuesta semanal usando Adstock estacionario + Hill Saturation."""
    x_norm = max(weekly_spend, 0.0) / p["max_spend"]
    x_ad = x_norm / max(1.0 - p["alpha"], 1e-6)
    s = p["slope"]
    k = p["kappa"]
    sat = (x_ad ** s) / (x_ad ** s + k ** s + 1e-12)
    return float(p["beta"] * sat * y_scale)


def saturation_ratio(weekly_spend: float, p: dict) -> float:
    """Retorna el nivel de saturación [0, 1] del canal."""
    x_norm = max(weekly_spend, 0.0) / p["max_spend"]
    x_ad = x_norm / max(1.0 - p["alpha"], 1e-6)
    s = p["slope"]
    k = p["kappa"]
    return float((x_ad ** s) / (x_ad ** s + k ** s + 1e-12))


def main() -> None:
    st.title("📊 Simulador Ejecutivo de Marketing Mix Modeling (MMM)")
    st.caption("Optimización de presupuesto trimestral basada en PyMC-Marketing (Geometric Adstock + Hill Saturation)")

    data = load_params()
    if data is None:
        st.error(
            f"No se encontró `{PARAMS_PATH}`. Ejecuta primero `notebooks/03_budget_optimization.ipynb` "
            "para exportar los parámetros posteriores del modelo."
        )
        return

    channel_cols: list[str] = data["channel_cols"]
    y_scale: float = data["y_scale"]
    channel_params: dict = data["channel_params"]
    hist: dict = data["historical"]

    # --- 1. Descomposición Histórica ---
    st.header("1. Descomposición Histórica: Baseline Orgánico vs. Medios Pagados")
    total_rev = hist["total_revenue"]
    baseline = hist["baseline_total"]
    paid_total = total_rev - baseline
    pct_base = (baseline / total_rev) * 100
    pct_paid = (paid_total / total_rev) * 100

    c1, c2, c3 = st.columns(3)
    c1.metric("Ingresos Históricos Totales", f"${total_rev:,.0f}")
    c2.metric("Demanda Orgánica (Baseline)", f"${baseline:,.0f}", f"{pct_base:.1f}% del total")
    c3.metric("Contribución Medios Pagados", f"${paid_total:,.0f}", f"{pct_paid:.1f}% del total")

    hist_df = pd.DataFrame({
        "Fuente": ["Baseline Orgánico"] + channel_cols,
        "Contribución ($)": [baseline] + [hist["channel_totals"][ch] for ch in channel_cols],
    })
    st.bar_chart(hist_df.set_index("Fuente"))

    # --- 2. Simulador What-If ---
    st.header("2. Simulador '¿Qué pasaría si...?' (Presupuesto Trimestral)")
    st.sidebar.header("🎛️ Presupuesto Trimestral por Canal ($)")

    quarterly_spends = {}
    for ch in channel_cols:
        default_q = round(channel_params[ch]["recent_weekly_spend"] * QUARTER_WEEKS, 0)
        max_q = max(default_q * 3.0, 50000.0)
        quarterly_spends[ch] = st.sidebar.slider(
            label=ch,
            min_value=0.0,
            max_value=float(max_q),
            value=float(default_q),
            step=1000.0,
        )

    sim_inc_rev = sum(
        hill_response(quarterly_spends[ch] / QUARTER_WEEKS, channel_params[ch], y_scale) * QUARTER_WEEKS
        for ch in channel_cols
    )
    sim_budget = sum(quarterly_spends.values())
    sim_baseline_q = hist["avg_weekly_baseline"] * QUARTER_WEEKS
    sim_total_rev = sim_baseline_q + sim_inc_rev
    sim_roi = (sim_inc_rev / sim_budget) if sim_budget > 0 else 0.0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Presupuesto Trimestral", f"${sim_budget:,.0f}")
    m2.metric("Ventas Proyectadas (Total)", f"${sim_total_rev:,.0f}")
    m3.metric("Ventas Incrementales (Medios)", f"${sim_inc_rev:,.0f}")
    m4.metric("ROAS Global Proyectado", f"{sim_roi:.2f}x")

    # --- 3. Curvas de Saturación ---
    st.header("3. Curvas de Saturación por Canal (Detección de Zona Roja)")
    cols_grid = st.columns(4)
    for idx, ch in enumerate(channel_cols):
        p = channel_params[ch]
        w_spend = quarterly_spends[ch] / QUARTER_WEEKS
        sat_lvl = saturation_ratio(w_spend, p)
        zone_label = "🔴 ZONA ROJA (>80% sat.)" if sat_lvl >= 0.80 else ("🟡 MEDIA" if sat_lvl >= 0.50 else "🟢 MARGEN DE CRECIMIENTO")

        grid = np.linspace(0, p["max_spend"] * 1.5, 80)
        resp = [hill_response(g, p, y_scale) for g in grid]
        curr_y = hill_response(w_spend, p, y_scale)

        fig, ax = plt.subplots(figsize=(4, 3))
        ax.plot(grid * QUARTER_WEEKS, resp, color="#1f77b4", linewidth=2)
        ax.scatter([quarterly_spends[ch]], [curr_y], color="crimson", s=60, zorder=5)
        ax.set_title(f"{ch}\n{zone_label} ({sat_lvl*100:.0f}%)", fontsize=9)
        ax.set_xlabel("Gasto Trimestral ($)", fontsize=8)
        ax.set_ylabel("Ingreso Semanal ($)", fontsize=8)
        ax.tick_params(labelsize=7)
        plt.tight_layout()
        cols_grid[idx % 4].pyplot(fig)
        plt.close(fig)

    # --- 4. Botón de Optimización Automática ---
    st.header("4. Optimización Automática de Presupuesto Trimestral")
    opt_c1, opt_c2, opt_c3 = st.columns(3)
    target_budget = opt_c1.number_input(
        "Presupuesto Total Trimestral ($)",
        min_value=10000.0,
        value=float(round(sim_budget, 0)),
        step=5000.0,
    )
    min_mult = opt_c2.slider("Mínimo por canal (% del actual)", 0.1, 0.9, 0.5, 0.05)
    max_mult = opt_c3.slider("Máximo por canal (% del actual)", 1.2, 4.0, 2.5, 0.1)

    if st.button("🚀 Optimizar Distribución de Presupuesto"):
        curr_w = np.array([max(quarterly_spends[ch] / QUARTER_WEEKS, 100.0) for ch in channel_cols])

        def obj(w_arr: np.ndarray) -> float:
            return -sum(
                hill_response(w, channel_params[ch], y_scale) * QUARTER_WEEKS
                for w, ch in zip(w_arr, channel_cols)
            )

        bounds = [(min_mult * w, max_mult * w) for w in curr_w]
        cons = [{"type": "eq", "fun": lambda w: np.sum(w) * QUARTER_WEEKS - target_budget}]
        res = minimize(obj, curr_w, method="SLSQP", bounds=bounds, constraints=cons)

        opt_q = res.x * QUARTER_WEEKS
        rev_opt = -obj(res.x)
        lift_pct = ((rev_opt / sim_inc_rev) - 1) * 100 if sim_inc_rev > 0 else 0.0

        r1, r2, r3 = st.columns(3)
        r1.metric("Ingreso Incremental Actual", f"${sim_inc_rev:,.0f}")
        r2.metric("Ingreso Incremental Óptimo", f"${rev_opt:,.0f}", f"{lift_pct:+.2f}%")
        r3.metric("ROAS Óptimo", f"{(rev_opt / target_budget):.2f}x")

        comp_df = pd.DataFrame({
            "Canal": channel_cols,
            "Actual Trimestral ($)": [round(quarterly_spends[ch], 2) for ch in channel_cols],
            "Óptimo Trimestral ($)": np.round(opt_q, 2),
        })
        comp_df["Diferencia ($)"] = np.round(comp_df["Óptimo Trimestral ($)"] - comp_df["Actual Trimestral ($)"], 2)
        st.dataframe(comp_df, use_container_width=True)


if __name__ == "__main__":
    main()
