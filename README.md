# MMM Híbrido Bayesiano con PyMC-Marketing

Modelo de **Marketing Mix Modeling (MMM)** bayesiano para retail / e-commerce omnicanal (4 años de historial semanal), orientado a descomponer las ventas en **baseline orgánico** y **contribución incremental por canal**, estimar ROAS/mROAS y optimizar la redistribución del presupuesto trimestral.

🚀 **Simulador en vivo (Streamlit):** https://mmm-hybrid-pymc-alexandergpm.streamlit.app/

## Estructura del Proyecto

- `src/build_synthetic_data.py`: Limpia `data/robyn/dt_simulated_weekly.csv`, genera el canal sintético `tiktok_spend` con **Geometric Adstock** y **Hill Saturation**, y exporta `data/hybrid/mmm_dataset.csv` + `data/hybrid/ground_truth.json`.
- `notebooks/01_eda_causal.ipynb`: Estacionalidad y tendencia de ventas, matriz de correlación, VIF y análisis de inflación de CPM/CPC.
- `notebooks/02_bayesian_mmm.ipynb`: Entrenamiento MCMC en `pymc-marketing`, diagnósticos de convergencia (`R-hat`, `ESS`, trazas), validación out-of-sample (últimas 16 semanas) y recuperación de parámetros de `tiktok_spend`.
- `notebooks/03_budget_optimization.ipynb`: Descomposición Waterfall, curvas de saturación por canal, optimización trimestral con SciPy (`SLSQP`) y exportación de parámetros posteriores a `models/mmm_params.pkl`.
- `src/app.py`: Simulador interactivo en **Streamlit** para dirección (What-If analysis, curvas de saturación con zona roja, descomposición histórica y optimización automática).

## Ejecución Local

1. Instalar dependencias:
   ```bash
   pip install -r requirements.txt
   ```
2. Generar el dataset híbrido:
   ```bash
   python src/build_synthetic_data.py
   ```
3. Ejecutar los notebooks en orden (`01` → `02` → `03`) para generar `models/mmm_params.pkl`.
4. Iniciar el simulador en Streamlit:
   ```bash
   streamlit run src/app.py
   ```
