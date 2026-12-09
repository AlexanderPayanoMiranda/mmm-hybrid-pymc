"""Build hybrid synthetic MMM dataset from Robyn's dt_simulated_weekly.csv.

Cleans the base dataset, generates a synthetic `tiktok_spend` channel, applies
explicit Geometric Adstock and Hill Saturation transformations to compute
incremental TikTok sales, adds them to `revenue`, and exports:
  - data/hybrid/mmm_dataset.csv
  - data/hybrid/ground_truth.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def geometric_adstock(x: np.ndarray, alpha: float) -> np.ndarray:
    """Apply unnormalized geometric adstock: y[t] = x[t] + alpha * y[t-1]."""
    y = np.zeros_like(x, dtype=float)
    for t in range(len(x)):
        prev = y[t - 1] if t > 0 else 0.0
        y[t] = x[t] + alpha * prev
    return y


def hill_saturation(x: np.ndarray, k: float, s: float) -> np.ndarray:
    """Apply Hill saturation: x^s / (x^s + k^s)."""
    x_pos = np.maximum(x, 0.0)
    x_s = np.power(x_pos, s)
    k_s = np.power(k, s)
    return x_s / (x_s + k_s)


def clean_robyn_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw dt_simulated_weekly.csv dataframe."""
    df = df.copy()
    df.columns = [col.strip() for col in df.columns]

    # Parse and sort by date
    df["DATE"] = pd.to_datetime(df["DATE"])
    df = df.sort_values("DATE").reset_index(drop=True)

    # Clean events column ('na' -> 'none')
    if "events" in df.columns:
        df["events"] = df["events"].fillna("none").replace({"na": "none", "NA": "none", "": "none"})

    # Ensure numeric columns are float64 and free of NaNs
    numeric_cols = [c for c in df.columns if c not in ("DATE", "events")]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    return df


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    raw_path = project_root / "data" / "robyn" / "dt_simulated_weekly.csv"
    out_dir = project_root / "data" / "hybrid"
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset_path = out_dir / "mmm_dataset.csv"
    ground_truth_path = out_dir / "ground_truth.json"

    # 1. Load & clean base data
    raw_df = pd.read_csv(raw_path, na_values=["na", "NA", ""])
    df = clean_robyn_data(raw_df)
    n_weeks = len(df)

    # 2. Generate synthetic tiktok_spend
    seed = 42
    rng = np.random.default_rng(seed)

    # Simulate realistic weekly spend with mild seasonality + lognormal noise
    t = np.arange(n_weeks)
    seasonal = 1.0 + 0.25 * np.sin(2 * np.pi * t / 52.0)
    base_spend = rng.lognormal(mean=np.log(10000.0), sigma=0.45, size=n_weeks)
    tiktok_spend = np.round(base_spend * seasonal, 2)

    # 3. Ground-truth transformation parameters
    alpha = 0.40       # Geometric adstock decay rate
    s_slope = 2.0      # Hill saturation slope
    beta_tiktok = 140000.0  # Max weekly incremental revenue contribution

    adstocked = geometric_adstock(tiktok_spend, alpha=alpha)
    k_half_sat = float(np.round(np.median(adstocked), 2))
    saturated = hill_saturation(adstocked, k=k_half_sat, s=s_slope)
    tiktok_incremental_sales = beta_tiktok * saturated

    # 4. Add synthetic channel & incremental sales to dataset
    df["tiktok_spend"] = tiktok_spend
    df["revenue"] = np.round(df["revenue"] + tiktok_incremental_sales, 2)

    # 5. Export dataset and ground_truth.json
    df.to_csv(dataset_path, index=False)

    total_spend = float(np.sum(tiktok_spend))
    total_inc_rev = float(np.sum(tiktok_incremental_sales))
    true_roas = total_inc_rev / total_spend if total_spend > 0 else 0.0

    ground_truth = {
        "seed": seed,
        "n_weeks": n_weeks,
        "channel": "tiktok_spend",
        "parameters": {
            "adstock_alpha": alpha,
            "hill_K": k_half_sat,
            "hill_S": s_slope,
            "beta_tiktok": beta_tiktok,
        },
        "summary_metrics": {
            "total_tiktok_spend": round(total_spend, 2),
            "total_tiktok_incremental_revenue": round(total_inc_rev, 2),
            "true_roas": round(true_roas, 4),
        },
        "transformations": {
            "geometric_adstock": "y[t] = x[t] + alpha * y[t-1]",
            "hill_saturation": "y^S / (y^S + K^S)",
            "incremental_sales": "beta_tiktok * hill_saturation(geometric_adstock(tiktok_spend, alpha), K, S)",
        },
    }

    with open(ground_truth_path, "w", encoding="utf-8") as f:
        json.dump(ground_truth, f, indent=2)

    print(f"Dataset exported to: {dataset_path} ({df.shape[0]} rows, {df.shape[1]} cols)")
    print(f"Ground truth exported to: {ground_truth_path}")
    print(f"True TikTok ROAS: {true_roas:.4f}")


if __name__ == "__main__":
    main()
