#!/usr/bin/env python3
"""
Fit regression models to OWID sequencing cost data and generate forecasts.

Downloads data from OWID, fits log-linear and exponential models, and converts
to per-billion-reads costs in GBP.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats
import statsmodels.api as sm
import requests
import io


def download_owid_sequencing_cost_data() -> pd.DataFrame:
    """
    Download OWID cost of sequencing data.
    
    Tries multiple methods to get the data.
    
    Returns:
    --------
    pd.DataFrame
        DataFrame with year and cost columns
    """
    # Method 1: Try direct CSV download from OWID grapher
    urls = [
        "https://ourworldindata.org/grapher/cost-of-sequencing-a-full-human-genome.csv",
        "https://raw.githubusercontent.com/owid/owid-datasets/master/datasets/Cost%20of%20sequencing%20a%20full%20human%20genome/Cost%20of%20sequencing%20a%20full%20human%20genome.csv",
    ]
    
    for url in urls:
        try:
            print(f"Trying to download from: {url}")
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            
            # Read CSV from response
            df = pd.read_csv(io.StringIO(response.text))
            
            # OWID CSV format typically has entity, year, and value columns
            # Find the relevant columns
            if "Year" in df.columns:
                year_col = "Year"
            elif "year" in df.columns:
                year_col = "year"
            else:
                # Try to find year column
                year_cols = [c for c in df.columns if "year" in c.lower()]
                if year_cols:
                    year_col = year_cols[0]
                else:
                    continue
            
            # Find cost/value column
            if "Cost" in df.columns:
                cost_col = "Cost"
            elif "cost" in df.columns:
                cost_col = "cost"
            elif "Value" in df.columns:
                cost_col = "Value"
            elif "value" in df.columns:
                cost_col = "value"
            else:
                # Try to find cost column
                cost_cols = [c for c in df.columns if c.lower() in ["cost", "value", "price", "usd"]]
                if cost_cols:
                    cost_col = cost_cols[0]
                else:
                    continue
            
            # Extract year and cost columns
            df_clean = pd.DataFrame({
                "year": pd.to_numeric(df[year_col], errors='coerce'),
                "cost": pd.to_numeric(df[cost_col], errors='coerce')
            })
            
            # Remove rows with missing data
            df_clean = df_clean.dropna()
            
            # Sort by year
            df_clean = df_clean.sort_values("year").reset_index(drop=True)
            
            print(f"Downloaded {len(df_clean)} data points")
            print(f"Year range: {df_clean['year'].min():.0f} - {df_clean['year'].max():.0f}")
            
            return df_clean
            
        except Exception as e:
            print(f"  Failed: {e}")
            continue
    
    raise ValueError(
        "Could not automatically download OWID data. "
        "Please ensure data/owid_sequencing_cost.csv exists."
    )


def load_owid_data(filepath: str = "data/owid_sequencing_cost.csv") -> pd.DataFrame:
    """
    Load OWID data from local file.
    
    Parameters:
    -----------
    filepath : str
        Path to CSV file
        
    Returns:
    --------
    pd.DataFrame
        DataFrame with year and cost columns
    """
    df = pd.read_csv(filepath)
    
    # Try to identify year and cost columns
    year_col = None
    cost_col = None
    
    for col in df.columns:
        col_lower = col.lower()
        if "year" in col_lower and year_col is None:
            year_col = col
        elif (col_lower in ["cost", "value", "price", "usd"] or 
              "cost" in col_lower or "value" in col_lower) and cost_col is None:
            cost_col = col
    
    if year_col is None:
        # Try common OWID formats
        if "Year" in df.columns:
            year_col = "Year"
        elif "year" in df.columns:
            year_col = "year"
        else:
            raise ValueError(f"Could not find year column in {filepath}. Available: {list(df.columns)}")
    
    if cost_col is None:
        if "Cost" in df.columns:
            cost_col = "Cost"
        elif "cost" in df.columns:
            cost_col = "cost"
        elif "Value" in df.columns:
            cost_col = "Value"
        elif "value" in df.columns:
            cost_col = "value"
        else:
            raise ValueError(f"Could not find cost column in {filepath}. Available: {list(df.columns)}")
    
    df_clean = pd.DataFrame({
        "year": pd.to_numeric(df[year_col], errors='coerce'),
        "cost_usd": pd.to_numeric(df[cost_col], errors='coerce')
    })
    
    df_clean = df_clean.dropna().sort_values("year").reset_index(drop=True)
    
    # Also add "cost" alias for backward compatibility
    df_clean["cost"] = df_clean["cost_usd"]
    
    return df_clean


def fit_cost_models(df: pd.DataFrame, min_year: int = 2015) -> dict:
    """
    Fit log-linear regression model to recent sequencing cost data (2015-2022).
    
    Uses statsmodels OLS to fit log10(cost) ~ t, where t = year - 2015.
    This recent window captures the flatter decline rate of the modern era,
    avoiding the unrealistic steep decline from fitting to earlier years.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with year and cost columns (cost should be in USD)
    min_year : int
        Minimum year to include (default 2015 for recent regime)
        
    Returns:
    --------
    dict
        Dictionary with model fit, predictions, and evaluation metrics
    """
    # Ensure cost column is named correctly
    if "cost_usd" in df.columns:
        cost_col = "cost_usd"
    elif "cost" in df.columns:
        cost_col = "cost"
    else:
        raise ValueError(f"Could not find cost column. Available: {list(df.columns)}")
    
    # Filter to recent years only (2015-2022)
    df_recent = df[df["year"] >= min_year].copy()
    
    if len(df_recent) < 3:
        raise ValueError(f"Not enough data points after filtering to {min_year}. Got {len(df_recent)} points.")
    
    # Create time index: t = year - 2015
    df_recent["t"] = df_recent["year"] - min_year
    
    # Create log10(cost) for log-linear model
    df_recent["log_cost"] = np.log10(df_recent[cost_col])
    
    print(f"\nFitting log-linear model on {len(df_recent)} data points ({min_year}-{df_recent['year'].max():.0f})")
    print(f"Model: log10(cost) ~ t, where t = year - {min_year}")
    
    # Prepare data for statsmodels OLS
    X = sm.add_constant(df_recent["t"])  # Add intercept
    y = df_recent["log_cost"]
    
    # Fit OLS model
    model_recent = sm.OLS(y, X).fit()
    
    # Get fitted values
    y_log_pred = model_recent.fittedvalues
    y_pred = 10 ** y_log_pred
    
    # Evaluate model
    r2 = model_recent.rsquared
    rmse = np.sqrt(model_recent.mse_resid)
    rmse_usd = np.sqrt(np.mean((df_recent[cost_col] - y_pred) ** 2))
    
    print(f"\nModel Evaluation:")
    print(f"  R² = {r2:.4f}")
    print(f"  RMSE (log scale) = {rmse:.4f}")
    print(f"  RMSE (USD) = ${rmse_usd:,.0f}")
    
    # Get cost in 2022 for floor calculation
    cost_2022 = df_recent[df_recent["year"] == 2022][cost_col].values
    if len(cost_2022) == 0:
        # Use last available year
        cost_2022 = df_recent[cost_col].iloc[-1]
    else:
        cost_2022 = cost_2022[0]
    
    floor_factor = 1.0 / 3.0
    floor_value = cost_2022 * floor_factor
    
    print(f"\nFloor parameters:")
    print(f"  2022 cost: ${cost_2022:,.0f}")
    print(f"  Floor value (2022 cost / 3): ${floor_value:,.0f}")
    
    # Function to generate forecasts with prediction intervals
    def forecast_with_ci(years: np.ndarray, floor: float = floor_value):
        """
        Forecast with 95% prediction intervals, applying floor to mean and lower bound.
        
        Parameters:
        -----------
        years : np.ndarray
            Years to forecast
        floor : float
            Floor value to cap forecasts at
            
        Returns:
        --------
        tuple
            (cost_mean, cost_lo, cost_hi) in USD per genome
        """
        t_future = years - min_year
        X_future = sm.add_constant(t_future)
        
        # Get predictions with intervals
        pred = model_recent.get_prediction(X_future)
        summ = pred.summary_frame(alpha=0.05)  # 95% intervals
        
        # Extract mean and intervals (on log scale)
        log_cost_mean = summ["mean"].values
        log_cost_lo = summ["obs_ci_lower"].values
        log_cost_hi = summ["obs_ci_upper"].values
        
        # Convert back to USD per genome
        cost_mean = 10 ** log_cost_mean
        cost_lo = 10 ** log_cost_lo
        cost_hi = 10 ** log_cost_hi
        
        # Apply soft floor: only cap the lower bound, not the mean
        # This allows the mean to continue declining naturally while preventing
        # unrealistic lower bounds
        cost_lo = np.maximum(cost_lo, floor)
        # Mean is not floored - it can continue declining
        
        return cost_mean, cost_lo, cost_hi
    
    return {
        "df_recent": df_recent,
        "model_recent": model_recent,
        "min_year": min_year,
        "cost_col": cost_col,
        "floor_value": floor_value,
        "cost_2022": cost_2022,
        "forecast_with_ci": forecast_with_ci,
        "metrics": {
            "r2": r2,
            "rmse_log": rmse,
            "rmse_usd": rmse_usd,
        }
    }


def convert_genome_cost_to_per_billion_reads(
    cost_per_genome_usd: float,
    genomes_per_billion_reads: float = 1.7
) -> float:
    """
    Convert per-genome cost to per-billion-reads cost.
    
    Parameters:
    -----------
    cost_per_genome_usd : float
        Cost per genome in USD
    genomes_per_billion_reads : float
        Number of genomes equivalent per billion reads (default 1.7)
        
    Returns:
    --------
    float
        Cost per billion reads in USD
    """
    return cost_per_genome_usd / genomes_per_billion_reads


def usd_to_gbp(usd: float, fx_rate: float = 0.79) -> float:
    """
    Convert USD to GBP.
    
    Parameters:
    -----------
    usd : float
        Amount in USD
    fx_rate : float
        USD to GBP exchange rate (default 0.79, approximate 2024 rate)
        
    Returns:
    --------
    float
        Amount in GBP
    """
    return usd * fx_rate


def generate_cost_forecasts(
    model_results: dict,
    years: np.ndarray,
    genomes_per_billion_reads: float = 1.7,
    usd_to_gbp_rate: float = 0.79
) -> pd.DataFrame:
    """
    Generate cost forecasts for future years.
    
    Parameters:
    -----------
    model_results : dict
        Results from fit_cost_models
    years : np.ndarray
        Years to forecast
    genomes_per_billion_reads : float
        Conversion factor (default 1.7)
    usd_to_gbp_rate : float
        USD to GBP exchange rate (default 0.79)
        
    Returns:
    --------
    pd.DataFrame
        DataFrame with forecasts in GBP per billion reads
    """
    forecast_func = model_results["forecast_with_ci"]
    floor_value = model_results["floor_value"]
    
    # Get forecasts in USD per genome (with floor applied)
    cost_mean_usd, cost_lo_usd, cost_hi_usd = forecast_func(years, floor=floor_value)
    
    # Convert to per billion reads (USD)
    cost_per_billion_usd_mean = convert_genome_cost_to_per_billion_reads(
        cost_mean_usd, genomes_per_billion_reads
    )
    cost_per_billion_usd_lo = convert_genome_cost_to_per_billion_reads(
        cost_lo_usd, genomes_per_billion_reads
    )
    cost_per_billion_usd_hi = convert_genome_cost_to_per_billion_reads(
        cost_hi_usd, genomes_per_billion_reads
    )
    
    # Convert to GBP
    cost_per_billion_gbp_mean = usd_to_gbp(cost_per_billion_usd_mean, usd_to_gbp_rate)
    cost_per_billion_gbp_lo = usd_to_gbp(cost_per_billion_usd_lo, usd_to_gbp_rate)
    cost_per_billion_gbp_hi = usd_to_gbp(cost_per_billion_usd_hi, usd_to_gbp_rate)
    
    # Create DataFrame
    df_forecast = pd.DataFrame({
        "year": years,
        "cost_per_genome_usd_mean": cost_mean_usd,
        "cost_per_genome_usd_lo": cost_lo_usd,
        "cost_per_genome_usd_hi": cost_hi_usd,
        "seq_cost_per_billion_£_mean": cost_per_billion_gbp_mean,
        "seq_cost_per_billion_£_lo": cost_per_billion_gbp_lo,
        "seq_cost_per_billion_£_hi": cost_per_billion_gbp_hi,
    })
    
    return df_forecast


def plot_model_fit(
    model_results: dict,
    df_forecast: pd.DataFrame = None,
    figdir: Path = Path("fig"),
):
    """
    Plot model fit and forecasts.
    
    Left panel: Log-y scale showing cost per genome (USD)
    - Black dots: observed data 2015-2022
    - Blue line: fitted log-linear trend
    - Light blue band: 95% prediction interval
    - Green dashed line: forecast mean 2025-2035 (with floor)
    - Light green band: 95% forecast interval (with floor)
    - Vertical dashed line at 2022 separating data and forecast
    """
    figdir.mkdir(exist_ok=True)
    
    df_recent = model_results["df_recent"]
    cost_col = model_results["cost_col"]
    min_year = model_results["min_year"]
    floor_value = model_results["floor_value"]
    forecast_func = model_results["forecast_with_ci"]
    
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    # Observed data (2015-2022)
    ax.scatter(df_recent["year"], df_recent[cost_col], 
               color="black", s=50, alpha=0.7, label="Observed data (2015-2022)", zorder=5)
    
    # Model fit over data period and extend to 2023 for smooth connection
    years_fit = np.linspace(df_recent["year"].min(), 2023, 100)
    cost_fit_mean, cost_fit_lo, cost_fit_hi = forecast_func(years_fit, floor=floor_value)
    
    ax.plot(years_fit, cost_fit_mean, "b-", linewidth=2, 
            label="Log-linear fit (2015-2022)", zorder=3)
    ax.fill_between(years_fit, cost_fit_lo, cost_fit_hi,
                    alpha=0.2, color="blue", label="95% Prediction Interval", zorder=2)
    
    # Forecasts (2023-2035) - start from 2023 to connect smoothly
    if df_forecast is not None:
        # Include 2023 in forecast if available, otherwise start from first available year
        forecast_start_year = max(2023, df_recent["year"].max() + 1)
        forecast_years = df_forecast[df_forecast["year"] >= forecast_start_year]
        if len(forecast_years) > 0:
            # Connect fit line to forecast at 2023
            years_connect = np.array([2022, forecast_start_year])
            cost_connect_mean, cost_connect_lo, cost_connect_hi = forecast_func(years_connect, floor=floor_value)
            ax.plot(years_connect, cost_connect_mean, "b-", linewidth=2, zorder=3, alpha=0.5)
            
            ax.plot(forecast_years["year"], forecast_years["cost_per_genome_usd_mean"],
                    "g--", linewidth=2, label=f"Forecast mean ({forecast_start_year}-2035)", zorder=4)
            ax.fill_between(
                forecast_years["year"],
                forecast_years["cost_per_genome_usd_lo"],
                forecast_years["cost_per_genome_usd_hi"],
                alpha=0.2, color="green", label="95% Forecast Interval (lower bound floored)", zorder=1
            )
    
    # Vertical line at 2022 separating data and forecast
    ax.axvline(x=2022, color="gray", linestyle="--", linewidth=1.5, alpha=0.7,
               label="Data/Forecast boundary", zorder=1)
    
    # Add floor line annotation
    ax.axhline(y=floor_value, color="red", linestyle=":", linewidth=1, alpha=0.5,
               label=f"Floor: ${floor_value:,.0f} (2022 cost / 3)", zorder=1)
    
    ax.set_xlabel("Year", fontsize=12)
    ax.set_ylabel("Cost per genome (USD)", fontsize=12)
    
    # Title with model assumptions
    title = f"Sequencing Cost Model: Fit on {min_year}-2022, Forecast 2023-2035\n"
    title += "Assumes continued exponential decline at recent (flatter) rate, with soft floor on lower bound"
    ax.set_title(title, fontsize=13)
    
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3, which="both")
    ax.legend(loc="best", fontsize=9)
    
    plt.tight_layout()
    fig.savefig(figdir / "sequencing_cost_model_fit.png", dpi=300, bbox_inches="tight")
    print(f"Saved model fit plot to {figdir / 'sequencing_cost_model_fit.png'}")
    plt.close()


def main():
    """Main function to fit models and generate forecasts."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Fit sequencing cost models from OWID data")
    parser.add_argument(
        "--data-file",
        type=str,
        default=None,
        help="Path to local OWID CSV file (if not provided, will try to download)"
    )
    parser.add_argument(
        "--min-year",
        type=int,
        default=2015,
        help="Minimum year for recent regime (default 2015)"
    )
    parser.add_argument(
        "--genomes-per-billion",
        type=float,
        default=1.7,
        help="Genomes per billion reads (default 1.7)"
    )
    parser.add_argument(
        "--fx-rate",
        type=float,
        default=0.79,
        help="USD to GBP exchange rate (default 0.79)"
    )
    parser.add_argument(
        "--forecast-years",
        type=str,
        default="2023-2035",
        help="Years to forecast, e.g., '2023-2035' or '2023,2025,2030,2035'"
    )
    args = parser.parse_args()
    
    # Load data
    if args.data_file:
        data_path = Path(args.data_file)
        if not data_path.exists():
            print(f"ERROR: Data file not found: {args.data_file}")
            return
        print(f"Loading data from {args.data_file}...")
        df = load_owid_data(args.data_file)
    else:
        # Use default location
        default_path = Path("data/owid_sequencing_cost.csv")
        if not default_path.exists():
            print(f"ERROR: Data file not found: {default_path}")
            print(f"Please ensure the OWID data file exists at: {default_path.absolute()}")
            return
        print(f"Loading data from {default_path}...")
        df = load_owid_data(str(default_path))
    
    # Fit models
    model_results = fit_cost_models(df, min_year=args.min_year)
    
    # Parse forecast years - start from 2023 to connect smoothly with data
    if "-" in args.forecast_years:
        start, end = map(int, args.forecast_years.split("-"))
        # Ensure we start from at least 2023
        start = max(2023, start)
        forecast_years = np.arange(start, end + 1)
    else:
        forecast_years = np.array([int(y) for y in args.forecast_years.split(",")])
        # Ensure 2023 is included if not already
        if 2023 not in forecast_years and forecast_years.min() > 2023:
            forecast_years = np.concatenate([[2023], forecast_years[forecast_years >= 2023]])
    
    # Generate forecasts
    df_forecast = generate_cost_forecasts(
        model_results,
        forecast_years,
        genomes_per_billion_reads=args.genomes_per_billion,
        usd_to_gbp_rate=args.fx_rate
    )
    
    # Save forecasts
    output_file = Path("data/sequencing_cost_forecasts.csv")
    output_file.parent.mkdir(exist_ok=True)
    df_forecast.to_csv(output_file, index=False)
    print(f"\nSaved forecasts to {output_file}")
    
    # Print summary
    print("\n" + "=" * 70)
    print("Cost Forecasts (GBP per billion reads)")
    print("=" * 70)
    print(df_forecast[["year", "seq_cost_per_billion_£_mean", 
                      "seq_cost_per_billion_£_lo", "seq_cost_per_billion_£_hi"]].to_string(index=False))
    
    # Plot
    plot_model_fit(model_results, df_forecast)
    
    return model_results, df_forecast


if __name__ == "__main__":
    main()
