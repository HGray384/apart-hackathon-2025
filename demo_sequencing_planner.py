#!/usr/bin/env python3
"""
Comprehensive demo script for sequencing depth planning.

Shows:
- Histograms of RA_1pct per class
- Planning for different scenarios
- Detection probability curves
- Cost analysis

Usage:
    python demo_sequencing_planner.py [--fast] [--no-cache]
    
Options:
    --fast: Use reduced Monte Carlo samples for faster execution
    --no-cache: Disable caching of RA samples and class priors
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pickle
import hashlib
import argparse
from pathlib import Path
from scipy.interpolate import interp1d
from sequencing_design import (
    load_ra_data,
    build_class_priors,
    plan_depth_for_class,
    sample_n_distribution,
    scale_RA_to_incidence,
    sample_unknown_RA,
    make_cost_params_2025,
    cost_per_sample,
    annual_cost_per_site,
    make_cost_params_for_year,
    annual_cost_per_site_year,
    format_reads_scientific,
)


# Cache directory for RA samples
CACHE_DIR = Path("cache")
CACHE_DIR.mkdir(exist_ok=True)


def get_cache_key(class_name: str, I_star: float, mixture_weights: dict = None, M_total: int = None) -> str:
    """
    Generate a cache key for RA samples based on parameters.
    
    Parameters:
    -----------
    class_name : str
        Class name or "unknown"
    I_star : float
        Target incidence
    mixture_weights : dict, optional
        Mixture weights for unknown class
    M_total : int, optional
        Number of samples for unknown class
    
    Returns:
    --------
    str
        Cache key (filename-safe)
    """
    key_parts = [class_name, f"I{I_star:.6f}"]
    if mixture_weights:
        # Create a deterministic string from sorted weights
        weights_str = "_".join(f"{k}:{v:.6f}" for k, v in sorted(mixture_weights.items()))
        key_parts.append(f"W{hashlib.md5(weights_str.encode()).hexdigest()[:8]}")
    if M_total:
        key_parts.append(f"M{M_total}")
    
    key = "_".join(key_parts)
    # Make filename-safe
    key = key.replace("/", "_").replace("\\", "_")
    return key


def load_cached_ra_samples(
    class_name: str,
    I_star: float,
    class_priors: dict,
    mixture_weights: dict = None,
    M_total: int = 1000,
    random_state: int = 42,
    use_cache: bool = True,
) -> np.ndarray:
    """
    Load or generate RA samples with caching.
    
    Parameters:
    -----------
    class_name : str
        Class name or "unknown"
    I_star : float
        Target incidence
    class_priors : dict
        Class priors dictionary
    mixture_weights : dict, optional
        Mixture weights for unknown class
    M_total : int
        Number of samples for unknown class
    random_state : int
        Random seed
    use_cache : bool
        Whether to use cache (default True)
    
    Returns:
    --------
    np.ndarray
        RA samples
    """
    cache_key = get_cache_key(class_name, I_star, mixture_weights, M_total)
    cache_file = CACHE_DIR / f"ra_samples_{cache_key}.pkl"
    
    # Try to load from cache
    if use_cache and cache_file.exists():
        print(f"    Loading RA samples from cache: {cache_file.name}")
        with open(cache_file, "rb") as f:
            cached_data = pickle.load(f)
            # Verify parameters match
            if (cached_data["class_name"] == class_name and
                cached_data["I_star"] == I_star and
                cached_data["mixture_weights"] == mixture_weights and
                cached_data["M_total"] == M_total):
                return cached_data["RA_samples"]
            else:
                print(f"    Cache parameters don't match, regenerating...")
    
    # Generate samples
    print(f"    Generating RA samples (this may take a moment)...")
    if class_name == "unknown":
        RA_samples = sample_unknown_RA(
            class_priors=class_priors,
            weights=mixture_weights,
            I_star=I_star,
            M_total=M_total,
            random_state=random_state,
        )
    else:
        if class_name not in class_priors:
            raise ValueError(
                f"Class '{class_name}' not found. Available classes: {list(class_priors.keys())}"
            )
        RA_samples = scale_RA_to_incidence(class_priors[class_name], I_star)
        # Use subset if too large for performance
        if len(RA_samples) > 10000:
            rng = np.random.default_rng(random_state)
            RA_samples = rng.choice(RA_samples, size=10000, replace=False)
    
    # Save to cache
    if use_cache:
        print(f"    Saving RA samples to cache: {cache_file.name}")
        with open(cache_file, "wb") as f:
            pickle.dump({
                "class_name": class_name,
                "I_star": I_star,
                "mixture_weights": mixture_weights,
                "M_total": M_total,
                "RA_samples": RA_samples,
            }, f)
    
    return RA_samples


def load_cached_class_priors(
    data_filepath: str = "data/ra_1pct_posterior_draws.csv",
    use_cache: bool = True,
) -> dict:
    """
    Load or build class priors with caching.
    
    Parameters:
    -----------
    data_filepath : str
        Path to RA data CSV
    use_cache : bool
        Whether to use cache (default True)
    
    Returns:
    --------
    dict
        Class priors dictionary
    """
    cache_file = CACHE_DIR / "class_priors.pkl"
    
    # Try to load from cache
    if use_cache and cache_file.exists():
        # Check if data file is newer than cache
        data_path = Path(data_filepath)
        if data_path.exists():
            data_mtime = data_path.stat().st_mtime
            cache_mtime = cache_file.stat().st_mtime
            if cache_mtime > data_mtime:
                print(f"Loading class priors from cache: {cache_file}")
                with open(cache_file, "rb") as f:
                    return pickle.load(f)
    
    # Build priors
    print(f"Building class priors from {data_filepath}...")
    df = load_ra_data(data_filepath)
    class_priors = build_class_priors(df)
    
    # Save to cache
    if use_cache:
        print(f"Saving class priors to cache: {cache_file}")
        with open(cache_file, "wb") as f:
            pickle.dump(class_priors, f)
    
    return class_priors


def format_reads_scientific(n: int) -> str:
    """
    Format a large number in scientific notation like '1.11 x 10^11'.
    
    Parameters:
    -----------
    n : int
        Number to format
    
    Returns:
    --------
    str
        Formatted string in scientific notation
    """
    if n is None:
        return "N/A"
    if n < 1000:
        return str(n)
    
    # Convert to scientific notation
    exp = int(np.floor(np.log10(n)))
    mantissa = n / (10 ** exp)
    
    # Format with 2 decimal places
    return f"{mantissa:.2f} × 10^{exp}"


def plot_ra_histograms(df: pd.DataFrame, figdir: Path = Path("fig")):
    """Plot histograms of RA_1pct per class."""
    figdir.mkdir(exist_ok=True)
    
    class_priors = build_class_priors(df)
    
    fig, axes = plt.subplots(1, len(class_priors), figsize=(5 * len(class_priors), 4))
    if len(class_priors) == 1:
        axes = [axes]
    
    for idx, (class_id, ra_draws) in enumerate(sorted(class_priors.items())):
        ax = axes[idx]
        
        # Use log-spaced bins
        ra_positive = ra_draws[ra_draws > 0]
        if len(ra_positive) > 0:
            min_val = np.min(ra_positive)
            max_val = np.max(ra_positive)
            bins = np.logspace(np.log10(min_val), np.log10(max_val), 50)
            
            ax.hist(
                ra_draws,
                bins=bins,
                alpha=0.7,
                edgecolor="black",
                linewidth=0.5,
                density=True,
            )
            ax.set_xscale("log")
            ax.set_xlabel("RA_1pct (relative abundance at 1% incidence)")
            ax.set_ylabel("Density")
            ax.set_title(f"{class_id}\n(n={len(ra_draws):,} draws)")
            ax.grid(True, alpha=0.3)
        else:
            ax.text(0.5, 0.5, "No positive values", ha="center", va="center")
    
    plt.tight_layout()
    fig.savefig(figdir / "ra_histograms_by_class.png", dpi=300, bbox_inches="tight")
    print(f"Saved histogram to {figdir / 'ra_histograms_by_class.png'}")
    plt.close()


def plot_detection_curve(
    result: dict,
    RA_samples: np.ndarray = None,
    K_inner: int = 200,
    num_grid_plot: int = 20,
    figdir: Path = Path("fig"),
    class_name: str = None,
):
    """Plot P_det(n) vs n for a given class, with both expectation and sampling approaches."""
    from sequencing_design import detection_prob_given_R
    
    figdir.mkdir(exist_ok=True)
    
    n_grid = np.array(result["n_grid"])
    p_det_grid = np.array(result["p_det_grid"])
    
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    
    # Plot expectation approach (mean)
    ax.plot(n_grid, p_det_grid, "o-", linewidth=2, markersize=6, 
            color="blue", alpha=0.7, label="P_det(n) mean (expectation approach)")
    ax.axhline(y=result["gamma"], color="r", linestyle="--", linewidth=2, 
              label=f"Target (γ={result['gamma']})")
    
    # If RA_samples provided, compute and plot percentiles (sampling approach)
    p_det_percentiles = None
    if RA_samples is not None and len(RA_samples) > 0:
        # Use a subset of n_grid for percentile computation to save time
        if len(n_grid) > num_grid_plot:
            # Select evenly spaced indices
            indices = np.linspace(0, len(n_grid) - 1, num_grid_plot, dtype=int)
            n_grid_percentiles = n_grid[indices]
        else:
            n_grid_percentiles = n_grid
        
        print(f"    Computing P_det(n, R) percentiles for {len(n_grid_percentiles)} n values (using {len(RA_samples)} RA samples)...")
        p_det_percentiles = {"5th": [], "50th": [], "95th": []}
        
        for i, n_val in enumerate(n_grid_percentiles):
            if (i + 1) % max(1, len(n_grid_percentiles) // 10) == 0:
                print(f"      Progress: {i+1}/{len(n_grid_percentiles)}")
            
            # For each RA sample, compute P_det(n, R)
            p_det_per_ra = []
            for R in RA_samples:
                p_det = detection_prob_given_R(
                    R=float(R),
                    n=int(n_val),
                    T=result["T"],
                    sigma_log=result["sigma_log"],
                    K_inner=K_inner,
                    random_state=42,
                )
                p_det_per_ra.append(p_det)
            
            p_det_per_ra = np.array(p_det_per_ra)
            
            # Compute percentiles
            p_det_percentiles["5th"].append(np.percentile(p_det_per_ra, 5))
            p_det_percentiles["50th"].append(np.percentile(p_det_per_ra, 50))
            p_det_percentiles["95th"].append(np.percentile(p_det_per_ra, 95))
        
        # Plot percentile curves (interpolate to full grid for smooth plotting)
        if len(n_grid_percentiles) < len(n_grid):
            # Interpolate percentiles to full grid for smooth curves
            p_det_percentiles_interp = {}
            for key in ["5th", "50th", "95th"]:
                f = interp1d(n_grid_percentiles, p_det_percentiles[key], 
                           kind='linear', fill_value='extrapolate')
                p_det_percentiles_interp[key] = f(n_grid)
        else:
            p_det_percentiles_interp = p_det_percentiles
        
        # Plot percentile curves
        ax.plot(n_grid, p_det_percentiles_interp["50th"], "-", linewidth=2, color="purple",
               label="P_det(n) median (50th percentile)")
        ax.plot(n_grid, p_det_percentiles_interp["5th"], "--", linewidth=2, color="orange",
               label="P_det(n) 5th percentile")
        ax.plot(n_grid, p_det_percentiles_interp["95th"], "--", linewidth=2, color="orange",
               label="P_det(n) 95th percentile")
        
        # Fill the region between 5th and 95th percentiles
        ax.fill_between(n_grid, p_det_percentiles_interp["5th"], p_det_percentiles_interp["95th"],
                       alpha=0.2, color="orange", label="90% Credible Interval")
        
        # Update p_det_percentiles for scaling
        p_det_percentiles = p_det_percentiles_interp
    
    if result["n_recommended"] is not None:
        n_formatted = format_reads_scientific(result['n_recommended'])
        ax.axvline(
            x=result["n_recommended"],
            color="g",
            linestyle="--",
            linewidth=2,
            label=f"Recommended n={n_formatted}",
        )
        ax.plot(
            result["n_recommended"],
            result["p_det_at_n"],
            "go",
            markersize=10,
            label=f"P_det={result['p_det_at_n']:.4f}",
        )
    
    ax.set_xscale("log")
    
    # Auto-scale x-axis to interesting range - ensure we see all points including endpoints
    x_min = n_grid[0]
    x_max = n_grid[-1]
    if result["n_recommended"] is not None:
        x_max = max(x_max, result["n_recommended"] * 1.15)  # Include recommended n with padding
    # Add padding on log scale to ensure endpoints are visible
    x_min = x_min / 1.3  # More padding to see first point
    x_max = x_max * 1.3  # More padding to see last point
    ax.set_xlim(x_min, x_max)
    
    # Auto-scale y-axis to interesting range - ensure we see all curves including where they cross 0
    all_y_values = list(p_det_grid)  # Include all grid points
    all_y_values.append(result["gamma"])
    if result.get("p_det_at_n"):
        all_y_values.append(result["p_det_at_n"])
    # Include percentile values if computed
    if p_det_percentiles is not None:
        all_y_values.extend(p_det_percentiles["5th"])
        all_y_values.extend(p_det_percentiles["50th"])
        all_y_values.extend(p_det_percentiles["95th"])
    
    # Find actual min/max including all curve points
    y_data_min = min(all_y_values)
    y_data_max = max(all_y_values)
    
    # Always include 0 to see where curves start/cross, and ensure we see the full range
    # Check if any values are near 0 (to see where curves cross)
    has_near_zero = any(v < 0.05 for v in all_y_values)
    y_min = -0.02 if has_near_zero else min(0, y_data_min * 0.95)
    y_max = min(1.02, y_data_max * 1.05) if y_data_max < 1 else min(1.05, y_data_max * 1.02)
    
    # Add padding to ensure endpoints are visible
    y_range = y_max - y_min
    if y_range > 0:
        y_min = max(-0.05, y_min - y_range * 0.08)  # More padding to see crossing
        y_max = min(1.05, y_max + y_range * 0.08)  # More padding to see endpoints
    
    ax.set_ylim(y_min, y_max)
    
    ax.set_xlabel("Sequencing depth n (total reads)", fontsize=12)
    ax.set_ylabel("Detection probability P_det(n)", fontsize=12)
    
    title = f"Detection Probability Curve"
    if class_name:
        title += f"\n{class_name}"
    if result["I_star"]:
        title += f", I*={result['I_star']:.1%}"
    ax.set_title(title, fontsize=14)
    
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=9)
    
    plt.tight_layout()
    
    filename = f"detection_curve_{class_name or 'unknown'}.png"
    fig.savefig(figdir / filename, dpi=300, bbox_inches="tight")
    print(f"Saved detection curve to {figdir / filename}")
    plt.close()


def plot_n_distribution(
    n_dist: dict,
    result: dict,
    RA_samples: np.ndarray,
    K_inner: int = 200,
    num_grid_plot: int = 20,
    figdir: Path = Path("fig"),
    class_name: str = None,
):
    """Plot P_det(n) curves showing percentiles across RA uncertainty."""
    from sequencing_design import detection_prob_given_R
    
    figdir.mkdir(exist_ok=True)
    
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    
    # Plot the detection probability curve from expectation approach (mean)
    if "n_grid" in result and "p_det_grid" in result:
        n_grid = np.array(result["n_grid"])
        p_det_grid = np.array(result["p_det_grid"])
        ax.plot(n_grid, p_det_grid, "o-", linewidth=2, markersize=6, 
                color="blue", alpha=0.7, label="P_det(n) mean (expectation approach)")
        ax.axhline(y=result["gamma"], color="r", linestyle="--", linewidth=2, 
                  label=f"Target (γ={result['gamma']})")
    else:
        n_grid = None
    
    # For each n in the grid, compute P_det(n, R) for each RA sample
    # Then compute percentiles across RA uncertainty
    if "n_grid" in result:
        n_grid_full = np.array(result["n_grid"])
        # Use subset of grid for computation
        if len(n_grid_full) > num_grid_plot:
            indices = np.linspace(0, len(n_grid_full) - 1, num_grid_plot, dtype=int)
            n_grid_plot = n_grid_full[indices]
        else:
            n_grid_plot = n_grid_full
    else:
        # Create a grid if not available
        n_min = min(n_dist["ci_lower"], result.get("n_recommended", 1e6) if result.get("n_recommended") else 1e6)
        n_max = max(n_dist["ci_upper"], result.get("n_recommended", 1e10) if result.get("n_recommended") else 1e10)
        n_grid_plot = np.logspace(np.log10(n_min), np.log10(n_max), num_grid_plot).astype(int)
        n_grid_full = n_grid_plot
    
    print(f"    Computing P_det(n, R) percentiles for {len(n_grid_plot)} n values (using {len(RA_samples)} RA samples)...")
    p_det_percentiles = {"5th": [], "50th": [], "95th": []}
    
    for i, n_val in enumerate(n_grid_plot):
        if (i + 1) % max(1, len(n_grid_plot) // 10) == 0:
            print(f"      Progress: {i+1}/{len(n_grid_plot)}")
        
        # For each RA sample, compute P_det(n, R)
        p_det_per_ra = []
        for R in RA_samples:
            p_det = detection_prob_given_R(
                R=float(R),
                n=int(n_val),
                T=result["T"],
                sigma_log=result["sigma_log"],
                K_inner=K_inner,
                random_state=42,
            )
            p_det_per_ra.append(p_det)
        
        p_det_per_ra = np.array(p_det_per_ra)
        
        # Compute percentiles
        p_det_percentiles["5th"].append(np.percentile(p_det_per_ra, 5))
        p_det_percentiles["50th"].append(np.percentile(p_det_per_ra, 50))
        p_det_percentiles["95th"].append(np.percentile(p_det_per_ra, 95))
    
    # Interpolate to full grid if needed
    if len(n_grid_plot) < len(n_grid_full):
        p_det_percentiles_interp = {}
        for key in ["5th", "50th", "95th"]:
            f = interp1d(n_grid_plot, p_det_percentiles[key], 
                       kind='linear', fill_value='extrapolate')
            p_det_percentiles_interp[key] = f(n_grid_full)
        p_det_percentiles = p_det_percentiles_interp
        n_grid_plot = n_grid_full
    
    # Plot percentile curves
    ax.plot(n_grid_plot, p_det_percentiles["50th"], "-", linewidth=2, color="purple",
           label="P_det(n) median (50th percentile)")
    ax.plot(n_grid_plot, p_det_percentiles["5th"], "--", linewidth=2, color="orange",
           label="P_det(n) 5th percentile")
    ax.plot(n_grid_plot, p_det_percentiles["95th"], "--", linewidth=2, color="orange",
           label="P_det(n) 95th percentile")
    
    # Fill the region between 5th and 95th percentiles
    ax.fill_between(n_grid_plot, p_det_percentiles["5th"], p_det_percentiles["95th"],
                   alpha=0.2, color="orange", label="90% Credible Interval")
    
    # If we have the recommended n from expectation approach, show it
    if result.get("n_recommended") is not None:
        n_formatted = format_reads_scientific(result['n_recommended'])
        ax.axvline(
            x=result["n_recommended"],
            color="cyan",
            linestyle=":",
            linewidth=2,
            label=f"Expected n: {n_formatted}",
        )
        if result.get("p_det_at_n") is not None:
            ax.plot(result["n_recommended"], result["p_det_at_n"], "co", markersize=10)
    
    ax.set_xscale("log")
    
    # Auto-scale x-axis to interesting range - ensure we see all points including endpoints
    x_min = n_grid_plot[0]
    x_max = n_grid_plot[-1]
    if result.get("n_recommended") is not None:
        x_max = max(x_max, result["n_recommended"] * 1.15)
    # Add padding on log scale to ensure endpoints are visible
    x_min = x_min / 1.3  # More padding to see first point
    x_max = x_max * 1.3  # More padding to see last point
    ax.set_xlim(x_min, x_max)
    
    # Auto-scale y-axis to interesting range - ensure we see all curves including where they cross 0
    all_y_values = []
    if "p_det_grid" in result:
        all_y_values.extend(result["p_det_grid"])  # Include all grid points
    all_y_values.extend(p_det_percentiles["5th"])
    all_y_values.extend(p_det_percentiles["50th"])
    all_y_values.extend(p_det_percentiles["95th"])
    all_y_values.append(result["gamma"])
    if result.get("p_det_at_n"):
        all_y_values.append(result["p_det_at_n"])
    
    # Find actual min/max including all curve points
    y_data_min = min(all_y_values)
    y_data_max = max(all_y_values)
    
    # Always include 0 to see where curves start/cross, and ensure we see the full range
    # Check if any values are near 0 (to see where curves cross)
    has_near_zero = any(v < 0.05 for v in all_y_values)
    y_min = -0.02 if has_near_zero else min(0, y_data_min * 0.95)
    y_max = min(1.02, y_data_max * 1.05) if y_data_max < 1 else min(1.05, y_data_max * 1.02)
    
    # Add padding to ensure endpoints are visible
    y_range = y_max - y_min
    if y_range > 0:
        y_min = max(-0.05, y_min - y_range * 0.08)  # More padding to see crossing
        y_max = min(1.05, y_max + y_range * 0.08)  # More padding to see endpoints
    
    ax.set_ylim(y_min, y_max)
    
    ax.set_xlabel("Sequencing depth n (total reads)", fontsize=12)
    ax.set_ylabel("Detection probability P_det(n)", fontsize=12)
    
    title = f"Sequencing Depth: Expectation vs Sampling Approach"
    if class_name:
        title += f"\n{class_name}"
    if result.get("I_star"):
        title += f", I*={result['I_star']:.1%}"
    ax.set_title(title, fontsize=14)
    
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=9)
    
    plt.tight_layout()
    
    filename = f"n_distribution_{class_name or 'unknown'}.png"
    fig.savefig(figdir / filename, dpi=300, bbox_inches="tight")
    print(f"Saved n distribution plot to {figdir / filename}")
    plt.close()


def plot_cumulative_detection(
    result: dict,
    RA_samples: np.ndarray,
    num_weeks: int = 4,
    K_inner: int = 200,
    num_grid_plot: int = 20,
    figdir: Path = Path("fig"),
    class_name: str = None,
):
    """Plot cumulative detection probability over num_weeks."""
    from sequencing_design import (
        detection_prob_over_RA,
        detection_prob_given_R,
        cumulative_detection_prob_over_RA,
    )
    
    figdir.mkdir(exist_ok=True)
    
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    
    # For cumulative probability, we need much lower n values
    # If we want gamma cumulative over num_weeks, we need:
    # gamma = 1 - (1 - p_single)^num_weeks
    # So: p_single = 1 - (1 - gamma)^(1/num_weeks)
    # This is much lower than gamma, so n should be much lower
    
    # Calculate what single-week P_det we need for target cumulative
    gamma = result["gamma"]
    p_single_target = 1.0 - (1.0 - gamma) ** (1.0 / num_weeks)
    
    # Use a much lower n_grid range - start from a lower minimum
    # If single-week n_recommended exists, use a fraction of it
    if result.get("n_recommended") is not None:
        # For cumulative, we typically need much less n
        # Rough estimate: if single-week needs n for p=0.9, cumulative needs n for p≈0.44
        # This is roughly 1/10 to 1/100 of the single-week n
        n_single = result["n_recommended"]
        n_min_cum = max(1e5, n_single // 100)  # Start much lower
        n_max_cum = n_single  # Don't go higher than single-week n
    else:
        # Use a lower default range for cumulative
        n_min_cum = 1e5
        n_max_cum = 1e9
    
    # Create a grid appropriate for cumulative probabilities
    n_grid_full = np.logspace(np.log10(n_min_cum), np.log10(n_max_cum), num_grid_plot).astype(int)
    n_grid_full = np.unique(n_grid_full)  # Remove duplicates
    
    # Use subset for computation
    if len(n_grid_full) > num_grid_plot:
        indices = np.linspace(0, len(n_grid_full) - 1, num_grid_plot, dtype=int)
        n_grid = n_grid_full[indices]
    else:
        n_grid = n_grid_full
    
    print(f"    Computing cumulative P_det over {num_weeks} weeks for {len(n_grid)} n values (using {len(RA_samples)} RA samples)...")
    print(f"    Using n range: {format_reads_scientific(n_min_cum)} to {format_reads_scientific(n_max_cum)}")
    print(f"    Target single-week P_det needed: {p_single_target:.4f} (for {gamma:.1%} cumulative over {num_weeks} weeks)")
    
    # For each n, compute p_cum for each RA sample, then aggregate
    # This ensures we apply the cumulative formula per-RA before taking mean/quantiles
    p_det_cumulative_mean = []
    p_det_cumulative_percentiles = {"5th": [], "50th": [], "95th": []}
    
    for i, n_val in enumerate(n_grid):
        if (i + 1) % max(1, len(n_grid) // 10) == 0:
            print(f"      Progress: {i+1}/{len(n_grid)}")
        
        # For each RA sample, compute p_single then p_cum
        p_cum_per_ra = []
        for R in RA_samples:
            # Single-week P_det for this R
            p_det_single = detection_prob_given_R(
                R=float(R),
                n=int(n_val),
                T=result["T"],
                sigma_log=result["sigma_log"],
                K_inner=K_inner,
                random_state=42,
            )
            # Cumulative over num_weeks: p_cum = 1 - (1 - p_single)^num_weeks
            p_cum = 1.0 - (1.0 - p_det_single) ** num_weeks
            p_cum_per_ra.append(p_cum)
        
        p_cum_per_ra = np.array(p_cum_per_ra)
        
        # Compute mean (expectation approach)
        p_det_cumulative_mean.append(float(np.mean(p_cum_per_ra)))
        
        # Compute percentiles (sampling approach)
        p_det_cumulative_percentiles["5th"].append(float(np.percentile(p_cum_per_ra, 5)))
        p_det_cumulative_percentiles["50th"].append(float(np.percentile(p_cum_per_ra, 50)))
        p_det_cumulative_percentiles["95th"].append(float(np.percentile(p_cum_per_ra, 95)))
    
    # Interpolate to full grid if needed
    if len(n_grid) < len(n_grid_full):
        p_det_cumulative_mean_interp = interp1d(n_grid, p_det_cumulative_mean, 
                                               kind='linear', fill_value='extrapolate')(n_grid_full)
        p_det_cumulative_percentiles_interp = {}
        for key in ["5th", "50th", "95th"]:
            f = interp1d(n_grid, p_det_cumulative_percentiles[key], 
                       kind='linear', fill_value='extrapolate')
            p_det_cumulative_percentiles_interp[key] = f(n_grid_full)
        p_det_cumulative_mean = p_det_cumulative_mean_interp
        p_det_cumulative_percentiles = p_det_cumulative_percentiles_interp
        n_grid = n_grid_full
    
    # Plot expectation approach (mean)
    ax.plot(n_grid, p_det_cumulative_mean, "o-", linewidth=2, markersize=6,
           color="blue", alpha=0.7, label=f"P_det_cumulative(n) mean ({num_weeks} weeks)")
    
    # Plot sampling approach percentiles
    ax.plot(n_grid, p_det_cumulative_percentiles["50th"], "-", linewidth=2, color="purple",
           label=f"P_det_cumulative(n) median (50th percentile)")
    ax.plot(n_grid, p_det_cumulative_percentiles["5th"], "--", linewidth=2, color="orange",
           label=f"P_det_cumulative(n) 5th percentile")
    ax.plot(n_grid, p_det_cumulative_percentiles["95th"], "--", linewidth=2, color="orange",
           label=f"P_det_cumulative(n) 95th percentile")
    
    # Fill the region between 5th and 95th percentiles
    ax.fill_between(n_grid, p_det_cumulative_percentiles["5th"], 
                   p_det_cumulative_percentiles["95th"],
                   alpha=0.2, color="orange", label="90% Credible Interval")
    
    # Add target line (same gamma)
    ax.axhline(y=result["gamma"], color="r", linestyle="--", linewidth=2,
              label=f"Target (γ={result['gamma']})")
    
    # Compute cumulative P_det at recommended n (if available) for both plotting and scaling
    p_cum_rec = None
    if result.get("n_recommended") is not None:
        n_formatted = format_reads_scientific(result['n_recommended'])
        # Compute cumulative P_det at recommended n
        p_cum_rec = cumulative_detection_prob_over_RA(
            RA_samples=RA_samples,
            n=result["n_recommended"],
            T=result["T"],
            num_weeks=num_weeks,
            sigma_log=result["sigma_log"],
            K_inner=1000,
            random_state=42,
        )
        ax.axvline(
            x=result["n_recommended"],
            color="cyan",
            linestyle=":",
            linewidth=2,
            label=f"Expected n: {n_formatted}",
        )
        ax.plot(result["n_recommended"], p_cum_rec, "co", markersize=10)
    
    ax.set_xscale("log")
    
    # Auto-scale x-axis to interesting range - ensure we see all points including endpoints
    x_min = n_grid[0]
    x_max = n_grid[-1]
    if result.get("n_recommended") is not None:
        x_max = max(x_max, result["n_recommended"] * 1.15)
    # Add padding on log scale to ensure endpoints are visible
    x_min = x_min / 1.3  # More padding to see first point
    x_max = x_max * 1.3  # More padding to see last point
    ax.set_xlim(x_min, x_max)
    
    # Auto-scale y-axis to interesting range - ensure we see all curves including where they cross 0
    all_y_values = list(p_det_cumulative_mean)  # Include all grid points
    all_y_values.extend(p_det_cumulative_percentiles["5th"])
    all_y_values.extend(p_det_cumulative_percentiles["50th"])
    all_y_values.extend(p_det_cumulative_percentiles["95th"])
    all_y_values.append(result["gamma"])
    if p_cum_rec is not None:
        all_y_values.append(p_cum_rec)
    
    # Find actual min/max including all curve points
    y_data_min = min(all_y_values)
    y_data_max = max(all_y_values)
    
    # Always include 0 to see where curves start/cross, and ensure we see the full range
    # Check if any values are near 0 (to see where curves cross)
    has_near_zero = any(v < 0.05 for v in all_y_values)
    y_min = -0.02 if has_near_zero else min(0, y_data_min * 0.95)
    y_max = min(1.02, y_data_max * 1.05) if y_data_max < 1 else min(1.05, y_data_max * 1.02)
    
    # Add padding to ensure endpoints are visible
    y_range = y_max - y_min
    if y_range > 0:
        y_min = max(-0.05, y_min - y_range * 0.08)  # More padding to see crossing
        y_max = min(1.05, y_max + y_range * 0.08)  # More padding to see endpoints
    
    ax.set_ylim(y_min, y_max)
    
    ax.set_xlabel("Sequencing depth n (total reads)", fontsize=12)
    ax.set_ylabel(f"Cumulative detection probability P_det_cumulative(n, {num_weeks} weeks)", fontsize=12)
    
    title = f"Cumulative Detection Probability over {num_weeks} Weeks"
    if class_name:
        title += f"\n{class_name}"
    if result.get("I_star"):
        title += f", I*={result['I_star']:.1%}"
    ax.set_title(title, fontsize=14)
    
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=9)
    
    plt.tight_layout()
    
    filename = f"cumulative_detection_{num_weeks}weeks_{class_name or 'unknown'}.png"
    fig.savefig(figdir / filename, dpi=300, bbox_inches="tight")
    print(f"Saved cumulative detection plot to {figdir / filename}")
    plt.close()


def plot_cost_forecast(
    result: dict,
    cost_params_2025,
    freq_per_week: float = 1.0,
    figdir: Path = Path("fig"),
    class_name: str = None,
):
    """
    Plot annual cost per site vs year for three forecast scenarios.
    
    Shows how costs change over time under optimistic (lower bound), baseline (mean), 
    and pessimistic (upper bound) scenarios. These represent uncertainty bounds from 
    OWID forecasts, not different decline rate assumptions.
    
    Uses OWID-based forecasts if available, otherwise falls back to exponential decline.
    Only plots from 2025 onwards.
    """
    from sequencing_design import make_cost_params_for_year, annual_cost_per_site_year, load_owid_forecasts
    
    if result.get("n_recommended") is None:
        print("    Skipping cost forecast plot: no n_recommended")
        return
    
    figdir.mkdir(exist_ok=True)
    
    n_recommended = result["n_recommended"]
    years = range(2025, 2036)  # 2025-2035 (only plot from 2025 onwards)
    
    # Check if OWID forecasts are available
    owid_forecasts = load_owid_forecasts()
    using_owid = owid_forecasts is not None
    
    scenarios = ["conservative", "baseline", "aggressive"]
    scenario_colors = {
        "conservative": "blue",
        "baseline": "green",
        "aggressive": "red",
    }
    
    if using_owid:
        scenario_labels = {
            "conservative": "Optimistic (OWID lower bound)",
            "baseline": "Baseline (OWID mean)",
            "aggressive": "Pessimistic (OWID upper bound)",
        }
    else:
        scenario_labels = {
            "conservative": "Optimistic (5%/year decline)",
            "baseline": "Baseline (10%/year decline)",
            "aggressive": "Pessimistic (15%/year decline)",
        }
    
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    # Calculate costs for all scenarios
    costs_by_scenario = {}
    for scenario in scenarios:
        annual_costs = []
        for year in years:
            cost_params_year = make_cost_params_for_year(
                year=year,
                scenario=scenario,
                base_cost_params_2025=cost_params_2025,
                proc_annual_decline=0.0,  # Flat processing cost
                use_owid_forecasts=using_owid,  # Use OWID if available
            )
            annual_cost = annual_cost_per_site_year(
                n=n_recommended,
                cost_params_year=cost_params_year,
                freq_per_week=freq_per_week,
            )
            annual_costs.append(annual_cost)
        costs_by_scenario[scenario] = annual_costs
    
    # Plot prediction interval (shaded region between optimistic and pessimistic)
    optimistic_costs = costs_by_scenario["conservative"]
    pessimistic_costs = costs_by_scenario["aggressive"]
    baseline_costs = costs_by_scenario["baseline"]
    
    ax.fill_between(
        years,
        optimistic_costs,
        pessimistic_costs,
        alpha=0.2,
        color="gray",
        label="95% Prediction Interval",
    )
    
    # Plot baseline (mean) as main line
    ax.plot(
        years,
        baseline_costs,
        marker="o",
        label=scenario_labels["baseline"],
        color=scenario_colors["baseline"],
        linewidth=2.5,
        markersize=6,
        zorder=3,
    )
    
    # Plot optimistic and pessimistic bounds as lighter lines
    ax.plot(
        years,
        optimistic_costs,
        linestyle="--",
        color=scenario_colors["conservative"],
        linewidth=1.5,
        alpha=0.6,
        label=scenario_labels["conservative"],
        zorder=2,
    )
    ax.plot(
        years,
        pessimistic_costs,
        linestyle="--",
        color=scenario_colors["aggressive"],
        linewidth=1.5,
        alpha=0.6,
        label=scenario_labels["aggressive"],
        zorder=2,
    )
    
    # Add 2025 cost as a horizontal reference line
    if result.get("annual_cost_per_site_2025"):
        ax.axhline(
            y=result["annual_cost_per_site_2025"],
            color="gray",
            linestyle="--",
            linewidth=1,
            alpha=0.5,
            label="2025 baseline",
        )
    
    # Add annotations for 2030 and 2035 (only for baseline/mean)
    cost_params_2030 = make_cost_params_for_year(
        2030, "baseline", cost_params_2025, 0.0, use_owid_forecasts=using_owid
    )
    cost_params_2035 = make_cost_params_for_year(
        2035, "baseline", cost_params_2025, 0.0, use_owid_forecasts=using_owid
    )
    cost_2030 = annual_cost_per_site_year(n_recommended, cost_params_2030, freq_per_week)
    cost_2035 = annual_cost_per_site_year(n_recommended, cost_params_2035, freq_per_week)
    
    # Add text annotations for baseline
    ax.annotate(
        f"2030: £{cost_2030:,.0f}",
        xy=(2030, cost_2030),
        xytext=(5, 5),
        textcoords="offset points",
        fontsize=8,
        alpha=0.7,
        color=scenario_colors["baseline"],
    )
    ax.annotate(
        f"2035: £{cost_2035:,.0f}",
        xy=(2035, cost_2035),
        xytext=(5, 5),
        textcoords="offset points",
        fontsize=8,
        alpha=0.7,
        color=scenario_colors["baseline"],
    )
    
    # Auto-scale axes to interesting range
    # X-axis: years (already set by plot)
    x_min = min(years) - 0.5
    x_max = max(years) + 0.5
    ax.set_xlim(x_min, x_max)
    
    # Y-axis: collect all cost values (including prediction interval bounds)
    all_costs = []
    all_costs.extend(optimistic_costs)
    all_costs.extend(pessimistic_costs)
    all_costs.extend(baseline_costs)
    if result.get("annual_cost_per_site_2025"):
        all_costs.append(result["annual_cost_per_site_2025"])
    
    y_min = min(all_costs) * 0.95
    y_max = max(all_costs) * 1.05
    ax.set_ylim(y_min, y_max)
    
    ax.set_xlabel("Year", fontsize=12)
    ax.set_ylabel("Annual cost per sentinel site (GBP)", fontsize=12)
    
    title = "Cost Forecast: Annual Cost per Site Over Time"
    if using_owid:
        title += " (OWID-based forecasts)"
    else:
        title += " (Exponential decline model)"
    if class_name:
        title += f"\n{class_name}"
    if result.get("I_star"):
        title += f", I*={result['I_star']:.1%}"
    n_formatted = format_reads_scientific(n_recommended)
    title += f"\nn={n_formatted} reads"
    ax.set_title(title, fontsize=14)
    
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=9)
    
    # Format y-axis as currency
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"£{x:,.0f}"))
    
    plt.tight_layout()
    
    filename = f"cost_forecast_{class_name or 'unknown'}.png"
    fig.savefig(figdir / filename, dpi=300, bbox_inches="tight")
    print(f"Saved cost forecast plot to {figdir / filename}")
    plt.close()


def plot_detection_trimmed_tail(
    result: dict,
    RA_samples: np.ndarray,
    num_weeks: int = 4,
    K_inner: int = 200,
    num_grid_plot: int = 20,
    figdir: Path = Path("fig"),
    class_name: str = None,
):
    """
    Plot cumulative detection probability with trimmed pathological tail.
    
    Uses only RA samples in the 10th-90th percentile range, flagging the worst 10%
    as "metagenomics-blind".
    """
    from sequencing_design import detection_prob_given_R
    
    figdir.mkdir(exist_ok=True)
    
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    
    # Filter RA samples to 10th-90th percentile range
    ra_10th = np.percentile(RA_samples, 10)
    ra_90th = np.percentile(RA_samples, 90)
    RA_filtered = RA_samples[(RA_samples >= ra_10th) & (RA_samples <= ra_90th)]
    
    print(f"    Using RA samples in 10th-90th percentile range: {len(RA_filtered)}/{len(RA_samples)} samples")
    print(f"    RA range: {ra_10th:.2e} to {ra_90th:.2e}")
    print(f"    Worst 10% (RA < {ra_10th:.2e}) flagged as metagenomics-blind")
    
    # Calculate what single-week P_det we need for target cumulative
    gamma = result["gamma"]
    p_single_target = 1.0 - (1.0 - gamma) ** (1.0 / num_weeks)
    
    # Use a lower n_grid range for cumulative probabilities
    if result.get("n_recommended") is not None:
        n_single = result["n_recommended"]
        n_min_cum = max(1e5, n_single // 100)
        n_max_cum = n_single
    else:
        n_min_cum = 1e5
        n_max_cum = 1e9
    
    # Create grid
    n_grid_full = np.logspace(np.log10(n_min_cum), np.log10(n_max_cum), num_grid_plot).astype(int)
    n_grid_full = np.unique(n_grid_full)
    
    if len(n_grid_full) > num_grid_plot:
        indices = np.linspace(0, len(n_grid_full) - 1, num_grid_plot, dtype=int)
        n_grid = n_grid_full[indices]
    else:
        n_grid = n_grid_full
    
    print(f"    Computing cumulative P_det over {num_weeks} weeks for {len(n_grid)} n values...")
    
    # Compute cumulative probabilities using filtered RA samples
    p_det_cumulative_mean = []
    p_det_cumulative_percentiles = {"10th": [], "50th": [], "90th": []}
    
    for i, n_val in enumerate(n_grid):
        if (i + 1) % max(1, len(n_grid) // 10) == 0:
            print(f"      Progress: {i+1}/{len(n_grid)}")
        
        # For each filtered RA sample, compute p_single then p_cum
        p_cum_per_ra = []
        for R in RA_filtered:
            p_det_single = detection_prob_given_R(
                R=float(R),
                n=int(n_val),
                T=result["T"],
                sigma_log=result["sigma_log"],
                K_inner=K_inner,
                random_state=42,
            )
            p_cum = 1.0 - (1.0 - p_det_single) ** num_weeks
            p_cum_per_ra.append(p_cum)
        
        p_cum_per_ra = np.array(p_cum_per_ra)
        
        # Compute mean and percentiles
        p_det_cumulative_mean.append(float(np.mean(p_cum_per_ra)))
        p_det_cumulative_percentiles["10th"].append(float(np.percentile(p_cum_per_ra, 10)))
        p_det_cumulative_percentiles["50th"].append(float(np.percentile(p_cum_per_ra, 50)))
        p_det_cumulative_percentiles["90th"].append(float(np.percentile(p_cum_per_ra, 90)))
    
    # Interpolate to full grid if needed
    if len(n_grid) < len(n_grid_full):
        p_det_cumulative_mean_interp = interp1d(n_grid, p_det_cumulative_mean, 
                                               kind='linear', fill_value='extrapolate')(n_grid_full)
        p_det_cumulative_percentiles_interp = {}
        for key in ["10th", "50th", "90th"]:
            f = interp1d(n_grid, p_det_cumulative_percentiles[key], 
                       kind='linear', fill_value='extrapolate')
            p_det_cumulative_percentiles_interp[key] = f(n_grid_full)
        p_det_cumulative_mean = p_det_cumulative_mean_interp
        p_det_cumulative_percentiles = p_det_cumulative_percentiles_interp
        n_grid = n_grid_full
    
    # Plot curves
    ax.plot(n_grid, p_det_cumulative_mean, "o-", linewidth=2, markersize=6,
           color="blue", alpha=0.7, label=f"P_det_cumulative(n) mean ({num_weeks} weeks)")
    ax.plot(n_grid, p_det_cumulative_percentiles["50th"], "-", linewidth=2, color="purple",
           label="P_det_cumulative(n) median (50th percentile)")
    ax.plot(n_grid, p_det_cumulative_percentiles["10th"], "--", linewidth=2, color="orange",
           label="P_det_cumulative(n) 10th percentile")
    ax.plot(n_grid, p_det_cumulative_percentiles["90th"], "--", linewidth=2, color="orange",
           label="P_det_cumulative(n) 90th percentile")
    
    # Fill the region between 10th and 90th percentiles
    ax.fill_between(n_grid, p_det_cumulative_percentiles["10th"], 
                   p_det_cumulative_percentiles["90th"],
                   alpha=0.2, color="orange", label="80% Credible Interval")
    
    # Add target line
    ax.axhline(y=gamma, color="r", linestyle="--", linewidth=2,
              label=f"Target (γ={gamma})")
    
    # Add annotation about trimmed tail
    ax.text(0.02, 0.02, 
           f"Using 10th-90th percentile RA range\n"
           f"Worst 10% (RA < {ra_10th:.2e}) flagged as metagenomics-blind",
           transform=ax.transAxes, fontsize=9,
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
           verticalalignment='bottom')
    
    ax.set_xscale("log")
    
    # Auto-scale x-axis to interesting range - ensure we see all points including endpoints
    x_min = n_grid[0]
    x_max = n_grid[-1]
    if result.get("n_recommended") is not None:
        x_max = max(x_max, result["n_recommended"] * 1.15)
    # Add padding on log scale to ensure endpoints are visible
    x_min = x_min / 1.3  # More padding to see first point
    x_max = x_max * 1.3  # More padding to see last point
    ax.set_xlim(x_min, x_max)
    
    all_y_values = list(p_det_cumulative_mean)  # Include all grid points
    all_y_values.extend(p_det_cumulative_percentiles["10th"])
    all_y_values.extend(p_det_cumulative_percentiles["50th"])
    all_y_values.extend(p_det_cumulative_percentiles["90th"])
    all_y_values.append(gamma)
    
    # Find actual min/max including all curve points
    y_data_min = min(all_y_values)
    y_data_max = max(all_y_values)
    
    # Always include 0 to see where curves start/cross, and ensure we see the full range
    # Check if any values are near 0 (to see where curves cross)
    has_near_zero = any(v < 0.05 for v in all_y_values)
    y_min = -0.02 if has_near_zero else min(0, y_data_min * 0.95)
    y_max = min(1.02, y_data_max * 1.05) if y_data_max < 1 else min(1.05, y_data_max * 1.02)
    
    # Add padding to ensure endpoints are visible
    y_range = y_max - y_min
    if y_range > 0:
        y_min = max(-0.05, y_min - y_range * 0.08)  # More padding to see crossing
        y_max = min(1.05, y_max + y_range * 0.08)  # More padding to see endpoints
    
    ax.set_ylim(y_min, y_max)
    
    ax.set_xlabel("Sequencing depth n (total reads)", fontsize=12)
    ax.set_ylabel(f"Cumulative detection probability P_det_cumulative(n, {num_weeks} weeks)", fontsize=12)
    
    title = f"Cumulative Detection Probability (Trimmed Tail: 10th-90th percentile RA)"
    if class_name:
        title += f"\n{class_name}"
    if result.get("I_star"):
        title += f", I*={result['I_star']:.1%}"
    ax.set_title(title, fontsize=14)
    
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=9)
    
    plt.tight_layout()
    
    filename = f"cumulative_detection_trimmed_{num_weeks}weeks_{class_name or 'unknown'}.png"
    fig.savefig(figdir / filename, dpi=300, bbox_inches="tight")
    print(f"Saved trimmed tail plot to {figdir / filename}")
    plt.close()


def plot_efficiency_frontier(
    result: dict,
    RA_samples: np.ndarray,
    cost_params_2025,
    num_weeks: int = 4,
    freq_per_week: float = 1.0,
    budget_per_site: float = 150_000,  # £150k per site
    K_inner: int = 200,
    num_grid: int = 30,
    figdir: Path = Path("fig"),
    class_name: str = None,
    show_ra_scenarios: bool = True,
):
    """
    Plot Cost-vs-Detection Efficiency Frontier.
    
    X-axis: Annual cost per sentinel site (log scale)
    Y-axis: 4-week cumulative detection probability
    
    Parameters:
    -----------
    result : dict
        Result dictionary from plan_depth_for_class
    RA_samples : np.ndarray
        RA samples for the class
    cost_params_2025 : CostParams2025
        Cost parameters for 2025
    num_weeks : int
        Number of weeks for cumulative detection (default 4)
    freq_per_week : float
        Samples per week (default 1.0)
    budget_per_site : float
        Budget line to mark (default £150k)
    K_inner : int
        Inner Monte Carlo samples (default 200)
    num_grid : int
        Number of n values to evaluate (default 30)
    figdir : Path
        Directory to save figure
    class_name : str
        Class name for filename
    show_ra_scenarios : bool
        If True, show curves for good/typical/bad RA scenarios
    """
    from sequencing_design import (
        cumulative_detection_prob_over_RA,
        detection_prob_given_R,
        annual_cost_per_site,
        format_reads_scientific,
    )
    
    figdir.mkdir(exist_ok=True)
    
    T = result["T"]
    sigma_log = result["sigma_log"]
    
    # Determine n grid range
    # For cumulative detection, we need much lower n values than single-week
    # Always start from a reasonable minimum to show the full efficiency curve
    n_min = 1e5  # Start from 100k reads (costs ~£7,800/year)
    
    if result.get("n_recommended") is not None:
        n_single = result["n_recommended"]
        # For cumulative, we typically need much less than single-week n
        # But extend a bit beyond to show the full curve
        n_max = min(n_single * 2, 1e15)  # Extend a bit beyond single-week n
    else:
        n_max = 1e12
    
    n_grid = np.logspace(np.log10(n_min), np.log10(n_max), num_grid).astype(int)
    n_grid = np.unique(n_grid)
    
    print(f"    Computing efficiency frontier for {len(n_grid)} n values...")
    
    # Compute for median/typical RA scenario
    costs = []
    p_det_4w = []
    
    for i, n_val in enumerate(n_grid):
        if (i + 1) % max(1, len(n_grid) // 10) == 0:
            print(f"      Progress: {i+1}/{len(n_grid)}")
        
        # Compute 4-week cumulative detection probability
        p_cum = cumulative_detection_prob_over_RA(
            RA_samples=RA_samples,
            n=int(n_val),
            T=T,
            num_weeks=num_weeks,
            sigma_log=sigma_log,
            K_inner=K_inner,
            random_state=42,
        )
        p_det_4w.append(p_cum)
        
        # Compute annual cost per site
        cost = annual_cost_per_site(
            n=int(n_val),
            cost_params=cost_params_2025,
            freq_per_week=freq_per_week,
        )
        costs.append(cost)
    
    costs = np.array(costs)
    p_det_4w = np.array(p_det_4w)
    
    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(10, 7))
    
    # Plot main curve (median/typical RA)
    ax.plot(
        costs,
        p_det_4w,
        linewidth=2.5,
        color="blue",
        label="Typical RA scenario",
        zorder=3,
    )
    
    # Optionally show good/typical/bad RA scenarios
    if show_ra_scenarios and len(RA_samples) > 10:
        # Compute percentiles of RA
        ra_10th = np.percentile(RA_samples, 10)  # Bad RA
        ra_50th = np.percentile(RA_samples, 50)  # Typical RA
        ra_90th = np.percentile(RA_samples, 90)  # Good RA
        
        # Compute curves for each RA scenario
        for ra_val, ra_label, color, alpha in [
            (ra_90th, "Good RA (90th percentile)", "green", 0.4),
            (ra_50th, "Typical RA (50th percentile)", "blue", 0.6),
            (ra_10th, "Bad RA (10th percentile)", "red", 0.4),
        ]:
            p_det_scenario = []
            for n_val in n_grid:
                # Single-week P_det for this RA
                p_single = detection_prob_given_R(
                    R=float(ra_val),
                    n=int(n_val),
                    T=T,
                    sigma_log=sigma_log,
                    K_inner=K_inner,
                    random_state=42,
                )
                # Cumulative over num_weeks
                p_cum = 1.0 - (1.0 - p_single) ** num_weeks
                p_det_scenario.append(p_cum)
            
            p_det_scenario = np.array(p_det_scenario)
            
            ax.plot(
                costs,
                p_det_scenario,
                linewidth=1.5,
                linestyle="--",
                color=color,
                alpha=alpha,
                label=ra_label,
                zorder=2,
            )
    
    # Find "sweet spot" where marginal gain flattens
    # Compute dP/dC (change in probability per change in cost)
    # Use log-space for cost to handle large ranges
    log_costs = np.log10(costs)
    dp_dlogc = np.gradient(p_det_4w, log_costs)
    
    # Find sweet spot: where marginal gain starts to flatten significantly
    # Look for the point where dP/dC drops to 50% of its maximum
    # This identifies where we're getting diminishing returns
    max_dp_dlogc = np.max(dp_dlogc)
    threshold = max_dp_dlogc * 0.3  # 30% of maximum efficiency
    
    # Find the first point (from left to right) where efficiency drops below threshold
    # but only if we're past the steep part of the curve (P_det > 0.5)
    sweet_spot_idx = None
    for i in range(len(dp_dlogc)):
        if p_det_4w[i] > 0.5 and dp_dlogc[i] < threshold:
            sweet_spot_idx = i
            break
    
    # If no point found, use the point of maximum efficiency
    if sweet_spot_idx is None:
        # Find point with maximum efficiency that's not at the very end
        valid_idx = np.where(p_det_4w < 0.99)[0]  # Exclude points at P_det = 1.0
        if len(valid_idx) > 0:
            max_eff_idx = valid_idx[np.argmax(dp_dlogc[valid_idx])]
            sweet_spot_idx = max_eff_idx
    
    if sweet_spot_idx is not None and sweet_spot_idx < len(costs):
        sweet_spot_cost = costs[sweet_spot_idx]
        sweet_spot_pdet = p_det_4w[sweet_spot_idx]
        sweet_spot_n = n_grid[sweet_spot_idx]
        
        ax.plot(
            sweet_spot_cost,
            sweet_spot_pdet,
            marker="*",
            markersize=20,
            color="orange",
            markeredgecolor="black",
            markeredgewidth=1,
            label=f"Sweet spot (n={format_reads_scientific(sweet_spot_n)})",
            zorder=5,
        )
        
        # Add annotation
        ax.annotate(
            f"Sweet spot\n£{sweet_spot_cost:,.0f}/site\nP_det={sweet_spot_pdet:.2f}",
            xy=(sweet_spot_cost, sweet_spot_pdet),
            xytext=(20, 20),
            textcoords="offset points",
            fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.7),
            arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0.2"),
        )
    
    # Mark budget line
    if budget_per_site > 0:
        ax.axvline(
            x=budget_per_site,
            color="purple",
            linestyle=":",
            linewidth=2,
            label=f"Budget: £{budget_per_site:,.0f}/site",
            zorder=4,
        )
        
        # Find intersection with curve by interpolation
        # Check if budget is within the cost range
        if budget_per_site >= costs.min() and budget_per_site <= costs.max():
            # Interpolate to find P_det at budget
            from scipy.interpolate import interp1d
            # Use log space for better interpolation
            log_costs_interp = np.log10(costs)
            f_interp = interp1d(log_costs_interp, p_det_4w, kind='linear', 
                               bounds_error=False, fill_value='extrapolate')
            budget_pdet = float(f_interp(np.log10(budget_per_site)))
            
            # Find corresponding n by inverting cost function
            # cost = 52 * (proc_cost + c_read * n)
            # n = (cost / 52 - proc_cost) / c_read
            from sequencing_design import cost_per_sample
            # Invert: n = (budget / 52 - proc_cost) / c_read
            cost_per_sample_budget = budget_per_site / 52.0
            budget_n = (cost_per_sample_budget - cost_params_2025.proc_cost) / cost_params_2025.c_read
            budget_n = max(0, int(budget_n))  # Ensure non-negative
            
            ax.plot(
                budget_per_site,
                budget_pdet,
                marker="o",
                markersize=12,
                color="purple",
                markeredgecolor="black",
                markeredgewidth=1,
                zorder=5,
            )
            
            ax.annotate(
                f"Budget intersection\nP_det={budget_pdet:.2f}\nn={format_reads_scientific(budget_n)}",
                xy=(budget_per_site, budget_pdet),
                xytext=(20, -30),
                textcoords="offset points",
                fontsize=9,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lavender", alpha=0.7),
                arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0.2"),
            )
        else:
            # Budget is outside the range, just mark the line
            ax.text(
                budget_per_site,
                0.95,
                f"Budget\n£{budget_per_site:,.0f}",
                ha="center",
                va="top",
                fontsize=9,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lavender", alpha=0.7),
                transform=ax.get_xaxis_transform(),
            )
    
    # Formatting
    ax.set_xscale("log")
    ax.set_xlabel("Annual Cost per Sentinel Site (GBP, log scale)", fontsize=12)
    ax.set_ylabel(f"{num_weeks}-Week Cumulative Detection Probability", fontsize=12)
    
    title = "Cost-vs-Detection Efficiency Frontier"
    if class_name:
        title += f"\n{class_name}"
    if result.get("I_star"):
        title += f", I*={result['I_star']:.1%}"
    ax.set_title(title, fontsize=14)
    
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)
    
    # Set y-axis limits
    ax.set_ylim(0, 1.05)
    
    # Save
    filename = f"efficiency_frontier_{class_name.replace(' ', '_') if class_name else 'unknown'}.png"
    filepath = figdir / filename
    plt.tight_layout()
    plt.savefig(filepath, dpi=300, bbox_inches="tight")
    print(f"    Saved efficiency frontier plot to {filepath}")
    plt.close()


def plot_uk_wide_cost_forecast(
    result: dict,
    cost_params_2025,
    freq_per_week: float = 1.0,
    num_stw: int = 302,
    num_sts: int = 197,
    figdir: Path = Path("fig"),
    class_name: str = None,
):
    """
    Plot UK-wide annual cost vs year for three forecast scenarios (10-year plan).
    
    Shows total annual cost for the UK-wide monitoring network (499 sites) over 10 years
    (2025-2035) under optimistic, baseline, and pessimistic scenarios.
    
    Uses the same sequencing depth (n_recommended) as the other forecasting plots.
    """
    from sequencing_design import (
        make_cost_params_for_year, 
        annual_cost_uk_wide_year, 
        load_owid_forecasts,
        UK_STW_COUNT,
        UK_STS_COUNT,
    )
    
    if result.get("n_recommended") is None:
        print("    Skipping UK-wide cost forecast plot: no n_recommended")
        return
    
    figdir.mkdir(exist_ok=True)
    
    n_recommended = result["n_recommended"]
    years = range(2025, 2036)  # 2025-2035 (10 years)
    
    # Check if OWID forecasts are available
    owid_forecasts = load_owid_forecasts()
    using_owid = owid_forecasts is not None
    
    scenarios = ["conservative", "baseline", "aggressive"]
    scenario_colors = {
        "conservative": "blue",
        "baseline": "green",
        "aggressive": "red",
    }
    
    if using_owid:
        scenario_labels = {
            "conservative": "Optimistic (OWID lower bound)",
            "baseline": "Baseline (OWID mean)",
            "aggressive": "Pessimistic (OWID upper bound)",
        }
    else:
        scenario_labels = {
            "conservative": "Optimistic (5%/year decline)",
            "baseline": "Baseline (10%/year decline)",
            "aggressive": "Pessimistic (15%/year decline)",
        }
    
    fig, ax = plt.subplots(1, 1, figsize=(12, 7))
    
    # Calculate costs for all scenarios
    costs_by_scenario = {}
    for scenario in scenarios:
        uk_wide_costs = []
        for year in years:
            cost_params_year = make_cost_params_for_year(
                year=year,
                scenario=scenario,
                base_cost_params_2025=cost_params_2025,
                proc_annual_decline=0.0,  # Flat processing cost
                use_owid_forecasts=using_owid,
            )
            uk_wide_cost = annual_cost_uk_wide_year(
                n=n_recommended,
                cost_params_year=cost_params_year,
                num_stw=num_stw,
                num_sts=num_sts,
                freq_per_week=freq_per_week,
            )
            uk_wide_costs.append(uk_wide_cost)
        costs_by_scenario[scenario] = uk_wide_costs
    
    # Plot prediction interval (shaded region between optimistic and pessimistic)
    optimistic_costs = costs_by_scenario["conservative"]
    pessimistic_costs = costs_by_scenario["aggressive"]
    baseline_costs = costs_by_scenario["baseline"]
    
    ax.fill_between(
        years,
        optimistic_costs,
        pessimistic_costs,
        alpha=0.2,
        color="gray",
        label="95% Prediction Interval",
    )
    
    # Plot baseline (mean) as main line
    ax.plot(
        years,
        baseline_costs,
        marker="o",
        label=scenario_labels["baseline"],
        color=scenario_colors["baseline"],
        linewidth=2.5,
        markersize=6,
        zorder=3,
    )
    
    # Plot optimistic and pessimistic bounds as lighter lines
    ax.plot(
        years,
        optimistic_costs,
        linestyle="--",
        color=scenario_colors["conservative"],
        linewidth=1.5,
        alpha=0.6,
        label=scenario_labels["conservative"],
        zorder=2,
    )
    ax.plot(
        years,
        pessimistic_costs,
        linestyle="--",
        color=scenario_colors["aggressive"],
        linewidth=1.5,
        alpha=0.6,
        label=scenario_labels["aggressive"],
        zorder=2,
    )
    
    # Add 2025 cost as a horizontal reference line
    cost_params_2025_scenario = make_cost_params_for_year(
        2025, "baseline", cost_params_2025, 0.0, use_owid_forecasts=using_owid
    )
    uk_wide_cost_2025 = annual_cost_uk_wide_year(
        n_recommended, cost_params_2025_scenario, num_stw, num_sts, freq_per_week
    )
    ax.axhline(
        y=uk_wide_cost_2025,
        color=scenario_colors["baseline"],
        linestyle="--",
        linewidth=1,
        alpha=0.5,
        label="2025 baseline",
    )
    
    # Add annotations for 2030 and 2035 (only for baseline/mean)
    cost_params_2030 = make_cost_params_for_year(
        2030, "baseline", cost_params_2025, 0.0, use_owid_forecasts=using_owid
    )
    cost_params_2035 = make_cost_params_for_year(
        2035, "baseline", cost_params_2025, 0.0, use_owid_forecasts=using_owid
    )
    cost_2030 = annual_cost_uk_wide_year(n_recommended, cost_params_2030, num_stw, num_sts, freq_per_week)
    cost_2035 = annual_cost_uk_wide_year(n_recommended, cost_params_2035, num_stw, num_sts, freq_per_week)
    
    # Add text annotations for baseline
    ax.annotate(
        f"2030: £{cost_2030/1e9:.2f}B",
        xy=(2030, cost_2030),
        xytext=(5, 5),
        textcoords="offset points",
        fontsize=8,
        alpha=0.7,
        color=scenario_colors["baseline"],
    )
    ax.annotate(
        f"2035: £{cost_2035/1e9:.2f}B",
        xy=(2035, cost_2035),
        xytext=(5, 5),
        textcoords="offset points",
        fontsize=8,
        alpha=0.7,
        color=scenario_colors["baseline"],
    )
    
    # Auto-scale axes to interesting range
    x_min = min(years) - 0.5
    x_max = max(years) + 0.5
    ax.set_xlim(x_min, x_max)
    
    # Y-axis: collect all cost values
    all_costs = []
    for scenario in scenarios:
        for year in years:
            cost_params_year = make_cost_params_for_year(
                year=year,
                scenario=scenario,
                base_cost_params_2025=cost_params_2025,
                proc_annual_decline=0.0,
                use_owid_forecasts=using_owid,
            )
            annual_cost = annual_cost_uk_wide_year(
                n=n_recommended,
                cost_params_year=cost_params_year,
                num_stw=num_stw,
                num_sts=num_sts,
                freq_per_week=freq_per_week,
            )
            all_costs.append(annual_cost)
    all_costs.append(uk_wide_cost_2025)
    
    y_min = min(all_costs) * 0.95
    y_max = max(all_costs) * 1.05
    ax.set_ylim(y_min, y_max)
    
    # Format y-axis as billions
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"£{x/1e9:.2f}B"))
    
    ax.set_xlabel("Year", fontsize=12)
    ax.set_ylabel("Annual UK-wide Cost (GBP)", fontsize=12)
    
    title = f"UK-wide 10-Year Cost Forecast"
    if class_name:
        title += f": {class_name}"
    title += f"\n{num_stw} STW + {num_sts} STS sites, n={format_reads_scientific(n_recommended)}"
    ax.set_title(title, fontsize=13, fontweight="bold")
    
    ax.legend(loc="best", fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Save figure
    if class_name:
        filename = f"uk_wide_cost_forecast_{class_name.replace(' ', '_')}.png"
    else:
        filename = "uk_wide_cost_forecast.png"
    filepath = figdir / filename
    plt.tight_layout()
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    print(f"    Saved: {filepath}")
    plt.close()


def plot_n_star_distribution(
    result: dict,
    RA_samples: np.ndarray,
    num_weeks: int = 4,
    gamma_cumulative: float = 0.9,
    K_inner: int = 200,
    figdir: Path = Path("fig"),
    class_name: str = None,
):
    """
    Plot distribution of n*(R) values needed for cumulative detection.
    
    For each RA sample R, finds n*(R) such that cumulative detection probability
    over num_weeks >= gamma_cumulative. Then shows quantiles (10th, 50th, 90th)
    of the n* distribution.
    
    This gives "good/typical/bad RA scenario → required depth" interpretation.
    """
    from sequencing_design import find_n_for_single_R
    
    figdir.mkdir(exist_ok=True)
    
    # Calculate required single-week P_det for target cumulative
    p_single_target = 1.0 - (1.0 - gamma_cumulative) ** (1.0 / num_weeks)
    
    print(f"    Finding n*(R) for each RA sample to achieve {gamma_cumulative:.1%} cumulative over {num_weeks} weeks")
    print(f"    Required single-week P_det: {p_single_target:.4f}")
    print(f"    Processing {len(RA_samples)} RA samples...")
    
    # For each RA sample, find n*(R)
    n_star_values = []
    failed_count = 0
    
    for i, R in enumerate(RA_samples):
        if (i + 1) % max(1, len(RA_samples) // 10) == 0:
            print(f"      Progress: {i+1}/{len(RA_samples)}")
        
        # Find n such that P_det_single(R, n) >= p_single_target
        n_star = find_n_for_single_R(
            R=float(R),
            T=result["T"],
            gamma=p_single_target,  # Target single-week probability
            sigma_log=result["sigma_log"],
            K_inner=K_inner,
            n_min_search=1000,
            initial_n_high=1_000_000_000,
            tolerance=1000,
            random_state=42,
        )
        
        # Filter out failures (very large n values)
        if n_star < 1e14:
            n_star_values.append(n_star)
        else:
            failed_count += 1
    
    if failed_count > 0:
        print(f"    Warning: {failed_count} RA samples failed to find n* within limits")
    
    n_star_values = np.array(n_star_values)
    
    if len(n_star_values) == 0:
        print("    ERROR: No valid n* values found. Cannot create plot.")
        return
    
    # Compute quantiles
    n_star_10th = np.percentile(n_star_values, 10)
    n_star_50th = np.percentile(n_star_values, 50)
    n_star_90th = np.percentile(n_star_values, 90)
    
    print(f"    n* distribution quantiles:")
    print(f"      10th percentile: {format_reads_scientific(int(n_star_10th))}")
    print(f"      50th percentile: {format_reads_scientific(int(n_star_50th))}")
    print(f"      90th percentile: {format_reads_scientific(int(n_star_90th))}")
    
    # Create plot - use ECDF for better visualization of skewed data
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    
    # Compute ECDF
    n_star_sorted = np.sort(n_star_values)
    ecdf_y = np.arange(1, len(n_star_sorted) + 1) / len(n_star_sorted)
    
    # Plot ECDF on log10 scale
    log10_n_star = np.log10(n_star_sorted)
    ax.plot(log10_n_star, ecdf_y, 'b-', linewidth=2, label=f"ECDF (n={len(n_star_values)})")
    
    # Add quantile lines on log10 scale
    log10_10th = np.log10(n_star_10th)
    log10_50th = np.log10(n_star_50th)
    log10_90th = np.log10(n_star_90th)
    
    ax.axvline(log10_10th, color='orange', linestyle='--', linewidth=2,
              label=f"10th percentile: {format_reads_scientific(int(n_star_10th))}")
    ax.axvline(log10_50th, color='purple', linestyle='-', linewidth=2,
              label=f"50th percentile (median): {format_reads_scientific(int(n_star_50th))}")
    ax.axvline(log10_90th, color='orange', linestyle='--', linewidth=2,
              label=f"90th percentile: {format_reads_scientific(int(n_star_90th))}")
    
    # Fill region between 10th and 90th percentiles
    ax.axvspan(log10_10th, log10_90th, alpha=0.2, color='orange',
              label="80% Credible Interval")
    
    # Add horizontal lines at quantile probabilities
    ax.axhline(y=0.1, color='orange', linestyle=':', linewidth=1, alpha=0.5)
    ax.axhline(y=0.5, color='purple', linestyle=':', linewidth=1, alpha=0.5)
    ax.axhline(y=0.9, color='orange', linestyle=':', linewidth=1, alpha=0.5)
    
    # Add summary text
    summary_text = (f"Good RA (10th): {format_reads_scientific(int(n_star_10th))}\n"
                   f"Typical RA (50th): {format_reads_scientific(int(n_star_50th))}\n"
                   f"Bad RA (90th): {format_reads_scientific(int(n_star_90th))}")
    ax.text(0.02, 0.98, summary_text, transform=ax.transAxes, fontsize=10,
           verticalalignment='top', horizontalalignment='left',
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    ax.set_xlabel("log10(Required sequencing depth n*(R))", fontsize=12)
    ax.set_ylabel("Cumulative Probability", fontsize=12)
    
    title = f"Distribution of Required Depth n*(R) for {gamma_cumulative:.0%} Cumulative Detection"
    title += f"\n({num_weeks} weeks, single-week P_det >= {p_single_target:.3f})"
    if class_name:
        title += f"\n{class_name}"
    if result.get("I_star"):
        title += f", I*={result['I_star']:.1%}"
    ax.set_title(title, fontsize=14)
    
    ax.grid(True, alpha=0.3, axis='x')
    ax.legend(loc="best", fontsize=9)
    
    plt.tight_layout()
    
    filename = f"n_star_distribution_{num_weeks}weeks_{class_name or 'unknown'}.png"
    fig.savefig(figdir / filename, dpi=300, bbox_inches="tight")
    print(f"Saved n* distribution plot to {figdir / filename}")
    plt.close()
    
    # Return summary statistics
    return {
        "n_star_values": n_star_values,
        "10th": n_star_10th,
        "50th": n_star_50th,
        "90th": n_star_90th,
        "mean": np.mean(n_star_values),
        "failed_count": failed_count,
    }


def print_result(result: dict):
    """Pretty print a planning result."""
    print("\n" + "=" * 70)
    print(f"Sequencing Depth Planning Result")
    print("=" * 70)
    print(f"Class: {result['class_name']}")
    print(f"Target incidence (I*): {result['I_star']:.1%}")
    print(f"Detection threshold (T): {result['T']}")
    print(f"Target probability (γ): {result['gamma']:.1%}")
    print(f"Dispersion (σ_log): {result['sigma_log']}")
    
    if result["n_recommended"] is not None:
        n_formatted = format_reads_scientific(result['n_recommended'])
        print(f"\nRecommended sequencing depth: {n_formatted} reads")
        print(f"Detection probability at n: {result['p_det_at_n']:.4f} ({result['p_det_at_n']*100:.2f}%)")
        
        if result.get("cost_per_sample_2025") is not None:
            print(f"\nCost per sample (2025): £{result['cost_per_sample_2025']:.2f}")
            print(f"Annual cost per sentinel site (2025): £{result['annual_cost_per_site_2025']:,.2f}")
            
            # Print forecast summary if available
            if result.get("cost_forecast"):
                print(f"\nCost Forecast (baseline scenario):")
                for year in [2030, 2035]:
                    if year in result["cost_forecast"]:
                        print(f"  {year}: £{result['cost_forecast'][year]:,.2f} per site/year")
    else:
        print("\n⚠️  Could not find n that meets target probability")
        print(f"Maximum probability on grid: {max(result['p_det_grid']):.4f}")
    
    print("=" * 70)


def main():
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description="Sequencing depth planning demo")
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Use reduced Monte Carlo samples for faster execution",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable caching of RA samples and class priors",
    )
    args = parser.parse_args()
    
    # Set parameters based on --fast flag
    use_cache = not args.no_cache
    if args.fast:
        K_inner_plan = 500  # Reduced from 1000
        K_inner_n_dist = 250  # Reduced from 500
        K_inner_plot = 100  # Reduced from 500 for plotting percentiles
        num_grid = 15  # Reduced from 25
        num_ra_samples_plot = 30  # Reduced from 100 for plotting
        num_grid_plot = 15  # Reduced grid for percentile plots
        print("\n⚠️  Running in FAST mode (reduced accuracy for speed)")
    else:
        K_inner_plan = 1000
        K_inner_n_dist = 500
        K_inner_plot = 200  # Reduced from 500 for faster plotting
        num_grid = 25
        num_ra_samples_plot = 50  # Reduced from 100 for faster plotting
        num_grid_plot = 20  # Slightly reduced for percentile plots
    
    print("=" * 70)
    print("Sequencing Depth Planning Demo")
    print("=" * 70)
    if use_cache:
        print("(Using cache for RA samples and class priors)")
    else:
        print("(Caching disabled)")
    
    # Load data and class priors (with caching)
    data_file = "data/ra_1pct_posterior_draws.csv"
    print(f"\n1. Loading data and building class priors...")
    try:
        df = load_ra_data(data_file)
        print(f"   Loaded {len(df)} posterior draws")
        print(f"   Classes: {sorted(df['class_id'].unique())}")
    except FileNotFoundError:
        print(f"   ERROR: {data_file} not found.")
        print("   Please run prepare_ra_data.py first.")
        return
    
    # Load class priors with caching
    class_priors = load_cached_class_priors(data_file, use_cache=use_cache)
    
    # Plot histograms
    print("\n2. Plotting RA histograms by class...")
    plot_ra_histograms(df)
    
    # Define scenarios
    scenarios = [
        {
            "name": "RNA_respiratory",
            "class_name": "RNA_respiratory",
            "I_star": 0.01,  # 1% weekly incidence
            "T": 100,
            "gamma": 0.9,
        },
        {
            "name": "RNA_enteric",
            "class_name": "RNA_enteric",
            "I_star": 0.01,
            "T": 100,
            "gamma": 0.9,
        },
        {
            "name": "DNA",
            "class_name": "DNA",
            "I_star": 0.01,
            "T": 100,
            "gamma": 0.9,
        },
        {
            "name": "unknown (equal mixture)",
            "class_name": "unknown",
            "I_star": 0.01,
            "T": 100,
            "gamma": 0.9,
            "mixture_weights": None,  # Uniform
        },
    ]
    
    # Cost parameters (2025 UK-style, can be customized)
    cost_params_2025 = make_cost_params_2025(proc_level="mid", all_in=True)
    freq_per_week = 1.0  # 1 sample per week
    forecast_years = range(2023, 2036)  # Forecast from 2023 through 2035
    
    # Check if OWID forecasts are available, generate if needed
    from sequencing_design import load_owid_forecasts
    from pathlib import Path
    
    owid_forecasts = load_owid_forecasts()
    if owid_forecasts is not None:
        print("\n✓ OWID-based cost forecasts found - using data-driven forecasts")
        print(f"  Forecast years available: {owid_forecasts['year'].min():.0f}-{owid_forecasts['year'].max():.0f}")
    else:
        # Check if OWID data exists and try to generate forecasts
        owid_data_path = Path("data/owid_sequencing_cost.csv")
        if owid_data_path.exists():
            print("\n⚠️  OWID forecasts not found, but data file exists.")
            print("  Generating forecasts from OWID data...")
            try:
                # Import and run the forecast generation
                from fit_sequencing_cost_model import fit_cost_models, generate_cost_forecasts
                
                # Load and fit models
                from fit_sequencing_cost_model import load_owid_data
                df = load_owid_data(str(owid_data_path))
                model_results = fit_cost_models(df, min_year=2015)
                
                # Generate forecasts
                forecast_years_array = np.array(list(forecast_years))
                df_forecast = generate_cost_forecasts(
                    model_results,
                    forecast_years_array,
                    genomes_per_billion_reads=1.7,
                    usd_to_gbp_rate=0.79
                )
                
                # Save forecasts
                forecast_path = Path("data/sequencing_cost_forecasts.csv")
                forecast_path.parent.mkdir(exist_ok=True)
                df_forecast.to_csv(forecast_path, index=False)
                print(f"  ✓ Generated and saved forecasts to {forecast_path}")
                
                # Reload forecasts
                owid_forecasts = load_owid_forecasts()
                if owid_forecasts is not None:
                    print("  ✓ Using OWID-based forecasts")
                else:
                    print("  ⚠️  Using exponential decline model (fallback)")
            except Exception as e:
                print(f"  ⚠️  Failed to generate forecasts: {e}")
                print("  Using exponential decline model (fallback)")
        else:
            print("\n⚠️  OWID forecasts not found - using exponential decline model")
            print("  To use OWID forecasts:")
            print("    1. Download data from: https://ourworldindata.org/grapher/cost-of-sequencing-a-full-human-genome")
            print("    2. Save as: data/owid_sequencing_cost.csv")
            print("    3. Run: python fit_sequencing_cost_model.py")
    
    # Run planning for each scenario
    results = []
    for scenario in scenarios:
        print(f"\n3. Planning for scenario: {scenario['name']}...")
        
        result = plan_depth_for_class(
            class_name=scenario["class_name"],
            I_star=scenario["I_star"],
            T=scenario["T"],
            gamma=scenario["gamma"],
            sigma_log=0.5,
            K_inner=K_inner_plan,
            cost_params=cost_params_2025,
            freq_per_week=freq_per_week,
            cost_scenario="baseline",
            forecast_years=forecast_years,
            mixture_weights=scenario.get("mixture_weights"),
            n_min=1e6,
            n_max=1e12,  # Increased to handle very low RA values
            num_grid=num_grid,
            random_state=42,
        )
        
        results.append(result)
        print_result(result)
        
        # Get RA samples for plotting (using cache)
        # For detection curve and n_distribution, we use fewer samples for speed
        RA_samples_plot = load_cached_ra_samples(
            class_name=scenario["class_name"],
            I_star=scenario["I_star"],
            class_priors=class_priors,
            mixture_weights=scenario.get("mixture_weights"),
            M_total=num_ra_samples_plot,
            random_state=42,
            use_cache=use_cache,
        )
        # For known classes, subset if needed (cached samples might be larger)
        if scenario["class_name"] != "unknown" and len(RA_samples_plot) > num_ra_samples_plot:
            rng = np.random.default_rng(42)
            RA_samples_plot = rng.choice(RA_samples_plot, size=num_ra_samples_plot, replace=False)
        
        # Plot detection curve (with sampling method)
        print(f"\n4. Plotting detection curve for {scenario['name']}...")
        plot_detection_curve(result, RA_samples=RA_samples_plot, 
                            K_inner=K_inner_plot, num_grid_plot=num_grid_plot,
                            class_name=scenario["name"])
        
        # Compute n distribution using sampling approach
        print(f"\n5. Computing n distribution (sampling approach) for {scenario['name']}...")
        # Use the same RA_samples for n_distribution
        RA_samples = RA_samples_plot
        
        n_dist = sample_n_distribution(
            RA_samples=RA_samples,
            T=scenario["T"],
            gamma=scenario["gamma"],
            sigma_log=0.5,
            K_inner=K_inner_n_dist,
            n_min_search=1000,
            random_state=42,
        )
        
        # Compute costs for median and CI bounds (2025 costs)
        cost_median = cost_per_sample(n=int(n_dist["median"]), cost_params=cost_params_2025)
        annual_cost_median = annual_cost_per_site(
            n=int(n_dist["median"]),
            cost_params=cost_params_2025,
            freq_per_week=freq_per_week,
        )
        
        cost_ci_lower = cost_per_sample(n=int(n_dist["ci_lower"]), cost_params=cost_params_2025)
        annual_cost_ci_lower = annual_cost_per_site(
            n=int(n_dist["ci_lower"]),
            cost_params=cost_params_2025,
            freq_per_week=freq_per_week,
        )
        
        cost_ci_upper = cost_per_sample(n=int(n_dist["ci_upper"]), cost_params=cost_params_2025)
        annual_cost_ci_upper = annual_cost_per_site(
            n=int(n_dist["ci_upper"]),
            cost_params=cost_params_2025,
            freq_per_week=freq_per_week,
        )
        
        # Print n distribution summary with costs
        print(f"\n  n Distribution Summary (Sampling Approach):")
        print(f"    Median: {format_reads_scientific(int(n_dist['median']))}")
        print(f"      Cost per sample: £{cost_median:.2f}")
        print(f"      Annual cost per site: £{annual_cost_median:,.2f}")
        print(f"    90% CI Lower (5th percentile): {format_reads_scientific(int(n_dist['ci_lower']))}")
        print(f"      Cost per sample: £{cost_ci_lower:.2f}")
        print(f"      Annual cost per site: £{annual_cost_ci_lower:,.2f}")
        print(f"    90% CI Upper (95th percentile): {format_reads_scientific(int(n_dist['ci_upper']))}")
        print(f"      Cost per sample: £{cost_ci_upper:.2f}")
        print(f"      Annual cost per site: £{annual_cost_ci_upper:,.2f}")
        print(f"    Mean: {format_reads_scientific(int(n_dist['mean']))}")
        
        # Store cost information in n_dist
        n_dist["costs"] = {
            "median": {
                "cost_per_sample": cost_median,
                "annual_cost_per_site": annual_cost_median,
            },
            "ci_lower": {
                "cost_per_sample": cost_ci_lower,
                "annual_cost_per_site": annual_cost_ci_lower,
            },
            "ci_upper": {
                "cost_per_sample": cost_ci_upper,
                "annual_cost_per_site": annual_cost_ci_upper,
            },
        }
        
        # Plot n distribution
        print(f"\n6. Plotting n distribution for {scenario['name']}...")
        plot_n_distribution(n_dist, result, RA_samples, 
                          K_inner=K_inner_plot, num_grid_plot=num_grid_plot,
                          class_name=scenario["name"])
        
        # Plot cumulative detection probability over 4 weeks
        print(f"\n7. Plotting cumulative detection probability (4 weeks) for {scenario['name']}...")
        plot_cumulative_detection(result, RA_samples, num_weeks=4,
                                 K_inner=K_inner_plot, num_grid_plot=num_grid_plot,
                                 class_name=scenario["name"])
        
        # Plot cumulative detection with trimmed tail (10th-90th percentile RA)
        print(f"\n8. Plotting cumulative detection (trimmed tail) for {scenario['name']}...")
        plot_detection_trimmed_tail(result, RA_samples, num_weeks=4,
                                   K_inner=K_inner_plot, num_grid_plot=num_grid_plot,
                                   class_name=scenario["name"])
        
        # Plot n*(R) distribution - use more RA samples for better statistics
        print(f"\n9. Computing n*(R) distribution for {scenario['name']}...")
        # Use more samples for n*(R) distribution (200-500 for better statistics)
        num_ra_samples_nstar = min(500, len(RA_samples_plot) * 4) if len(RA_samples_plot) < 200 else len(RA_samples_plot)
        if scenario["class_name"] != "unknown":
            # For known classes, get more samples from the class prior
            from sequencing_design import scale_RA_to_incidence
            class_RA = scale_RA_to_incidence(class_priors[scenario["class_name"]], scenario["I_star"])
            if len(class_RA) > num_ra_samples_nstar:
                rng = np.random.default_rng(42)
                RA_samples_nstar = rng.choice(class_RA, size=num_ra_samples_nstar, replace=False)
            else:
                RA_samples_nstar = class_RA[:num_ra_samples_nstar]
        else:
            # For unknown, use mixture samples
            from sequencing_design import sample_unknown_RA
            RA_samples_nstar = sample_unknown_RA(
                class_priors=class_priors,
                weights=scenario.get("mixture_weights"),
                I_star=scenario["I_star"],
                M_total=num_ra_samples_nstar,
                random_state=42,
            )
        print(f"    Using {len(RA_samples_nstar)} RA samples for n*(R) distribution")
        n_star_dist = plot_n_star_distribution(result, RA_samples_nstar, num_weeks=4,
                                               gamma_cumulative=0.9, K_inner=K_inner_plot,
                                               class_name=scenario["name"])
        
        # Store n_star distribution summary
        if n_star_dist:
            result["n_star_distribution"] = n_star_dist
            print(f"    n* distribution summary:")
            print(f"      10th percentile: {format_reads_scientific(int(n_star_dist['10th']))}")
            print(f"      50th percentile: {format_reads_scientific(int(n_star_dist['50th']))}")
            print(f"      90th percentile: {format_reads_scientific(int(n_star_dist['90th']))}")
            print(f"      Mean: {format_reads_scientific(int(n_star_dist['mean']))}")
            if n_star_dist.get("failed_count", 0) > 0:
                print(f"      Failed: {n_star_dist['failed_count']} RA samples")
        
        # Plot cost forecasting
        if result.get("n_recommended") is not None:
            print(f"\n10. Plotting cost forecasting for {scenario['name']}...")
            plot_cost_forecast(result, cost_params_2025, freq_per_week, class_name=scenario["name"])
            
            # Plot UK-wide 10-year cost forecast
            print(f"\n11. Plotting UK-wide 10-year cost forecast for {scenario['name']}...")
            plot_uk_wide_cost_forecast(result, cost_params_2025, freq_per_week=freq_per_week,
                                      class_name=scenario["name"])
            
            # Plot efficiency frontier
            print(f"\n12. Plotting efficiency frontier for {scenario['name']}...")
            plot_efficiency_frontier(
                result=result,
                RA_samples=RA_samples_plot,
                cost_params_2025=cost_params_2025,
                num_weeks=4,
                freq_per_week=freq_per_week,
                budget_per_site=150_000,  # £150k per site
                K_inner=K_inner_plot,
                num_grid=30 if not args.fast else 20,
                figdir=Path("fig"),
                class_name=scenario["name"],
                show_ra_scenarios=True,
            )
        
        # Store n_dist in result for summary table
        result["n_distribution"] = n_dist
    
    # Summary table
    print("\n" + "=" * 70)
    print("Summary Table")
    print("=" * 70)
    print(f"{'Class':<20} {'n (reads)':<20} {'P_det':<10} {'Cost/sample':<15} {'Annual cost':<15}")
    print("-" * 70)
    for result in results:
        class_name = result["class_name"]
        n = format_reads_scientific(result["n_recommended"])
        p_det = f"{result['p_det_at_n']:.4f}" if result["p_det_at_n"] else "N/A"
        cost_sample = f"£{result['cost_per_sample_2025']:.2f}" if result.get("cost_per_sample_2025") else "N/A"
        cost_annual = f"£{result['annual_cost_per_site_2025']:,.2f}" if result.get("annual_cost_per_site_2025") else "N/A"
        print(f"{class_name:<20} {n:<20} {p_det:<10} {cost_sample:<15} {cost_annual:<15}")
    
    print("\n" + "=" * 70)
    print("Demo complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()

