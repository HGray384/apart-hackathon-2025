#!/usr/bin/env python3
"""
Generate comprehensive Results section with figures and tables.

This script produces all figures and tables for a Results section covering:
- 3.1: Viral Relative Abundance Priors
- 3.2: Detection Probability as a Function of Sequencing Depth
- 3.3: Minimum Sequencing Depth Required
- 3.4: Cost of Achieving Robust Detection
- 3.5: Stealth Pathogen Scenario

Global assumptions:
- Sampling frequency: 1 sample per week per site
- Detection threshold: T = 100 reads per sample
- Target incidence: I* = 1% prevalence in the catchment
- All log-scale plots use base-10 log (log10)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.interpolate import interp1d
from scipy.stats import gaussian_kde
from typing import Dict, Optional, Tuple, Union
import argparse

from sequencing_design import (
    load_ra_data,
    build_class_priors,
    scale_RA_to_incidence,
    sample_unknown_RA,
    make_cost_params_2025,
    cost_per_sample,
    annual_cost_per_site,
    make_cost_params_for_year,
    annual_cost_per_site_year,
    annual_cost_uk_wide_year,
    format_reads_scientific,
    load_owid_forecasts,
)
from scipy.stats import binom

# Global parameters
T = 100  # Detection threshold
I_STAR = 0.01  # 1% prevalence
SIGMA_DISP = 0.0  # Overdispersion disabled to match Stan binomial_logit model
FREQ_PER_WEEK = 1.0  # 1 sample per week
GAMMA_WEEK = 0.7  # 70% single-week detection target
GAMMA_CUM = 0.95  # 95% cumulative detection target (optional)
R_REPLICATES = 1000  # Monte Carlo replicates for detection probability (per RA sample)
NUM_RA_SAMPLES = 5000  # Number of RA samples for unknown class

# Figure directory
FIG_DIR = Path("fig")
FIG_DIR.mkdir(exist_ok=True)

# Table directory
TABLE_DIR = Path("tables")
TABLE_DIR.mkdir(exist_ok=True)


def compute_p_det_for_RA(
    ra: float,
    n_reads: int,
    sigma_disp: float,
    T: int = T,
    R_replicates: int = R_REPLICATES,
    random_state: Optional[Union[int, np.random.Generator]] = None,
) -> float:
    """
    Compute detection probability for a single RA value using binomial + logit-normal model.
    
    Implements the Grimm-style count model:
    1. Transform RA to logit scale: logit_ra = log(ra / (1 - ra))
    2. Add logit-normal dispersion: eps ~ Normal(0, sigma_disp)
    3. Sample-specific probability: p_sample = logistic(logit_ra + eps)
    4. Counts: y ~ Binomial(n_reads, p_sample)
    5. Detection: detected = (y >= T)
    
    Parameters:
    -----------
    ra : float
        Baseline expected RA at 1% incidence (one draw from RA_samples)
    n_reads : int
        Total sequencing depth for a sample
    sigma_disp : float
        Overdispersion scale on the logit scale
    T : int
        Detection threshold (default 100)
    R_replicates : int
        Number of Monte Carlo replicates (default 1000)
    random_state : int or np.random.Generator, optional
        Random seed or generator
    
    Returns:
    --------
    float
        Detection probability P(detect | ra, n_reads)
    """
    rng = np.random.default_rng(random_state)
    
    # Clamp RA to avoid numerical issues
    ra_clamped = np.clip(ra, 1e-12, 1.0 - 1e-12)
    
    # Transform to logit scale
    logit_ra = np.log(ra_clamped / (1.0 - ra_clamped))
    
    # Sample epsilon ~ Normal(0, sigma_disp) on logit scale
    eps = rng.normal(loc=0.0, scale=sigma_disp, size=R_replicates)
    
    # Compute sample-specific probabilities: p_sample = logistic(logit_ra + eps)
    logit_p_sample = logit_ra + eps
    p_sample = 1.0 / (1.0 + np.exp(-logit_p_sample))  # logistic function
    p_sample = np.clip(p_sample, 1e-12, 1.0 - 1e-12)  # Additional safety clamp
    
    # Simulate counts: y ~ Binomial(n_reads, p_sample)
    y_samples = rng.binomial(n=n_reads, p=p_sample)
    
    # Detection event: detected = (y >= T)
    detected = (y_samples >= T)
    
    # Return mean detection probability
    return float(detected.mean())


def compute_detection_probability_week(
    n_reads: int,
    RA_samples: np.ndarray,
    sigma_disp: Union[float, np.ndarray] = SIGMA_DISP,
    T: int = T,
    R_replicates: int = R_REPLICATES,
    random_state: Optional[Union[int, np.random.Generator]] = None,
) -> float:
    """
    Compute single-week detection probability for a given sequencing depth.
    
    Uses the binomial + logit-normal model for each RA sample, then averages.
    
    Parameters:
    -----------
    n_reads : int
        Total sequencing depth per sample
    RA_samples : np.ndarray
        Vector of RA samples for a given class
    sigma_disp : float or np.ndarray
        Overdispersion parameter on logit scale. If array, must align with RA_samples.
    T : int
        Detection threshold (default 100)
    R_replicates : int
        Number of Monte Carlo replicates per RA sample
    random_state : int or np.random.Generator, optional
        Random seed or generator
    
    Returns:
    --------
    float
        Detection probability P_det_week (averaged over RA samples)
    """
    rng = np.random.default_rng(random_state)
    
    # Handle scalar vs vector sigma_disp
    if isinstance(sigma_disp, (int, float)):
        sigma_disp_array = np.full(len(RA_samples), sigma_disp)
    else:
        sigma_disp_array = np.asarray(sigma_disp)
        if len(sigma_disp_array) != len(RA_samples):
            raise ValueError("sigma_disp array must have same length as RA_samples")
    
    # Compute P_det for each RA sample
    p_det_per_ra = []
    num_ra = len(RA_samples)
    for i, ra in enumerate(RA_samples):
        if num_ra > 100 and (i + 1) % max(1, num_ra // 10) == 0:
            print(f"      Progress: {i+1}/{num_ra} RA samples processed")
        
        p_det = compute_p_det_for_RA(
            ra=ra,
            n_reads=n_reads,
            sigma_disp=sigma_disp_array[i],
            T=T,
            R_replicates=R_replicates,
            random_state=rng,
        )
        p_det_per_ra.append(p_det)
    
    # Return mean over RA samples
    return float(np.mean(p_det_per_ra))


def compute_cumulative_detection(
    H: int,
    n_reads: int,
    RA_samples: np.ndarray,
    sigma_disp: Union[float, np.ndarray] = SIGMA_DISP,
    T: int = T,
    R_replicates: int = R_REPLICATES,
    random_state: Optional[Union[int, np.random.Generator]] = None,
) -> float:
    """
    Compute cumulative detection probability over H weeks.
    
    P_det_cum(H, n_reads) = 1 - (1 - P_det_week(n_reads))^H
    
    Parameters:
    -----------
    H : int
        Number of weeks
    n_reads : int
        Sequencing depth
    RA_samples : np.ndarray
        RA samples
    sigma_disp : float or np.ndarray
        Overdispersion parameter on logit scale
    T : int
        Detection threshold
    R_replicates : int
        Number of Monte Carlo replicates per RA sample
    random_state : int or np.random.Generator, optional
        Random seed or generator
    
    Returns:
    --------
    float
        Cumulative detection probability
    """
    p_det_week = compute_detection_probability_week(
        n_reads, RA_samples, sigma_disp, T, R_replicates, random_state
    )
    p_det_cum = 1.0 - (1.0 - p_det_week) ** H
    return p_det_cum


def find_minimum_depth(
    RA_samples: np.ndarray,
    gamma: float,
    n_grid: np.ndarray,
    sigma_disp: Union[float, np.ndarray] = SIGMA_DISP,
    T: int = T,
    R_replicates: int = R_REPLICATES,
    random_state: Optional[Union[int, np.random.Generator]] = None,
) -> Optional[int]:
    """
    Find minimum n_reads such that P_det_week(n_reads) >= gamma.
    
    Parameters:
    -----------
    RA_samples : np.ndarray
        RA samples
    gamma : float
        Target detection probability
    n_grid : np.ndarray
        Grid of n values to search
    sigma_disp : float or np.ndarray
        Overdispersion parameter on logit scale
    T : int
        Detection threshold
    R_replicates : int
        Number of Monte Carlo replicates per RA sample
    random_state : int or np.random.Generator, optional
        Random seed or generator
    
    Returns:
    --------
    int or None
        Minimum depth, or None if not found
    """
    p_det_values = []
    num_grid = len(n_grid)
    for idx, n in enumerate(n_grid):
        if num_grid > 20 and (idx + 1) % max(1, num_grid // 10) == 0:
            print(f"        Grid progress: {idx+1}/{num_grid} depths evaluated")
        
        p_det = compute_detection_probability_week(
            n, RA_samples, sigma_disp=sigma_disp, T=T, 
            R_replicates=R_replicates, random_state=random_state
        )
        p_det_values.append(p_det)
    
    p_det_values = np.array(p_det_values)
    
    # Check if target is reachable
    if np.max(p_det_values) < gamma:
        return None  # Target not reached even at maximum depth
    
    # Find first n where p_det >= gamma
    valid_indices = np.where(p_det_values >= gamma)[0]
    if len(valid_indices) > 0:
        return int(n_grid[valid_indices[0]])
    return None


def section_3_1_ra_priors(class_priors: Dict[str, np.ndarray], I_star: float = I_STAR):
    """
    Section 3.1: Viral Relative Abundance Priors for Known and Unknown Pathogen Classes.
    
    Generates:
    - Table 1: Summary statistics for individual viral classes
    - Figure 1: RA distributions per class
    - Figure 2: RA distributions including unknown mixture
    - Optional Table 2: Summary including unknown
    """
    print("\n" + "=" * 70)
    print("Section 3.1: Viral Relative Abundance Priors")
    print("=" * 70)
    
    # 3.1.1: Distributions for individual viral classes
    print("\n3.1.1: Computing summary statistics for individual classes...")
    
    class_stats = {}
    for class_name in sorted(class_priors.keys()):
        ra_samples = scale_RA_to_incidence(class_priors[class_name], I_star)
        # Filter out zeros
        ra_positive = ra_samples[ra_samples > 0]
        
        if len(ra_positive) > 0:
            stats = {
                "median": np.median(ra_positive),
                "p5": np.percentile(ra_positive, 5),
                "p95": np.percentile(ra_positive, 95),
                "min": np.min(ra_positive),
                "max": np.max(ra_positive),
                "ra_samples": ra_positive,
            }
            class_stats[class_name] = stats
            print(f"  {class_name}: median={stats['median']:.2e}, "
                  f"5th={stats['p5']:.2e}, 95th={stats['p95']:.2e}")
    
    # Table 1: Summary statistics
    print("\nGenerating Table 1...")
    table1_data = []
    for class_name, stats in class_stats.items():
        table1_data.append({
            "class": class_name,
            "median_RA_1pct": stats["median"],
            "p5_RA_1pct": stats["p5"],
            "p95_RA_1pct": stats["p95"],
            "log10_median_RA": np.log10(stats["median"]),
            "log10_p5_RA": np.log10(stats["p5"]),
            "log10_p95_RA": np.log10(stats["p95"]),
        })
    
    df_table1 = pd.DataFrame(table1_data)
    table1_path = TABLE_DIR / "table1_ra_summary_by_class.csv"
    df_table1.to_csv(table1_path, index=False)
    print(f"  Saved: {table1_path}")
    
    # Figure 1: RA distributions per class
    print("\nGenerating Figure 1...")
    fig, axes = plt.subplots(1, len(class_stats), figsize=(5 * len(class_stats), 5))
    if len(class_stats) == 1:
        axes = [axes]
    
    for idx, (class_name, stats) in enumerate(sorted(class_stats.items())):
        ax = axes[idx]
        ra_positive = stats["ra_samples"]
        
        # Use KDE for smooth density
        log10_ra = np.log10(ra_positive)
        kde = gaussian_kde(log10_ra)
        x_plot = np.linspace(log10_ra.min(), log10_ra.max(), 200)
        density = kde(x_plot)
        
        ax.plot(x_plot, density, linewidth=2, label=class_name)
        ax.fill_between(x_plot, 0, density, alpha=0.3)
        
        # Add percentile lines
        ax.axvline(np.log10(stats["median"]), color="red", linestyle="--", 
                  linewidth=1.5, label="Median")
        ax.axvline(np.log10(stats["p5"]), color="orange", linestyle=":", 
                  linewidth=1, alpha=0.7, label="5th percentile")
        ax.axvline(np.log10(stats["p95"]), color="orange", linestyle=":", 
                  linewidth=1, alpha=0.7, label="95th percentile")
        
        ax.set_xlabel("log₁₀(RA_1pct)", fontsize=12)
        ax.set_ylabel("Density", fontsize=12)
        ax.set_title(f"{class_name}\n(n={len(ra_positive):,} samples)", fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9)
    
    plt.tight_layout()
    fig1_path = FIG_DIR / "figure1_ra_distributions_by_class.png"
    fig.savefig(fig1_path, dpi=300, bbox_inches="tight")
    print(f"  Saved: {fig1_path}")
    plt.close()
    
    # 3.1.2: Constructing and visualising the "unknown pathogen" prior
    print("\n3.1.2: Constructing unknown pathogen mixture prior...")
    
    # Build unknown mixture (equal weights by default)
    mixture_weights = None  # Uniform weights
    ra_unknown = sample_unknown_RA(
        class_priors=class_priors,
        weights=mixture_weights,
        I_star=I_star,
        M_total=NUM_RA_SAMPLES,
        random_state=42,
    )
    ra_unknown_positive = ra_unknown[ra_unknown > 0]
    
    stats_unknown = {
        "median": np.median(ra_unknown_positive),
        "p5": np.percentile(ra_unknown_positive, 5),
        "p95": np.percentile(ra_unknown_positive, 95),
        "ra_samples": ra_unknown_positive,
    }
    class_stats["unknown"] = stats_unknown
    
    print(f"  Unknown mixture: median={stats_unknown['median']:.2e}, "
          f"5th={stats_unknown['p5']:.2e}, 95th={stats_unknown['p95']:.2e}")
    
    # Figure 2: RA distributions including unknown
    print("\nGenerating Figure 2...")
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(class_stats)))
    for idx, (class_name, stats) in enumerate(sorted(class_stats.items())):
        ra_positive = stats["ra_samples"]
        log10_ra = np.linspace(np.log10(ra_positive.min()), 
                              np.log10(ra_positive.max()), 200)
        kde = gaussian_kde(np.log10(ra_positive))
        density = kde(log10_ra)
        
        linewidth = 3 if class_name == "unknown" else 2
        alpha = 1.0 if class_name == "unknown" else 0.7
        ax.plot(log10_ra, density, linewidth=linewidth, alpha=alpha,
               label=class_name, color=colors[idx])
    
    ax.set_xlabel("log₁₀(RA_1pct)", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.set_title("RA Distributions: Known Classes and Unknown Mixture", fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)
    
    plt.tight_layout()
    fig2_path = FIG_DIR / "figure2_ra_distributions_with_unknown.png"
    fig.savefig(fig2_path, dpi=300, bbox_inches="tight")
    print(f"  Saved: {fig2_path}")
    plt.close()
    
    # Optional Table 2: Including unknown
    print("\nGenerating Table 2 (with unknown)...")
    table2_data = []
    for class_name, stats in sorted(class_stats.items()):
        table2_data.append({
            "class": class_name,
            "median_RA_1pct": stats["median"],
            "p5_RA_1pct": stats["p5"],
            "p95_RA_1pct": stats["p95"],
            "log10_median_RA": np.log10(stats["median"]),
            "log10_p5_RA": np.log10(stats["p5"]),
            "log10_p95_RA": np.log10(stats["p95"]),
        })
    
    df_table2 = pd.DataFrame(table2_data)
    table2_path = TABLE_DIR / "table2_ra_summary_with_unknown.csv"
    df_table2.to_csv(table2_path, index=False)
    print(f"  Saved: {table2_path}")
    
    return class_stats


def section_3_2_detection_probability(class_stats: Dict):
    """
    Section 3.2: Detection Probability as a Function of Sequencing Depth.
    
    Generates:
    - Figure 3: Single-week P_det vs n_reads (known classes)
    - Figure 4: Cumulative P_det vs n_reads (known classes)
    - Figure 5: Single-week P_det vs n_reads (unknown with band)
    - Figure 6: Cumulative P_det vs n_reads (unknown with band)
    """
    print("\n" + "=" * 70)
    print("Section 3.2: Detection Probability as a Function of Sequencing Depth")
    print("=" * 70)
    
    # Create n_reads grid: 10^6 to 10^12 on log-spaced grid (extended for analysis)
    n_grid = np.logspace(6, 12, 40).astype(int)
    n_grid = np.unique(n_grid)
    
    # 3.2.1: Single-week detection probability vs depth for known classes
    print("\n3.2.1: Computing single-week detection probabilities...")
    
    p_det_by_class = {}
    for class_name in sorted(class_stats.keys()):
        if class_name == "unknown":
            continue  # Handle separately
        
        print(f"  Computing for {class_name}...")
        ra_samples = class_stats[class_name]["ra_samples"]
        print(f"    Using {len(ra_samples)} RA samples, evaluating {len(n_grid)} depths...")
        p_det_values = []
        
        # Use scalar sigma_disp for known classes
        sigma_disp = SIGMA_DISP
        
        for idx, n in enumerate(n_grid):
            if (idx + 1) % max(1, len(n_grid) // 10) == 0:
                print(f"      Depth progress: {idx+1}/{len(n_grid)} (n={format_reads_scientific(n)})")
            
            p_det = compute_detection_probability_week(
                n, ra_samples, sigma_disp=sigma_disp, R_replicates=R_REPLICATES, random_state=42
            )
            p_det_values.append(p_det)
        
        p_det_by_class[class_name] = np.array(p_det_values)
        print(f"    Completed {class_name}")
    
    # Figure 3: Single-week P_det vs n_reads (known classes)
    print("\nGenerating Figure 3...")
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(p_det_by_class)))
    for idx, (class_name, p_det_values) in enumerate(sorted(p_det_by_class.items())):
        ax.plot(n_grid, p_det_values, linewidth=2, label=class_name, 
               color=colors[idx], marker="o", markersize=4)
    
    ax.set_xscale("log")
    ax.set_xlabel("Sequencing depth n (reads, log₁₀ scale)", fontsize=12)
    ax.set_ylabel("Single-week detection probability P_det", fontsize=12)
    ax.set_title("Single-week Detection Probability vs Sequencing Depth\n"
                f"I*={I_STAR:.1%}, T={T}, 1 sample/week", fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)
    ax.set_ylim(0, 1.05)
    
    plt.tight_layout()
    fig3_path = FIG_DIR / "figure3_single_week_pdet_known_classes.png"
    fig.savefig(fig3_path, dpi=300, bbox_inches="tight")
    print(f"  Saved: {fig3_path}")
    plt.close()
    
    # 3.2.2: Cumulative detection over multiple weeks
    print("\n3.2.2: Computing cumulative detection probabilities...")
    
    horizons = [4, 8, 12]  # weeks
    p_det_cum_by_class = {}
    
    for class_name in sorted(p_det_by_class.keys()):
        p_det_week = p_det_by_class[class_name]
        p_det_cum_by_class[class_name] = {}
        
        for H in horizons:
            p_det_cum = 1.0 - (1.0 - p_det_week) ** H
            p_det_cum_by_class[class_name][H] = p_det_cum
    
    # Figure 4: Cumulative P_det vs n_reads (known classes)
    print("\nGenerating Figure 4...")
    # Plot for one or two representative classes
    selected_classes = list(sorted(p_det_by_class.keys()))[:2]
    
    fig, axes = plt.subplots(1, len(selected_classes), figsize=(6 * len(selected_classes), 5))
    if len(selected_classes) == 1:
        axes = [axes]
    
    for idx, class_name in enumerate(selected_classes):
        ax = axes[idx]
        
        for H in horizons:
            p_det_cum = p_det_cum_by_class[class_name][H]
            ax.plot(n_grid, p_det_cum, linewidth=2, marker="o", markersize=3,
                   label=f"H={H} weeks")
        
        ax.set_xscale("log")
        ax.set_xlabel("Sequencing depth n (reads, log₁₀ scale)", fontsize=12)
        ax.set_ylabel("Cumulative detection probability P_det_cum", fontsize=12)
        ax.set_title(f"{class_name}\nI*={I_STAR:.1%}, T={T}", fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=10)
        ax.set_ylim(0, 1.05)
    
    plt.tight_layout()
    fig4_path = FIG_DIR / "figure4_cumulative_pdet_known_classes.png"
    fig.savefig(fig4_path, dpi=300, bbox_inches="tight")
    print(f"  Saved: {fig4_path}")
    plt.close()
    
    # 3.2.3: Unknown pathogen detection under RA uncertainty
    print("\n3.2.3: Computing unknown pathogen detection with RA uncertainty bands...")
    
    ra_unknown = class_stats["unknown"]["ra_samples"]
    
    # Use scalar sigma_disp for unknown class (or could be vector if available)
    sigma_disp_unknown = SIGMA_DISP  # Scalar for now; could be vector aligned with RA_samples
    
    # For each RA sample and each depth, compute P_det
    # This gives a matrix P_det_unknown_per_RA of shape [M, K] where:
    # - M = number of RA samples (rows)
    # - K = number of depths (columns)
    # - P_det_unknown_per_RA[i, j] = weekly P_det for RA sample i at depth j
    M = len(ra_unknown)
    K = len(n_grid)
    print(f"  Computing P_det for each RA sample (M={M}) at each depth (K={K})...")
    print(f"    Total evaluations: {M * K:,}")
    rng = np.random.default_rng(42)
    
    # Initialize array explicitly to ensure correct shape [M, K]
    P_det_unknown_per_RA = np.zeros((M, K), dtype=float)
    print(f"    Initialized P_det_unknown_per_RA array: shape ({M}, {K})")
    print(f"    Array structure: rows = RA samples, columns = depths")
    
    for i, ra_i in enumerate(ra_unknown):
        if (i + 1) % max(1, len(ra_unknown) // 20) == 0:
            print(f"    RA sample progress: {i+1}/{len(ra_unknown)} ({100*(i+1)/len(ra_unknown):.1f}%)")
        
        # Get sigma_disp for this RA sample (scalar or from vector)
        if isinstance(sigma_disp_unknown, np.ndarray):
            sigma_i = sigma_disp_unknown[i]
        else:
            sigma_i = sigma_disp_unknown
        
        # Compute P_det for this RA at each depth
        for j, n in enumerate(n_grid):
            if len(n_grid) > 20 and (j + 1) % max(1, len(n_grid) // 5) == 0 and i == 0:
                # Only print depth progress for first RA sample
                print(f"      Depth progress: {j+1}/{len(n_grid)} (n={format_reads_scientific(n)})")
            
            # Compute weekly detection probability for this (RA, depth) pair
            p_det = compute_p_det_for_RA(
                ra=ra_i,
                n_reads=n,
                sigma_disp=sigma_i,
                T=T,
                R_replicates=R_REPLICATES,
                random_state=rng,
            )
            
            # Store directly in array: row i (RA sample), column j (depth)
            P_det_unknown_per_RA[i, j] = p_det
    
    # Array should now be shape [M, K] where M=RA samples, K=depths
    
    # Sanity check: verify array shape
    M, K = P_det_unknown_per_RA.shape
    expected_M = len(ra_unknown)
    expected_K = len(n_grid)
    print(f"    P_det_unknown_per_RA shape: {P_det_unknown_per_RA.shape} (should be [M={expected_M}, K={expected_K}])")
    
    if M != expected_M or K != expected_K:
        raise ValueError(f"Array shape mismatch! Expected [{expected_M}, {expected_K}], got [{M}, {K}]")
    
    # Verify all values are in [0, 1] (detection probabilities)
    if np.any(P_det_unknown_per_RA < 0) or np.any(P_det_unknown_per_RA > 1):
        print(f"    WARNING: Some P_det values outside [0, 1]!")
        print(f"      Min: {np.min(P_det_unknown_per_RA):.6f}, Max: {np.max(P_det_unknown_per_RA):.6f}")
    
    # For each depth, summarize across RA samples (axis=0 aggregates over RA samples)
    # axis=0 means aggregate over rows (RA samples), keeping columns (depths)
    p_det_median = np.median(P_det_unknown_per_RA, axis=0)
    p_det_p5 = np.percentile(P_det_unknown_per_RA, 5, axis=0)
    p_det_p95 = np.percentile(P_det_unknown_per_RA, 95, axis=0)
    
    # Verify output shapes
    assert p_det_median.shape == (K,), f"median shape {p_det_median.shape} != ({K},)"
    assert p_det_p5.shape == (K,), f"p5 shape {p_det_p5.shape} != ({K},)"
    assert p_det_p95.shape == (K,), f"p95 shape {p_det_p95.shape} != ({K},)"
    
    # Sanity check: verify quantile ordering (with small tolerance for floating point)
    p5_violations = np.sum(p_det_p5 > p_det_median + 1e-9)
    median_violations = np.sum(p_det_median > p_det_p95 + 1e-9)
    
    if p5_violations > 0 or median_violations > 0:
        print(f"    ERROR: Quantile ordering violation detected!")
        print(f"      p5 > median: {p5_violations} depths")
        print(f"      median > p95: {median_violations} depths")
        print(f"      Example violations:")
        if p5_violations > 0:
            idx = np.where(p_det_p5 > p_det_median + 1e-9)[0][0]
            print(f"        Depth {idx}: p5={p_det_p5[idx]:.6f}, median={p_det_median[idx]:.6f}")
        if median_violations > 0:
            idx = np.where(p_det_median > p_det_p95 + 1e-9)[0][0]
            print(f"        Depth {idx}: median={p_det_median[idx]:.6f}, p95={p_det_p95[idx]:.6f}")
        raise ValueError("Quantile ordering violation - check aggregation axis!")
    else:
        print("    ✓ Quantile ordering verified: p5 <= median <= p95 for all depths")
    
    # Additional sanity check: verify values are reasonable
    print(f"    Weekly P_det ranges:")
    print(f"      p5:   [{np.min(p_det_p5):.6f}, {np.max(p_det_p5):.6f}]")
    print(f"      median: [{np.min(p_det_median):.6f}, {np.max(p_det_median):.6f}]")
    print(f"      p95:  [{np.min(p_det_p95):.6f}, {np.max(p_det_p95):.6f}]")
    
    # Diagnostic: check a few specific depths to verify computation
    if K > 5:
        check_indices = [0, K//4, K//2, 3*K//4, K-1]
        print(f"    Diagnostic check at selected depths:")
        for idx in check_indices:
            n_val = n_grid[idx]
            p5_val = p_det_p5[idx]
            med_val = p_det_median[idx]
            p95_val = p_det_p95[idx]
            # Check raw array values at this depth
            raw_values_at_depth = P_det_unknown_per_RA[:, idx]
            print(f"      n={format_reads_scientific(n_val)}: "
                  f"p5={p5_val:.4f}, median={med_val:.4f}, p95={p95_val:.4f} "
                  f"(raw range: [{np.min(raw_values_at_depth):.4f}, {np.max(raw_values_at_depth):.4f}])")
    
    # Figure 5: Single-week P_det vs n_reads (unknown with band)
    print("\nGenerating Figure 5...")
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    ax.fill_between(n_grid, p_det_p5, p_det_p95, alpha=0.3, color="orange",
                   label="5th-95th percentile (RA uncertainty + overdispersion)")
    ax.plot(n_grid, p_det_median, linewidth=2.5, color="blue",
           label="Median P_det", marker="o", markersize=4)
    
    ax.set_xscale("log")
    ax.set_xlabel("Sequencing depth n (reads, log₁₀ scale)", fontsize=12)
    ax.set_ylabel("Single-week detection probability P_det", fontsize=12)
    ax.set_title("Single-week Detection Probability: Unknown Pathogen\n"
                f"I*={I_STAR:.1%}, T={T}, 1 sample/week\n"
                f"(RA uncertainty + binomial + logit-normal overdispersion)", fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)
    ax.set_ylim(0, 1.05)
    
    plt.tight_layout()
    fig5_path = FIG_DIR / "figure5_single_week_pdet_unknown_with_band.png"
    fig.savefig(fig5_path, dpi=300, bbox_inches="tight")
    print(f"  Saved: {fig5_path}")
    plt.close()
    
    # Figure 6: Cumulative P_det vs n_reads (unknown with band, H=8 weeks)
    print("\nGenerating Figure 6...")
    H = 8  # weeks
    
    # Compute cumulative detection from the weekly quantiles
    # For each depth j, compute cumulative from the weekly quantiles
    # This is the correct approach: cumulative is derived from weekly quantiles
    p_det_cum_median = 1.0 - (1.0 - p_det_median) ** H
    p_det_cum_p5 = 1.0 - (1.0 - p_det_p5) ** H
    p_det_cum_p95 = 1.0 - (1.0 - p_det_p95) ** H
    
    # Verify shapes match
    assert p_det_cum_median.shape == p_det_median.shape, "Cumulative median shape mismatch"
    assert p_det_cum_p5.shape == p_det_p5.shape, "Cumulative p5 shape mismatch"
    assert p_det_cum_p95.shape == p_det_p95.shape, "Cumulative p95 shape mismatch"
    
    # Sanity check: cumulative should be >= weekly for same quantile
    assert np.all(p_det_cum_median >= p_det_median - 1e-9), "Cumulative median < weekly median!"
    assert np.all(p_det_cum_p5 >= p_det_p5 - 1e-9), "Cumulative p5 < weekly p5!"
    assert np.all(p_det_cum_p95 >= p_det_p95 - 1e-9), "Cumulative p95 < weekly p95!"
    
    # Verify quantile ordering for cumulative
    cum_p5_violations = np.sum(p_det_cum_p5 > p_det_cum_median + 1e-9)
    cum_median_violations = np.sum(p_det_cum_median > p_det_cum_p95 + 1e-9)
    
    if cum_p5_violations > 0 or cum_median_violations > 0:
        print(f"    ERROR: Cumulative quantile ordering violation!")
        print(f"      p5_cum > median_cum: {cum_p5_violations} depths")
        print(f"      median_cum > p95_cum: {cum_median_violations} depths")
        raise ValueError("Cumulative quantile ordering violation!")
    else:
        print("    ✓ Cumulative quantile ordering verified: p5_cum <= median_cum <= p95_cum")
    
    print(f"    Cumulative P_det ranges (H={H} weeks):")
    print(f"      p5_cum:   [{np.min(p_det_cum_p5):.6f}, {np.max(p_det_cum_p5):.6f}]")
    print(f"      median_cum: [{np.min(p_det_cum_median):.6f}, {np.max(p_det_cum_median):.6f}]")
    print(f"      p95_cum:  [{np.min(p_det_cum_p95):.6f}, {np.max(p_det_cum_p95):.6f}]")
    
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    ax.fill_between(n_grid, p_det_cum_p5, p_det_cum_p95, alpha=0.3, color="orange",
                   label="5th-95th percentile (RA uncertainty)")
    ax.plot(n_grid, p_det_cum_median, linewidth=2.5, color="blue",
           label=f"Median P_det_cum (H={H} weeks)", marker="o", markersize=4)
    
    ax.set_xscale("log")
    ax.set_xlabel("Sequencing depth n (reads, log₁₀ scale)", fontsize=12)
    ax.set_ylabel(f"Cumulative detection probability P_det_cum (H={H} weeks)", fontsize=12)
    ax.set_title(f"Cumulative Detection Probability: Unknown Pathogen\n"
                f"I*={I_STAR:.1%}, T={T}, H={H} weeks\n"
                f"(RA uncertainty + binomial + logit-normal overdispersion)", fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)
    ax.set_ylim(0, 1.05)
    
    plt.tight_layout()
    fig6_path = FIG_DIR / "figure6_cumulative_pdet_unknown_with_band.png"
    fig.savefig(fig6_path, dpi=300, bbox_inches="tight")
    print(f"  Saved: {fig6_path}")
    plt.close()
    
    return {
        "n_grid": n_grid,
        "p_det_by_class": p_det_by_class,
        "p_det_unknown_median": p_det_median,
        "p_det_unknown_p5": p_det_p5,
        "p_det_unknown_p95": p_det_p95,
    }


def section_3_3_minimum_depth(class_stats: Dict, detection_results: Dict):
    """
    Section 3.3: Minimum Sequencing Depth Required for Specified Detection Targets.
    
    Generates:
    - Table 3: Minimum depth per class (median-case)
    - Table 4: Median vs robust depth for unknown class
    - Figure 7: Distribution of n_min for unknown class
    """
    print("\n" + "=" * 70)
    print("Section 3.3: Minimum Sequencing Depth Required")
    print("=" * 70)
    
    n_grid = detection_results["n_grid"]
    gamma = GAMMA_WEEK  # 70% single-week detection
    
    # 3.3.1: Class-specific minimum depth (median-case)
    print("\n3.3.1: Finding minimum depth for each class...")
    
    min_depths = {}
    for class_name in sorted(class_stats.keys()):
        if class_name == "unknown":
            continue  # Handle separately
        
        print(f"  Computing for {class_name}...")
        ra_samples = class_stats[class_name]["ra_samples"]
        n_min = find_minimum_depth(
            ra_samples, gamma, n_grid, 
            sigma_disp=SIGMA_DISP, R_replicates=R_REPLICATES, random_state=42
        )
        min_depths[class_name] = n_min
        
        if n_min:
            print(f"    n_min = {format_reads_scientific(n_min)}")
        else:
            print(f"    Could not find n_min (target not reached)")
    
    # Table 3: Minimum depth per class
    print("\nGenerating Table 3...")
    table3_data = []
    for class_name, n_min in sorted(min_depths.items()):
        if n_min is not None:
            table3_data.append({
                "class": class_name,
                "n_min_70": n_min,
                "log10_n_min_70": np.log10(n_min),
                "target_gamma_week": gamma,
                "I_star": I_STAR,
                "T": T,
                "target_reached": True,
            })
        else:
            table3_data.append({
                "class": class_name,
                "n_min_70": np.nan,
                "log10_n_min_70": np.nan,
                "target_gamma_week": gamma,
                "I_star": I_STAR,
                "T": T,
                "target_reached": False,
                "note": "not reached on grid (up to 10^12 reads)",
            })
    
    df_table3 = pd.DataFrame(table3_data)
    table3_path = TABLE_DIR / "table3_minimum_depth_per_class.csv"
    df_table3.to_csv(table3_path, index=False)
    print(f"  Saved: {table3_path}")
    
    # 3.3.2: Robust depth under RA uncertainty (unknown class)
    print("\n3.3.2: Computing robust depth for unknown class...")
    
    ra_unknown = class_stats["unknown"]["ra_samples"]
    
    # For each RA sample, find minimum n
    print(f"  Processing {len(ra_unknown)} RA samples...")
    print(f"    Using fine grid with {100} depth points (6-9 log10 range)")
    n_min_per_ra = []
    
    # Use a finer grid for finding minimum (extended to 10^12)
    n_grid_fine = np.logspace(6, 12, 200).astype(int)
    n_grid_fine = np.unique(n_grid_fine)
    print(f"    Actual grid size: {len(n_grid_fine)} points (range: 10^6 to 10^12)")
    
    rng = np.random.default_rng(42)
    
    for i, ra in enumerate(ra_unknown):
        if (i + 1) % max(1, len(ra_unknown) // 20) == 0:
            print(f"    RA sample progress: {i+1}/{len(ra_unknown)} ({100*(i+1)/len(ra_unknown):.1f}%)")
        
        # For a single RA value, find minimum n using the new model
        ra_array = np.array([ra])
        # Use a fresh RNG for each RA to avoid correlation
        rng_ra = np.random.default_rng(42 + i)
        n_min = find_minimum_depth(
            ra_array, gamma, n_grid_fine,
            sigma_disp=SIGMA_DISP, R_replicates=R_REPLICATES, random_state=rng_ra
        )
        
        if n_min is not None:
            n_min_per_ra.append(n_min)
        else:
            n_min_per_ra.append(np.nan)
    
    n_min_per_ra = np.array(n_min_per_ra)
    
    # Compute statistics, handling NaN values
    valid = ~np.isnan(n_min_per_ra)
    frac_reached = valid.mean()
    
    print(f"    Target reachable for {frac_reached:.1%} of RA draws ({np.sum(valid)}/{len(ra_unknown)})")
    
    if np.sum(valid) > 0:
        median_n_min = np.nanpercentile(n_min_per_ra, 50)
        robust_n_min = np.nanpercentile(n_min_per_ra, 95)
    else:
        median_n_min = np.nan
        robust_n_min = np.nan
        print("    WARNING: Target not reached for any RA draw!")
    
    print(f"  Median n_min: {format_reads_scientific(int(median_n_min))}")
    print(f"  95th percentile (robust) n_min: {format_reads_scientific(int(robust_n_min))}")
    
    # Figure 7: Distribution of n_min for unknown class
    print("\nGenerating Figure 7...")
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    # Only plot valid (non-NaN) values
    n_min_valid = n_min_per_ra[valid]
    
    if len(n_min_valid) > 0:
        log10_n_min = np.log10(n_min_valid)
        
        # Histogram
        ax.hist(log10_n_min, bins=50, density=True, alpha=0.7, edgecolor="black",
               label=f"Distribution of n_min (n={len(n_min_valid)} valid)")
        
        # KDE overlay
        kde = gaussian_kde(log10_n_min)
        x_plot = np.linspace(log10_n_min.min(), log10_n_min.max(), 200)
        density = kde(x_plot)
        ax.plot(x_plot, density, linewidth=2, color="blue", label="KDE")
        
        # Vertical lines for median and 95th percentile (of valid values)
        if not np.isnan(median_n_min):
            log10_median = np.log10(median_n_min)
            ax.axvline(log10_median, color="red", linestyle="--", linewidth=2,
                      label=f"Median: {format_reads_scientific(int(median_n_min))}")
        
        if not np.isnan(robust_n_min):
            log10_robust = np.log10(robust_n_min)
            ax.axvline(log10_robust, color="orange", linestyle="--", linewidth=2,
                      label=f"95th percentile: {format_reads_scientific(int(robust_n_min))}")
    else:
        ax.text(0.5, 0.5, "No valid n_min values\n(Target not reached for any RA draw)",
               ha="center", va="center", transform=ax.transAxes, fontsize=14)
    
    ax.set_xlabel("log₁₀(n_min)", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    title = f"Distribution of Minimum Depth for Unknown Pathogen Class\n"
    title += f"Target: {gamma:.0%} single-week detection at I*={I_STAR:.1%}, T={T}"
    if len(n_min_valid) < len(ra_unknown):
        title += f"\nTarget reachable for {frac_reached:.1%} of RA draws"
    ax.set_title(title, fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)
    
    plt.tight_layout()
    fig7_path = FIG_DIR / "figure7_n_min_distribution_unknown.png"
    fig.savefig(fig7_path, dpi=300, bbox_inches="tight")
    print(f"  Saved: {fig7_path}")
    plt.close()
    
    # Table 4: Median vs robust depth for unknown class
    print("\nGenerating Table 4...")
    table4_data = [{
        "target": f"single-week {gamma:.0%} detection at {I_STAR:.1%} incidence, T={T}",
        "n_min_median_70": median_n_min if not np.isnan(median_n_min) else None,
        "n_min_95th_70": robust_n_min if not np.isnan(robust_n_min) else None,
        "log10_n_min_median_70": np.log10(median_n_min) if not np.isnan(median_n_min) else np.nan,
        "log10_n_min_95th_70": np.log10(robust_n_min) if not np.isnan(robust_n_min) else np.nan,
        "frac_reached": frac_reached,
        "max_depth_evaluated": int(n_grid_fine.max()),
    }]
    
    df_table4 = pd.DataFrame(table4_data)
    table4_path = TABLE_DIR / "table4_median_vs_robust_depth_unknown.csv"
    df_table4.to_csv(table4_path, index=False)
    print(f"  Saved: {table4_path}")
    
    return {
        "min_depths": min_depths,
        "median_n_min_unknown": median_n_min,
        "robust_n_min_unknown": robust_n_min,
        "n_min_per_ra": n_min_per_ra,
        "frac_reached": frac_reached,
    }


def section_3_4_cost_analysis(class_stats: Dict, depth_results: Dict, N_sites: int = 200):
    """
    Section 3.4: Cost of Achieving Robust Detection in a UK Wastewater System.
    
    Generates:
    - Table 5: Per-sample and per-site costs
    - Figure 8: Annual network cost vs year
    - Optional Table 6: Selected-year costs
    - Figure 9: Cost vs P_det (unknown median)
    """
    print("\n" + "=" * 70)
    print("Section 3.4: Cost of Achieving Robust Detection")
    print("=" * 70)
    
    cost_params_2025 = make_cost_params_2025(proc_level="mid", all_in=True)
    
    n_med = depth_results["median_n_min_unknown"]
    n_rob = depth_results["robust_n_min_unknown"]
    
    # 3.4.1: Per-sample and per-site annual costs
    print("\n3.4.1: Computing per-sample and per-site costs...")
    
    if not np.isnan(n_med):
        cost_per_sample_med = cost_per_sample(int(n_med), cost_params_2025)
        cost_annual_per_site_med = annual_cost_per_site(
            int(n_med), cost_params_2025, FREQ_PER_WEEK
        )
        print(f"  Median depth ({format_reads_scientific(int(n_med))}):")
        print(f"    Cost per sample: £{cost_per_sample_med:.2f}")
        print(f"    Annual cost per site: £{cost_annual_per_site_med:,.2f}")
    else:
        cost_per_sample_med = np.nan
        cost_annual_per_site_med = np.nan
        print(f"  Median depth: Target not reached (NaN)")
    
    if not np.isnan(n_rob):
        cost_per_sample_rob = cost_per_sample(int(n_rob), cost_params_2025)
        cost_annual_per_site_rob = annual_cost_per_site(
            int(n_rob), cost_params_2025, FREQ_PER_WEEK
        )
        print(f"  Robust depth ({format_reads_scientific(int(n_rob))}):")
        print(f"    Cost per sample: £{cost_per_sample_rob:.2f}")
        print(f"    Annual cost per site: £{cost_annual_per_site_rob:,.2f}")
    else:
        cost_per_sample_rob = np.nan
        cost_annual_per_site_rob = np.nan
        print(f"  Robust depth: Target not reached (NaN)")
    
    # Table 5
    print("\nGenerating Table 5...")
    table5_data = []
    
    if not np.isnan(n_med):
        table5_data.append({
            "depth_type": "median",
            "n_reads": n_med,
            "log10_n_reads": np.log10(n_med),
            "cost_per_sample": cost_per_sample_med,
            "cost_annual_per_site": cost_annual_per_site_med,
        })
    
    if not np.isnan(n_rob):
        table5_data.append({
            "depth_type": "robust",
            "n_reads": n_rob,
            "log10_n_reads": np.log10(n_rob),
            "cost_per_sample": cost_per_sample_rob,
            "cost_annual_per_site": cost_annual_per_site_rob,
        })
    
    df_table5 = pd.DataFrame(table5_data)
    table5_path = TABLE_DIR / "table5_per_sample_and_site_costs.csv"
    df_table5.to_csv(table5_path, index=False)
    print(f"  Saved: {table5_path}")
    
    # 3.4.2: Scaling to UK-wide network & cost trajectories
    print("\n3.4.2: Computing UK-wide network costs over time...")
    
    years = range(2025, 2036)  # 2025-2035
    owid_forecasts = load_owid_forecasts()
    using_owid = owid_forecasts is not None
    
    costs_network_med = []
    costs_network_rob = []
    
    for year in years:
        cost_params_year = make_cost_params_for_year(
            year=year,
            scenario="baseline",
            base_cost_params_2025=cost_params_2025,
            proc_annual_decline=0.0,
            use_owid_forecasts=using_owid,
        )
        
        if not np.isnan(n_med):
            cost_network_med_year = annual_cost_uk_wide_year(
                n=int(n_med),
                cost_params_year=cost_params_year,
                num_stw=N_sites,  # Simplified: use N_sites total
                num_sts=0,
                freq_per_week=FREQ_PER_WEEK,
            )
        else:
            cost_network_med_year = np.nan
        
        if not np.isnan(n_rob):
            cost_network_rob_year = annual_cost_uk_wide_year(
                n=int(n_rob),
                cost_params_year=cost_params_year,
                num_stw=N_sites,
                num_sts=0,
                freq_per_week=FREQ_PER_WEEK,
            )
        else:
            cost_network_rob_year = np.nan
        
        costs_network_med.append(cost_network_med_year)
        costs_network_rob.append(cost_network_rob_year)
    
    # Figure 8: Annual network cost vs year
    print("\nGenerating Figure 8...")
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    costs_network_med_arr = np.array(costs_network_med)
    costs_network_rob_arr = np.array(costs_network_rob)
    
    if not np.all(np.isnan(costs_network_med_arr)):
        ax.plot(years, costs_network_med_arr / 1e6, linewidth=2.5,
               marker="o", markersize=6, label="Median depth", color="blue")
    
    if not np.all(np.isnan(costs_network_rob_arr)):
        ax.plot(years, costs_network_rob_arr / 1e6, linewidth=2.5,
               marker="s", markersize=6, label="Robust depth", color="red")
    
    ax.set_xlabel("Year", fontsize=12)
    ax.set_ylabel("Annual network cost (GBP millions)", fontsize=12)
    ax.set_title(f"Annual UK-wide Network Cost Over Time\n"
                f"N_sites={N_sites}, 1 sample/week per site", fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)
    
    plt.tight_layout()
    fig8_path = FIG_DIR / "figure8_annual_network_cost_vs_year.png"
    fig.savefig(fig8_path, dpi=300, bbox_inches="tight")
    print(f"  Saved: {fig8_path}")
    plt.close()
    
    # Optional Table 6: Selected-year costs
    print("\nGenerating Table 6 (selected years)...")
    selected_years = [2025, 2030, 2035]
    table6_data = []
    
    for year in selected_years:
        idx = year - 2025
        if not np.isnan(n_med):
            table6_data.append({
                "year": year,
                "depth_type": "median",
                "n_reads": n_med,
                "cost_annual_network": costs_network_med[idx] if not np.isnan(costs_network_med[idx]) else np.nan,
            })
        if not np.isnan(n_rob):
            table6_data.append({
                "year": year,
                "depth_type": "robust",
                "n_reads": n_rob,
                "cost_annual_network": costs_network_rob[idx] if not np.isnan(costs_network_rob[idx]) else np.nan,
            })
    
    df_table6 = pd.DataFrame(table6_data)
    table6_path = TABLE_DIR / "table6_selected_year_costs.csv"
    df_table6.to_csv(table6_path, index=False)
    print(f"  Saved: {table6_path}")
    
    # 3.4.3: Cost–detection trade-off curves
    print("\n3.4.3: Computing cost–detection trade-off curve...")
    
    # Use extended grid for trade-off curve
    n_range = np.logspace(6, 12, 50).astype(int)
    n_range = np.unique(n_range)
    print(f"  Evaluating {len(n_range)} depth points for trade-off curve (10^6 to 10^12)...")
    
    ra_unknown = class_stats["unknown"]["ra_samples"]
    print(f"  Using {len(ra_unknown)} RA samples")
    
    p_det_values = []
    cost_values = []
    
    for idx, n in enumerate(n_range):
        if (idx + 1) % max(1, len(n_range) // 10) == 0:
            print(f"    Progress: {idx+1}/{len(n_range)} depths (n={format_reads_scientific(n)})")
        
        p_det = compute_detection_probability_week(
            n, ra_unknown, sigma_disp=SIGMA_DISP, 
            R_replicates=R_REPLICATES, random_state=42
        )
        cost = annual_cost_per_site(n, cost_params_2025, FREQ_PER_WEEK)
        p_det_values.append(p_det)
        cost_values.append(cost)
    
    p_det_values = np.array(p_det_values)
    cost_values = np.array(cost_values)
    
    # Find indices for n_med and n_rob (if they exist)
    idx_med = None
    idx_rob = None
    if not np.isnan(n_med):
        idx_med = np.argmin(np.abs(n_range - n_med))
    if not np.isnan(n_rob):
        idx_rob = np.argmin(np.abs(n_range - n_rob))
    
    # Figure 9: Cost vs P_det
    print("\nGenerating Figure 9...")
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    ax.plot(p_det_values, cost_values / 1e3, linewidth=2.5, color="blue",
           marker="o", markersize=4, label="Cost vs P_det curve")
    
    # Mark n_med and n_rob (if they exist)
    if idx_med is not None:
        ax.plot(p_det_values[idx_med], cost_values[idx_med] / 1e3,
               marker="*", markersize=15, color="green", label="Median depth (70% target)",
               markeredgecolor="black", markeredgewidth=1)
    
    if idx_rob is not None:
        ax.plot(p_det_values[idx_rob], cost_values[idx_rob] / 1e3,
               marker="*", markersize=15, color="red", label="Robust depth (70% target)",
               markeredgecolor="black", markeredgewidth=1)
    
    ax.set_xlabel("Single-week detection probability P_det", fontsize=12)
    ax.set_ylabel("Annual cost per site (GBP thousands)", fontsize=12)
    ax.set_title("Cost vs Detection Probability Trade-off\n"
                f"Unknown pathogen (median RA), I*={I_STAR:.1%}, T={T}", fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)
    
    plt.tight_layout()
    fig9_path = FIG_DIR / "figure9_cost_vs_pdet_unknown.png"
    fig.savefig(fig9_path, dpi=300, bbox_inches="tight")
    print(f"  Saved: {fig9_path}")
    plt.close()


def section_3_5_stealth_pathogen(class_stats: Dict, detection_results: Dict, depth_results: Dict):
    """
    Section 3.5: Stealth Pathogen Scenario (AI-enabled Threat).
    
    Generates:
    - Figure 10: Single-week P_det vs n_reads (unknown median vs stealth)
    - Figure 11: Cumulative P_det vs n_reads (unknown median vs stealth)
    - Table 7: Depth and cost comparison – baseline vs stealth
    """
    print("\n" + "=" * 70)
    print("Section 3.5: Stealth Pathogen Scenario")
    print("=" * 70)
    
    # 3.5.1: Defining the stealth RA scenario
    print("\n3.5.1: Defining stealth RA scenario...")
    
    ra_unknown = class_stats["unknown"]["ra_samples"]
    p_bad = 0.1  # 10th percentile
    RA_stealth = np.percentile(ra_unknown, p_bad * 100)
    
    print(f"  Stealth RA (10th percentile): {RA_stealth:.2e}")
    print(f"  Unknown median RA: {np.median(ra_unknown):.2e}")
    
    # 3.5.2: Detection curves for stealth vs baseline unknown
    print("\n3.5.2: Computing detection curves for stealth vs baseline...")
    
    n_grid = detection_results["n_grid"]
    
    # Unknown median (use existing results)
    p_det_unknown_median = detection_results["p_det_unknown_median"]
    
    # Stealth (deterministic RA)
    print("  Computing stealth detection probabilities...")
    print(f"    Evaluating {len(n_grid)} depths for stealth scenario...")
    ra_stealth_array = np.array([RA_stealth])
    p_det_stealth = []
    rng = np.random.default_rng(42)
    
    for idx, n in enumerate(n_grid):
        if (idx + 1) % max(1, len(n_grid) // 10) == 0:
            print(f"      Stealth progress: {idx+1}/{len(n_grid)} (n={format_reads_scientific(n)})")
        
        # Use single RA value (deterministic) with the new model
        p_det = compute_detection_probability_week(
            n, ra_stealth_array, 
            sigma_disp=SIGMA_DISP, 
            R_replicates=R_REPLICATES, 
            random_state=rng
        )
        p_det_stealth.append(p_det)
    
    p_det_stealth = np.array(p_det_stealth)
    print("    Completed stealth detection probabilities")
    
    # Figure 10: Single-week P_det vs n_reads
    print("\nGenerating Figure 10...")
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    ax.plot(n_grid, p_det_unknown_median, linewidth=2.5, color="blue",
           marker="o", markersize=4, label="Unknown (median)")
    ax.plot(n_grid, p_det_stealth, linewidth=2.5, color="red",
           marker="s", markersize=4, label="Stealth (10th percentile RA)")
    
    ax.set_xscale("log")
    ax.set_xlabel("Sequencing depth n (reads, log₁₀ scale)", fontsize=12)
    ax.set_ylabel("Single-week detection probability P_det", fontsize=12)
    ax.set_title("Single-week Detection Probability: Unknown Median vs Stealth\n"
                f"I*={I_STAR:.1%}, T={T}, 1 sample/week", fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)
    ax.set_ylim(0, 1.05)
    
    plt.tight_layout()
    fig10_path = FIG_DIR / "figure10_pdet_unknown_vs_stealth_single_week.png"
    fig.savefig(fig10_path, dpi=300, bbox_inches="tight")
    print(f"  Saved: {fig10_path}")
    plt.close()
    
    # Cumulative detection (H=8 weeks)
    H = 8
    p_det_cum_unknown = 1.0 - (1.0 - p_det_unknown_median) ** H
    p_det_cum_stealth = 1.0 - (1.0 - p_det_stealth) ** H
    
    # Figure 11: Cumulative P_det vs n_reads
    print("\nGenerating Figure 11...")
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    ax.plot(n_grid, p_det_cum_unknown, linewidth=2.5, color="blue",
           marker="o", markersize=4, label="Unknown (median)")
    ax.plot(n_grid, p_det_cum_stealth, linewidth=2.5, color="red",
           marker="s", markersize=4, label="Stealth (10th percentile RA)")
    
    ax.set_xscale("log")
    ax.set_xlabel("Sequencing depth n (reads, log₁₀ scale)", fontsize=12)
    ax.set_ylabel(f"Cumulative detection probability P_det_cum (H={H} weeks)", fontsize=12)
    ax.set_title(f"Cumulative Detection Probability: Unknown Median vs Stealth\n"
                f"I*={I_STAR:.1%}, T={T}, H={H} weeks", fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)
    ax.set_ylim(0, 1.05)
    
    plt.tight_layout()
    fig11_path = FIG_DIR / "figure11_pdet_unknown_vs_stealth_cumulative.png"
    fig.savefig(fig11_path, dpi=300, bbox_inches="tight")
    print(f"  Saved: {fig11_path}")
    plt.close()
    
    # 3.5.3: Effect on required depth and cost
    print("\n3.5.3: Computing required depth and cost for stealth scenario...")
    
    gamma = GAMMA_WEEK
    
    # Find n_min for stealth
    print(f"    Finding minimum depth for stealth scenario (target: {gamma:.0%} detection)...")
    n_grid_fine = np.logspace(6, 12, 200).astype(int)
    n_grid_fine = np.unique(n_grid_fine)
    print(f"    Using fine grid with {len(n_grid_fine)} depth points (range: 10^6 to 10^12)")
    
    ra_stealth_array = np.array([RA_stealth])
    n_min_stealth = find_minimum_depth(
        ra_stealth_array, gamma, n_grid_fine,
        sigma_disp=SIGMA_DISP, R_replicates=R_REPLICATES, random_state=42
    )
    
    # Unknown median n_min (from previous section)
    n_min_unknown_median = depth_results["median_n_min_unknown"]
    n_min_unknown_robust = depth_results.get("robust_n_min_unknown", np.nan)
    
    # Compute costs
    cost_params_2025 = make_cost_params_2025(proc_level="mid", all_in=True)
    
    if n_min_stealth is not None:
        cost_per_sample_stealth = cost_per_sample(int(n_min_stealth), cost_params_2025)
        cost_annual_per_site_stealth = annual_cost_per_site(
            int(n_min_stealth), cost_params_2025, FREQ_PER_WEEK
        )
    else:
        cost_per_sample_stealth = np.nan
        cost_annual_per_site_stealth = np.nan
    
    if not np.isnan(n_min_unknown_median):
        cost_per_sample_unknown = cost_per_sample(int(n_min_unknown_median), cost_params_2025)
        cost_annual_per_site_unknown = annual_cost_per_site(
            int(n_min_unknown_median), cost_params_2025, FREQ_PER_WEEK
        )
        print(f"  Unknown median:")
        print(f"    n_min: {format_reads_scientific(int(n_min_unknown_median))}")
        print(f"    Cost per sample: £{cost_per_sample_unknown:.2f}")
        print(f"    Annual cost per site: £{cost_annual_per_site_unknown:,.2f}")
    else:
        cost_per_sample_unknown = np.nan
        cost_annual_per_site_unknown = np.nan
        print(f"  Unknown median: Target not reached (NaN)")
    
    if n_min_stealth is not None:
        print(f"  Stealth:")
        print(f"    n_min: {format_reads_scientific(int(n_min_stealth))}")
        print(f"    Cost per sample: £{cost_per_sample_stealth:.2f}")
        print(f"    Annual cost per site: £{cost_annual_per_site_stealth:,.2f}")
    else:
        print(f"  Stealth: Target not reached (NaN)")
    
    # Table 7: Depth and cost comparison
    print("\nGenerating Table 7...")
    table7_data = []
    
    if not np.isnan(n_min_unknown_median):
        table7_data.append({
            "scenario": "unknown_median",
            "n_min_70": n_min_unknown_median,
            "log10_n_min_70": np.log10(n_min_unknown_median),
            "cost_per_sample_2025": cost_per_sample_unknown,
            "annual_cost_per_site_2025": cost_annual_per_site_unknown,
            "target_reached": True,
        })
    else:
        table7_data.append({
            "scenario": "unknown_median",
            "n_min_70": np.nan,
            "log10_n_min_70": np.nan,
            "cost_per_sample_2025": np.nan,
            "annual_cost_per_site_2025": np.nan,
            "target_reached": False,
            "note": "not reached on grid (up to 10^12 reads)",
        })
    
    if not np.isnan(n_min_unknown_robust):
        table7_data.append({
            "scenario": "unknown_robust",
            "n_min_70": n_min_unknown_robust,
            "log10_n_min_70": np.log10(n_min_unknown_robust),
            "cost_per_sample_2025": cost_per_sample(int(n_min_unknown_robust), cost_params_2025),
            "annual_cost_per_site_2025": annual_cost_per_site(int(n_min_unknown_robust), cost_params_2025, FREQ_PER_WEEK),
            "target_reached": True,
        })
    
    if n_min_stealth is not None:
        table7_data.append({
            "scenario": "stealth",
            "n_min_70": n_min_stealth,
            "log10_n_min_70": np.log10(n_min_stealth),
            "cost_per_sample_2025": cost_per_sample_stealth,
            "annual_cost_per_site_2025": cost_annual_per_site_stealth,
            "target_reached": True,
        })
    else:
        table7_data.append({
            "scenario": "stealth",
            "n_min_70": np.nan,
            "log10_n_min_70": np.nan,
            "cost_per_sample_2025": np.nan,
            "annual_cost_per_site_2025": np.nan,
            "target_reached": False,
            "note": "not reached on grid (up to 10^12 reads)",
        })
    
    df_table7 = pd.DataFrame(table7_data)
    table7_path = TABLE_DIR / "table7_depth_cost_comparison_baseline_vs_stealth.csv"
    df_table7.to_csv(table7_path, index=False)
    print(f"  Saved: {table7_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate comprehensive Results section with figures and tables"
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Use reduced Monte Carlo samples for faster execution",
    )
    parser.add_argument(
        "--data-file",
        type=str,
        default="data/ra_1pct_posterior_draws.csv",
        help="Path to RA posterior draws CSV file",
    )
    parser.add_argument(
        "--n-sites",
        type=int,
        default=200,
        help="Number of sites in UK network (default: 200)",
    )
    args = parser.parse_args()
    
    global R_REPLICATES, NUM_RA_SAMPLES
    if args.fast:
        R_REPLICATES = 500  # Reduced from 1000 for faster execution
        NUM_RA_SAMPLES = 2000  # Reduced from 5000
        print("\n⚠️  Running in FAST mode (reduced accuracy for speed)")
    
    print("=" * 70)
    print("Generating Results Section")
    print("=" * 70)
    print(f"\nGlobal assumptions:")
    print(f"  Sampling frequency: {FREQ_PER_WEEK} sample/week per site")
    print(f"  Detection threshold: T = {T} reads per sample")
    print(f"  Target incidence: I* = {I_STAR:.1%} prevalence")
    print(f"  Single-week detection target: γ = {GAMMA_WEEK:.0%} (70%)")
    
    # Load data and build class priors
    print(f"\nLoading data from {args.data_file}...")
    try:
        df = load_ra_data(args.data_file)
        print(f"  Loaded {len(df)} posterior draws")
        print(f"  Classes: {sorted(df['class_id'].unique())}")
    except FileNotFoundError:
        print(f"  ERROR: {args.data_file} not found.")
        print("  Please run prepare_ra_data.py first.")
        return
    
    class_priors = build_class_priors(df)
    
    # Section 3.1: RA Priors
    class_stats = section_3_1_ra_priors(class_priors, I_STAR)
    
    # Section 3.2: Detection Probability
    detection_results = section_3_2_detection_probability(class_stats)
    
    # Section 3.3: Minimum Depth
    depth_results = section_3_3_minimum_depth(class_stats, detection_results)
    
    # Section 3.4: Cost Analysis
    section_3_4_cost_analysis(class_stats, depth_results, N_sites=args.n_sites)
    
    # Section 3.5: Stealth Pathogen
    section_3_5_stealth_pathogen(class_stats, detection_results, depth_results)
    
    print("\n" + "=" * 70)
    print("Results section generation complete!")
    print("=" * 70)
    print(f"\nFigures saved to: {FIG_DIR}")
    print(f"Tables saved to: {TABLE_DIR}")


if __name__ == "__main__":
    main()

