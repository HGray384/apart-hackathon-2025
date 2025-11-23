#!/usr/bin/env python3
"""
Precompute all data needed for the Streamlit demo app.

This script runs once to compute:
- RA distributions and statistics
- Detection curves (weekly & cumulative)
- Minimum depths for 70% detection
- Cost curves
- Stealth scenario

Saves results to data/ directory as .npz and .json files.
"""

import numpy as np
import json
from pathlib import Path
from typing import Dict, Optional
import sys

# Add parent directory to path to import modules
sys.path.insert(0, str(Path(__file__).parent.parent))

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
    CostParams,
)
from generate_results_section import (
    compute_detection_probability_week,
    compute_p_det_for_RA,
    find_minimum_depth,
    T,
    I_STAR,
    SIGMA_DISP,
    R_REPLICATES,
)

# Global assumptions (using imported constants from generate_results_section)
FREQ_PER_WEEK = 1.0  # 1 sample per week
H_DEFAULT = 8  # 8 weeks for cumulative detection
GAMMA = 0.7  # 70% detection target

# Pathogen classes (mapping from data format to demo format)
CLASS_MAPPING = {
    "DNA": "dna",
    "RNA_respiratory": "rna_respiratory",
    "RNA_enteric": "rna_enteric",
}
DEMO_CLASSES = ["rna_respiratory", "rna_enteric", "dna", "unknown"]

# Data directory
DATA_DIR = Path(__file__).parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True, parents=True)

# Random seed for reproducibility
RANDOM_SEED = 42
rng = np.random.default_rng(RANDOM_SEED)


def compute_ra_distributions(class_priors: Dict[str, np.ndarray], I_star: float) -> Dict:
    """
    Compute RA distributions and statistics for each class.
    
    Returns:
    --------
    Dict with keys:
    - ra_stats: dict mapping class to {median, p5, p95}
    - ra_hist: dict mapping class to {bin_edges, counts}
    - ra_samples: dict mapping class to RA_samples array
    """
    print("\n" + "=" * 70)
    print("Computing RA distributions...")
    print("=" * 70)
    
    ra_stats = {}
    ra_hist = {}
    ra_samples_dict = {}
    
    # Fixed bins for log10(RA) histogram
    log10_ra_bins = np.linspace(-10, -2, 50)
    bin_edges = 10 ** log10_ra_bins
    
    # Process known classes
    for data_class, demo_class in CLASS_MAPPING.items():
        if data_class not in class_priors:
            print(f"  Warning: {data_class} not found in class_priors")
            continue
        
        print(f"\n  Processing {demo_class}...")
        ra_samples = scale_RA_to_incidence(class_priors[data_class], I_star)
        ra_samples = ra_samples[ra_samples > 0]  # Filter zeros
        
        if len(ra_samples) == 0:
            print(f"    Warning: No positive RA samples for {demo_class}")
            continue
        
        ra_samples_dict[demo_class] = ra_samples
        
        # Summary statistics
        stats = {
            "median": float(np.median(ra_samples)),
            "p5": float(np.percentile(ra_samples, 5)),
            "p95": float(np.percentile(ra_samples, 95)),
        }
        ra_stats[demo_class] = stats
        print(f"    Median: {stats['median']:.2e}, 5th: {stats['p5']:.2e}, 95th: {stats['p95']:.2e}")
        
        # Histogram
        counts, edges = np.histogram(ra_samples, bins=bin_edges)
        ra_hist[demo_class] = {
            "bin_edges": edges.tolist(),
            "counts": counts.tolist(),
        }
    
    # Process unknown class (mixture)
    print(f"\n  Processing unknown (mixture)...")
    unknown_ra_samples = sample_unknown_RA(
        class_priors=class_priors,
        weights=None,  # Uniform weights
        I_star=I_star,
        M_total=5000,  # Large sample for robust statistics
        random_state=rng,
    )
    unknown_ra_samples = unknown_ra_samples[unknown_ra_samples > 0]
    
    ra_samples_dict["unknown"] = unknown_ra_samples
    
    # Summary statistics
    stats = {
        "median": float(np.median(unknown_ra_samples)),
        "p5": float(np.percentile(unknown_ra_samples, 5)),
        "p95": float(np.percentile(unknown_ra_samples, 95)),
    }
    ra_stats["unknown"] = stats
    print(f"    Median: {stats['median']:.2e}, 5th: {stats['p5']:.2e}, 95th: {stats['p95']:.2e}")
    
    # Histogram
    counts, edges = np.histogram(unknown_ra_samples, bins=bin_edges)
    ra_hist["unknown"] = {
        "bin_edges": edges.tolist(),
        "counts": counts.tolist(),
    }
    
    return {
        "ra_stats": ra_stats,
        "ra_hist": ra_hist,
        "ra_samples": ra_samples_dict,
    }


def compute_detection_curves(ra_samples_dict: Dict[str, np.ndarray]) -> Dict:
    """
    Compute detection curves for all classes.
    
    Returns:
    --------
    Dict with detection arrays and n_reads_grid
    """
    print("\n" + "=" * 70)
    print("Computing detection curves...")
    print("=" * 70)
    
    # Depth grid (extended to 10^12 for analysis)
    n_reads_grid = np.logspace(6, 12, 40).astype(int)  # 10^6 to 10^12, 40 points
    print(f"\n  Using depth grid: {len(n_reads_grid)} points from {n_reads_grid[0]:.2e} to {n_reads_grid[-1]:.2e}")
    
    p_det_week = {}
    p_det_cum = {}
    
    # Process known classes
    for class_name in ["rna_respiratory", "rna_enteric", "dna"]:
        if class_name not in ra_samples_dict:
            continue
        
        print(f"\n  Computing detection curves for {class_name}...")
        ra_samples = ra_samples_dict[class_name]
        
        p_week = []
        for i, n in enumerate(n_reads_grid):
            if (i + 1) % 10 == 0:
                print(f"    Progress: {i+1}/{len(n_reads_grid)}")
            
            p = compute_detection_probability_week(
                n_reads=n,
                RA_samples=ra_samples,
                sigma_disp=SIGMA_DISP,
                T=T,
                R_replicates=R_REPLICATES,
                random_state=rng,
            )
            p_week.append(p)
        
        p_week = np.array(p_week)
        p_det_week[class_name] = p_week
        
        # Cumulative detection
        p_cum = 1 - (1 - p_week) ** H_DEFAULT
        p_det_cum[class_name] = p_cum
        
        print(f"    Complete. P_det_week ranges from {p_week.min():.4f} to {p_week.max():.4f}")
    
    # Process unknown class (with percentiles)
    print(f"\n  Computing detection curves for unknown (with percentiles)...")
    unknown_ra_samples = ra_samples_dict["unknown"]
    
    # Sample a subset for speed (use all if small enough)
    n_ra_samples = len(unknown_ra_samples)
    if n_ra_samples > 1000:
        # Use 1000 random samples for speed
        ra_subset = rng.choice(unknown_ra_samples, size=1000, replace=False)
        print(f"    Using {len(ra_subset)} RA samples (subsampled from {n_ra_samples})")
    else:
        ra_subset = unknown_ra_samples
        print(f"    Using all {len(ra_subset)} RA samples")
    
    # Initialize array explicitly: shape [M, K] where M=RA samples, K=depths
    M = len(ra_subset)
    K = len(n_reads_grid)
    P_det_unknown_per_RA = np.zeros((M, K), dtype=float)
    print(f"    Initialized P_det_unknown_per_RA array: shape ({M}, {K})")
    print(f"    Array structure: rows = RA samples, columns = depths")
    
    # For each RA sample (row) and each depth (column), compute P_det
    for i, ra_i in enumerate(ra_subset):
        if (i + 1) % max(1, M // 10) == 0:
            print(f"    RA sample progress: {i+1}/{M} ({100*(i+1)/M:.1f}%)")
        
        for j, n in enumerate(n_reads_grid):
            # Compute weekly detection probability for this (RA, depth) pair
            p_det = compute_p_det_for_RA(
                ra=ra_i,
                n_reads=n,
                sigma_disp=SIGMA_DISP,
                T=T,
                R_replicates=R_REPLICATES,
                random_state=rng,
            )
            # Store directly in array: row i (RA sample), column j (depth)
            P_det_unknown_per_RA[i, j] = p_det
    
    # Verify array shape
    assert P_det_unknown_per_RA.shape == (M, K), \
        f"Array shape mismatch! Expected ({M}, {K}), got {P_det_unknown_per_RA.shape}"
    
    # Verify all values are in [0, 1]
    if np.any(P_det_unknown_per_RA < 0) or np.any(P_det_unknown_per_RA > 1):
        print(f"    WARNING: Some P_det values outside [0, 1]!")
        print(f"      Min: {np.min(P_det_unknown_per_RA):.6f}, Max: {np.max(P_det_unknown_per_RA):.6f}")
    
    # Aggregate to percentiles: axis=0 aggregates over RA samples (rows) for each depth (column)
    p_week_unknown_median = np.median(P_det_unknown_per_RA, axis=0)
    p_week_unknown_p5 = np.percentile(P_det_unknown_per_RA, 5, axis=0)
    p_week_unknown_p95 = np.percentile(P_det_unknown_per_RA, 95, axis=0)
    
    # Verify output shapes
    assert p_week_unknown_median.shape == (K,), f"median shape {p_week_unknown_median.shape} != ({K},)"
    assert p_week_unknown_p5.shape == (K,), f"p5 shape {p_week_unknown_p5.shape} != ({K},)"
    assert p_week_unknown_p95.shape == (K,), f"p95 shape {p_week_unknown_p95.shape} != ({K},)"
    
    # Sanity check: verify quantile ordering
    p5_violations = np.sum(p_week_unknown_p5 > p_week_unknown_median + 1e-9)
    median_violations = np.sum(p_week_unknown_median > p_week_unknown_p95 + 1e-9)
    
    if p5_violations > 0 or median_violations > 0:
        print(f"    ERROR: Quantile ordering violation detected!")
        print(f"      p5 > median: {p5_violations} depths")
        print(f"      median > p95: {median_violations} depths")
        raise ValueError("Quantile ordering violation - check aggregation axis!")
    else:
        print("    ✓ Quantile ordering verified: p5 <= median <= p95 for all depths")
    
    # Cumulative detection: compute from weekly quantiles
    p_det_cum_unknown_median = 1 - (1 - p_week_unknown_median) ** H_DEFAULT
    p_det_cum_unknown_p5 = 1 - (1 - p_week_unknown_p5) ** H_DEFAULT
    p_det_cum_unknown_p95 = 1 - (1 - p_week_unknown_p95) ** H_DEFAULT
    
    # Verify cumulative quantile ordering
    cum_p5_violations = np.sum(p_det_cum_unknown_p5 > p_det_cum_unknown_median + 1e-9)
    cum_median_violations = np.sum(p_det_cum_unknown_median > p_det_cum_unknown_p95 + 1e-9)
    
    if cum_p5_violations > 0 or cum_median_violations > 0:
        print(f"    ERROR: Cumulative quantile ordering violation!")
        print(f"      p5_cum > median_cum: {cum_p5_violations} depths")
        print(f"      median_cum > p95_cum: {cum_median_violations} depths")
        raise ValueError("Cumulative quantile ordering violation!")
    else:
        print("    ✓ Cumulative quantile ordering verified: p5_cum <= median_cum <= p95_cum")
    
    print(f"    Complete. P_det_week_median ranges from {p_week_unknown_median.min():.4f} to {p_week_unknown_median.max():.4f}")
    
    return {
        "n_reads_grid": n_reads_grid,
        "p_det_week": p_det_week,
        "p_det_cum": p_det_cum,
        "p_det_week_unknown_median": p_week_unknown_median,
        "p_det_week_unknown_p5": p_week_unknown_p5,
        "p_det_week_unknown_p95": p_week_unknown_p95,
        "p_det_cum_unknown_median": p_det_cum_unknown_median,
        "p_det_cum_unknown_p5": p_det_cum_unknown_p5,
        "p_det_cum_unknown_p95": p_det_cum_unknown_p95,
    }


def compute_minimum_depths(ra_samples_dict: Dict[str, np.ndarray], n_reads_grid: np.ndarray) -> Dict:
    """
    Compute minimum depths for 70% detection.
    
    Returns:
    --------
    Dict with n_min_70 for each class
    """
    print("\n" + "=" * 70)
    print("Computing minimum depths for 70% detection...")
    print("=" * 70)
    
    design_depths = {}
    
    # Use a finer grid for finding minimum depths (extended to 10^12)
    n_fine_grid = np.logspace(6, 12, 200).astype(int)
    
    # Process known classes
    for class_name in ["rna_respiratory", "rna_enteric", "dna"]:
        if class_name not in ra_samples_dict:
            continue
        
        print(f"\n  Finding n_min_70 for {class_name}...")
        ra_samples = ra_samples_dict[class_name]
        
        n_min = find_minimum_depth(
            RA_samples=ra_samples,
            gamma=GAMMA,
            n_grid=n_fine_grid,
            sigma_disp=SIGMA_DISP,
            T=T,
            R_replicates=R_REPLICATES,
            random_state=rng,
        )
        
        if n_min is not None:
            design_depths[class_name] = {"n_min_70": int(n_min)}
            print(f"    n_min_70 = {n_min:.2e}")
        else:
            print(f"    Warning: Could not find n_min_70 for {class_name} (target not reached on grid)")
            design_depths[class_name] = {"n_min_70": None}
    
    # Process unknown class (compute per-RA n_min, then percentiles)
    print(f"\n  Finding n_min_70 for unknown (per-RA then percentiles)...")
    unknown_ra_samples = ra_samples_dict["unknown"]
    
    # Sample subset for speed
    if len(unknown_ra_samples) > 500:
        ra_subset = rng.choice(unknown_ra_samples, size=500, replace=False)
        print(f"    Using {len(ra_subset)} RA samples (subsampled from {len(unknown_ra_samples)})")
    else:
        ra_subset = unknown_ra_samples
        print(f"    Using all {len(ra_subset)} RA samples")
    
    n_min_per_ra = []
    for i, ra in enumerate(ra_subset):
        if (i + 1) % 100 == 0:
            print(f"    Progress: {i+1}/{len(ra_subset)}")
        
        # For each RA, find n_min using fine grid evaluation
        p_det_values = []
        for n in n_fine_grid:
            p = compute_p_det_for_RA(
                ra=ra,
                n_reads=n,
                sigma_disp=SIGMA_DISP,
                T=T,
                R_replicates=min(500, R_REPLICATES),  # Fewer replicates for speed
                random_state=rng,
            )
            p_det_values.append(p)
        
        p_det_values = np.array(p_det_values)
        valid_indices = np.where(p_det_values >= GAMMA)[0]
        if len(valid_indices) > 0:
            n_min_per_ra.append(int(n_fine_grid[valid_indices[0]]))
        else:
            # If not found, set to NaN (target not reached)
            n_min_per_ra.append(np.nan)
    
    n_min_per_ra = np.array(n_min_per_ra)
    
    # Compute statistics, handling NaN values
    valid = ~np.isnan(n_min_per_ra)
    frac_reached = valid.mean()
    
    if np.sum(valid) > 0:
        n_min_median = int(np.nanpercentile(n_min_per_ra, 50))
        n_min_robust = int(np.nanpercentile(n_min_per_ra, 95))
    else:
        n_min_median = None
        n_min_robust = None
        print(f"    Warning: Target not reached for any RA draw!")
    
    design_depths["unknown"] = {
        "n_min_70_median": n_min_median,
        "n_min_70_robust": n_min_robust,
        "frac_reached": float(frac_reached),
    }
    
    if n_min_median is not None:
        print(f"    n_min_70_median = {n_min_median:.2e}")
    else:
        print(f"    n_min_70_median = None (target not reached)")
    
    if n_min_robust is not None:
        print(f"    n_min_70_robust = {n_min_robust:.2e}")
    else:
        print(f"    n_min_70_robust = None (target not reached)")
    
    print(f"    Target reachable for {frac_reached:.1%} of RA draws ({np.sum(valid)}/{len(ra_subset)})")
    
    return design_depths


def compute_cost_curves(n_reads_grid: np.ndarray, design_depths: Dict, years: range) -> Dict:
    """
    Compute cost curves for 2025 and forecast for future years.
    
    Returns:
    --------
    Dict with cost arrays and summary
    """
    print("\n" + "=" * 70)
    print("Computing cost curves...")
    print("=" * 70)
    
    cost_params_2025 = make_cost_params_2025(proc_level="mid", all_in=True)
    
    # Cost per sample and annual per site for 2025
    print("\n  Computing 2025 costs...")
    cost_per_sample_2025 = np.array([cost_per_sample(n, cost_params_2025) for n in n_reads_grid])
    annual_cost_per_site_2025 = np.array([
        annual_cost_per_site(n, cost_params_2025, freq_per_week=FREQ_PER_WEEK)
        for n in n_reads_grid
    ])
    
    # Cost forecast for future years (for unknown class designs)
    print("\n  Computing cost forecasts for unknown class designs...")
    cost_summary = {
        "years": list(years),
        "unknown": {
            "median": {"annual_cost_per_site": [], "annual_cost_network_for_N=150": []},
            "robust": {"annual_cost_per_site": [], "annual_cost_network_for_N=150": []},
        }
    }
    
    n_min_median = design_depths["unknown"]["n_min_70_median"]
    n_min_robust = design_depths["unknown"]["n_min_70_robust"]
    
    for year in years:
        cost_params_year = make_cost_params_for_year(
            year=year,
            scenario="baseline",
            base_cost_params_2025=cost_params_2025,
            proc_annual_decline=0.0,
            use_owid_forecasts=True,
        )
        
        # Median design
        if n_min_median is not None:
            cost_median = annual_cost_per_site_year(
                n=n_min_median,
                cost_params_year=cost_params_year,
                freq_per_week=FREQ_PER_WEEK,
            )
            cost_summary["unknown"]["median"]["annual_cost_per_site"].append(float(cost_median))
            cost_summary["unknown"]["median"]["annual_cost_network_for_N=150"].append(float(cost_median * 150))
        else:
            cost_summary["unknown"]["median"]["annual_cost_per_site"].append(None)
            cost_summary["unknown"]["median"]["annual_cost_network_for_N=150"].append(None)
        
        # Robust design
        if n_min_robust is not None:
            cost_robust = annual_cost_per_site_year(
                n=n_min_robust,
                cost_params_year=cost_params_year,
                freq_per_week=FREQ_PER_WEEK,
            )
            cost_summary["unknown"]["robust"]["annual_cost_per_site"].append(float(cost_robust))
            cost_summary["unknown"]["robust"]["annual_cost_network_for_N=150"].append(float(cost_robust * 150))
        else:
            cost_summary["unknown"]["robust"]["annual_cost_per_site"].append(None)
            cost_summary["unknown"]["robust"]["annual_cost_network_for_N=150"].append(None)
    
    print(f"    Complete. 2025 annual cost per site ranges from {annual_cost_per_site_2025.min():.2f} to {annual_cost_per_site_2025.max():.2f} GBP")
    
    return {
        "cost_per_sample_2025": cost_per_sample_2025,
        "annual_cost_per_site_2025": annual_cost_per_site_2025,
        "cost_summary": cost_summary,
    }


def compute_stealth_scenario(ra_samples_dict: Dict[str, np.ndarray], n_reads_grid: np.ndarray) -> Dict:
    """
    Compute stealth scenario (10th percentile RA for unknown class).
    
    Returns:
    --------
    Dict with stealth detection curves
    """
    print("\n" + "=" * 70)
    print("Computing stealth scenario...")
    print("=" * 70)
    
    unknown_ra_samples = ra_samples_dict["unknown"]
    ra_stealth = np.percentile(unknown_ra_samples, 10)
    print(f"\n  Stealth RA (10th percentile): {ra_stealth:.2e}")
    
    # Compute detection curves for stealth RA
    print(f"  Computing detection curves for stealth RA...")
    p_week_stealth = []
    for i, n in enumerate(n_reads_grid):
        if (i + 1) % 10 == 0:
            print(f"    Progress: {i+1}/{len(n_reads_grid)}")
        
        p = compute_p_det_for_RA(
            ra=ra_stealth,
            n_reads=n,
            sigma_disp=SIGMA_DISP,
            T=T,
            R_replicates=R_REPLICATES,
            random_state=rng,
        )
        p_week_stealth.append(p)
    
    p_week_stealth = np.array(p_week_stealth)
    p_cum_stealth_H8 = 1 - (1 - p_week_stealth) ** H_DEFAULT
    
    print(f"    Complete. P_det_week ranges from {p_week_stealth.min():.4f} to {p_week_stealth.max():.4f}")
    
    return {
        "ra_stealth": float(ra_stealth),
        "p_det_week_stealth": p_week_stealth,
        "p_det_cum_stealth_H8": p_cum_stealth_H8,
    }


def main():
    """Main precomputation function."""
    print("=" * 70)
    print("Precomputing Demo Data")
    print("=" * 70)
    
    # Load RA data
    print("\nLoading RA data...")
    data_filepath = DATA_DIR / "ra_1pct_posterior_draws.csv"
    if not data_filepath.exists():
        raise FileNotFoundError(f"RA data file not found: {data_filepath}")
    
    df = load_ra_data(str(data_filepath))
    class_priors = build_class_priors(df)
    print(f"  Loaded {len(class_priors)} classes: {list(class_priors.keys())}")
    
    # 1. RA distributions
    ra_data = compute_ra_distributions(class_priors, I_STAR)
    
    # 2. Detection curves
    detection_data = compute_detection_curves(ra_data["ra_samples"])
    
    # 3. Minimum depths
    design_depths = compute_minimum_depths(ra_data["ra_samples"], detection_data["n_reads_grid"])
    
    # 4. Cost curves
    years = range(2025, 2036)  # 2025 to 2035 inclusive
    cost_data = compute_cost_curves(detection_data["n_reads_grid"], design_depths, years)
    
    # 5. Stealth scenario
    stealth_data = compute_stealth_scenario(ra_data["ra_samples"], detection_data["n_reads_grid"])
    
    # Save all data
    print("\n" + "=" * 70)
    print("Saving precomputed data...")
    print("=" * 70)
    
    # Save detection curves
    detection_file = DATA_DIR / "demo_detection_curves.npz"
    np.savez(
        str(detection_file),
        n_reads_grid=detection_data["n_reads_grid"],
        p_det_week_rna_respiratory=detection_data["p_det_week"]["rna_respiratory"],
        p_det_week_rna_enteric=detection_data["p_det_week"]["rna_enteric"],
        p_det_week_dna=detection_data["p_det_week"]["dna"],
        p_det_week_unknown_median=detection_data["p_det_week_unknown_median"],
        p_det_week_unknown_p5=detection_data["p_det_week_unknown_p5"],
        p_det_week_unknown_p95=detection_data["p_det_week_unknown_p95"],
        p_det_cum_rna_respiratory=detection_data["p_det_cum"]["rna_respiratory"],
        p_det_cum_rna_enteric=detection_data["p_det_cum"]["rna_enteric"],
        p_det_cum_dna=detection_data["p_det_cum"]["dna"],
        p_det_cum_unknown_median=detection_data["p_det_cum_unknown_median"],
        p_det_cum_unknown_p5=detection_data["p_det_cum_unknown_p5"],
        p_det_cum_unknown_p95=detection_data["p_det_cum_unknown_p95"],
    )
    print(f"  Saved: {detection_file}")
    
    # Save RA stats and histograms
    ra_stats_file = DATA_DIR / "demo_ra_stats.json"
    with open(ra_stats_file, "w") as f:
        json.dump({
            "ra_stats": ra_data["ra_stats"],
            "ra_hist": ra_data["ra_hist"],
        }, f, indent=2)
    print(f"  Saved: {ra_stats_file}")
    
    # Save design depths
    design_depths_file = DATA_DIR / "demo_design_depths.json"
    with open(design_depths_file, "w") as f:
        json.dump(design_depths, f, indent=2)
    print(f"  Saved: {design_depths_file}")
    
    # Save costs
    costs_file = DATA_DIR / "demo_costs.npz"
    np.savez(
        str(costs_file),
        n_reads_grid=detection_data["n_reads_grid"],
        cost_per_sample_2025=cost_data["cost_per_sample_2025"],
        annual_cost_per_site_2025=cost_data["annual_cost_per_site_2025"],
    )
    print(f"  Saved: {costs_file}")
    
    cost_summary_file = DATA_DIR / "demo_cost_summary.json"
    with open(cost_summary_file, "w") as f:
        json.dump(cost_data["cost_summary"], f, indent=2)
    print(f"  Saved: {cost_summary_file}")
    
    # Save stealth scenario
    stealth_file = DATA_DIR / "demo_stealth.npz"
    np.savez(
        str(stealth_file),
        n_reads_grid=detection_data["n_reads_grid"],
        p_det_week_stealth=stealth_data["p_det_week_stealth"],
        p_det_cum_stealth_H8=stealth_data["p_det_cum_stealth_H8"],
        ra_stealth=stealth_data["ra_stealth"],
    )
    print(f"  Saved: {stealth_file}")
    
    print("\n" + "=" * 70)
    print("Precomputation complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()

