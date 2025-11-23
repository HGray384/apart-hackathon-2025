#!/usr/bin/env python3
"""
Library for designing sequencing depth for wastewater metagenomic surveillance.

This library implements:
1. Loading and processing of RA posterior samples
2. Class-specific prior predictive distributions
3. Binomial observation model with lognormal dispersion
4. Detection probability calculations
5. Finding minimum sequencing depth for target detection probability
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Optional, Tuple, Union
from dataclasses import dataclass
from scipy.stats import binom, norm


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


def load_ra_data(filepath: str = "data/ra_1pct_posterior_draws.csv") -> pd.DataFrame:
    """
    Load RA posterior draws from CSV file.
    
    Parameters:
    -----------
    filepath : str
        Path to CSV file with columns: virus_id, class_id, draw_id, RA_1pct
    
    Returns:
    --------
    pd.DataFrame
        DataFrame with loaded data
    """
    df = pd.read_csv(filepath)
    required_cols = ["virus_id", "class_id", "draw_id", "RA_1pct"]
    missing_cols = set(required_cols) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    return df


def build_class_priors(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """
    Build class-specific prior predictive RA samples by pooling draws.
    
    For each class c, concatenates all RA_1pct draws from viruses in that class.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with columns: virus_id, class_id, draw_id, RA_1pct
    
    Returns:
    --------
    Dict[str, np.ndarray]
        Dictionary mapping class_id to array of pooled RA_1pct draws
    """
    priors = {}
    for class_id in df["class_id"].unique():
        class_data = df[df["class_id"] == class_id]["RA_1pct"].values
        priors[class_id] = class_data
    return priors


def scale_RA_to_incidence(
    ra_draws: np.ndarray,
    I_star: float,
    I_ref: float = 0.01
) -> np.ndarray:
    """
    Scale RA draws to target incidence level.
    
    Uses linear scaling: RA_star = RA_1pct * (I_star / I_ref)
    
    Parameters:
    -----------
    ra_draws : np.ndarray
        Array of RA_1pct draws (at reference incidence I_ref)
    I_star : float
        Target weekly incidence (e.g., 0.01 for 1%, 0.001 for 0.1%)
    I_ref : float
        Reference incidence level (default 0.01 for 1%)
    
    Returns:
    --------
    np.ndarray
        Array of RA values scaled to target incidence
    """
    return ra_draws * (I_star / I_ref)


def sample_unknown_RA(
    class_priors: Dict[str, np.ndarray],
    weights: Optional[Dict[str, float]] = None,
    I_star: float = 0.01,
    M_total: int = 1000,
    random_state: Optional[Union[int, np.random.Generator]] = None,
) -> np.ndarray:
    """
    Sample from unknown-class mixture prior predictive.
    
    For each sample:
    1. Sample class C ~ Categorical(weights)
    2. Sample RA_1pct from that class's pooled draws
    3. Scale to target incidence: RA_star = RA_1pct * (I_star / 0.01)
    
    Parameters:
    -----------
    class_priors : Dict[str, np.ndarray]
        Dictionary mapping class_id to pooled RA_1pct draws
    weights : Dict[str, float], optional
        Class weights (probabilities). If None, uses uniform weights.
    I_star : float
        Target weekly incidence (default 0.01 for 1%)
    M_total : int
        Total number of samples to generate
    random_state : int or np.random.Generator, optional
        Random seed or generator
    
    Returns:
    --------
    np.ndarray
        Array of M_total RA samples at target incidence
    """
    rng = np.random.default_rng(random_state)
    classes = list(class_priors.keys())
    
    # Default to uniform weights if not provided
    if weights is None:
        weights = {c: 1.0 / len(classes) for c in classes}
    
    # Normalize weights
    total_weight = sum(weights.values())
    weights = {c: w / total_weight for c, w in weights.items()}
    
    # Create probability array for categorical sampling
    class_probs = np.array([weights.get(c, 0.0) for c in classes])
    
    # Sample classes
    sampled_classes = rng.choice(classes, size=M_total, p=class_probs)
    
    # Sample RA_1pct from each class's draws, then scale
    ra_samples = np.zeros(M_total)
    for i, class_id in enumerate(sampled_classes):
        ra_1pct = rng.choice(class_priors[class_id])
        ra_samples[i] = scale_RA_to_incidence(np.array([ra_1pct]), I_star)[0]
    
    return ra_samples


def detection_prob_given_R(
    R: float,
    n: int,
    T: int,
    sigma_log: float = 0.5,
    K_inner: int = 1000,
    r_min: float = 1e-12,
    r_max: float = 0.5,
    random_state: Optional[Union[int, np.random.Generator]] = None,
) -> float:
    """
    Approximate P(detect | R, n) where detect = {Y >= T}.
    
    Uses nested Monte Carlo:
    - Draws K_inner samples of epsilon ~ Normal(-sigma_log²/2, sigma_log²)
    - Computes r_sample = clamp(R * exp(epsilon))
    - Computes P(Y >= T | n, r_sample) = 1 - BinomialCDF(T-1; n, r_sample)
    - Returns mean over K_inner samples
    
    Parameters:
    -----------
    R : float
        Mean RA at target incidence
    n : int
        Total read depth
    T : int
        Detection threshold (minimum number of viral reads)
    sigma_log : float
        Dispersion parameter on log scale (default 0.5)
    K_inner : int
        Number of Monte Carlo samples over epsilon (default 1000)
    r_min : float
        Minimum value for r_sample clamping (default 1e-12)
    r_max : float
        Maximum value for r_sample clamping (default 0.5)
    random_state : int or np.random.Generator, optional
        Random seed or generator
    
    Returns:
    --------
    float
        Probability of detection P(Y >= T | R, n)
    """
    rng = np.random.default_rng(random_state)
    
    # Mean of epsilon to ensure E[r_sample | R] = R
    mu_eps = -(sigma_log ** 2) / 2.0
    
    # Sample epsilon
    eps = rng.normal(loc=mu_eps, scale=sigma_log, size=K_inner)
    
    # Compute r_sample = R * exp(epsilon)
    r_sample = R * np.exp(eps)
    
    # Clamp to [r_min, r_max]
    r_sample = np.clip(r_sample, r_min, r_max)
    
    # Compute P(Y >= T) = 1 - P(Y <= T-1) for each r_sample
    # Using vectorized binomial CDF
    cdfs = binom.cdf(T - 1, n, r_sample)
    p_detect = 1.0 - cdfs
    
    return float(p_detect.mean())


def cumulative_detection_prob_over_RA(
    RA_samples: np.ndarray,
    n: int,
    T: int,
    num_weeks: int = 4,
    sigma_log: float = 0.5,
    K_inner: int = 1000,
    random_state: Optional[Union[int, np.random.Generator]] = None,
) -> float:
    """
    Compute cumulative detection probability over multiple weeks.
    
    For each RA sample R:
    1. Compute p_single = P(detect | R, n) for a single week
    2. Compute p_cum = 1 - (1 - p_single)^num_weeks
    3. Return mean of p_cum over all RA samples
    
    This correctly applies the cumulative formula per-RA before averaging.
    
    Parameters:
    -----------
    RA_samples : np.ndarray
        Array of RA samples from prior predictive distribution
    n : int
        Total read depth
    T : int
        Detection threshold
    num_weeks : int
        Number of weeks (default 4)
    sigma_log : float
        Dispersion parameter on log scale (default 0.5)
    K_inner : int
        Number of inner Monte Carlo samples per RA sample (default 1000)
    random_state : int or np.random.Generator, optional
        Random seed or generator
    
    Returns:
    --------
    float
        Mean cumulative detection probability over num_weeks
    """
    rng = np.random.default_rng(random_state)
    
    # For each RA sample, compute p_single, then p_cum
    p_cum_per_ra = []
    
    for R in RA_samples:
        # Single-week detection probability for this R
        p_det_single = detection_prob_given_R(
            R=float(R),
            n=n,
            T=T,
            sigma_log=sigma_log,
            K_inner=K_inner,
            random_state=rng,
        )
        # Cumulative probability for this R: 1 - (1 - p_single)^num_weeks
        p_cum = 1.0 - (1.0 - p_det_single) ** num_weeks
        p_cum_per_ra.append(p_cum)
    
    # Return mean over RA samples
    return float(np.mean(p_cum_per_ra))


def detection_prob_over_RA(
    RA_samples: np.ndarray,
    n: int,
    T: int,
    sigma_log: float = 0.5,
    K_inner: int = 1000,
    random_state: Optional[Union[int, np.random.Generator]] = None,
) -> float:
    """
    Approximate P_det(n) = E_R[P(detect | R, n)] using Monte Carlo over RA_samples.
    
    For each RA sample R^(m), computes P(detect | R^(m), n) using nested Monte Carlo,
    then returns the mean over all RA samples.
    
    Parameters:
    -----------
    RA_samples : np.ndarray
        Array of RA samples from prior predictive distribution
    n : int
        Total read depth
    T : int
        Detection threshold
    sigma_log : float
        Dispersion parameter on log scale (default 0.5)
    K_inner : int
        Number of inner Monte Carlo samples per RA sample (default 1000)
    random_state : int or np.random.Generator, optional
        Random seed or generator
    
    Returns:
    --------
    float
        Overall detection probability P_det(n)
    """
    rng = np.random.default_rng(random_state)
    
    # Vectorized computation for speed
    # For each RA sample, we need to compute detection probability
    # We can vectorize the inner loop over epsilon
    
    M = len(RA_samples)
    mu_eps = -(sigma_log ** 2) / 2.0
    
    # Sample epsilon for all RA samples at once
    # Shape: (M, K_inner)
    eps = rng.normal(loc=mu_eps, scale=sigma_log, size=(M, K_inner))
    
    # Compute r_sample for all combinations
    # Shape: (M, K_inner)
    r_sample = RA_samples[:, np.newaxis] * np.exp(eps)
    r_sample = np.clip(r_sample, 1e-12, 0.5)
    
    # Compute P(Y >= T) for each (RA, epsilon) combination
    # Shape: (M, K_inner)
    cdfs = binom.cdf(T - 1, n, r_sample)
    p_detect_per_ra = 1.0 - cdfs
    
    # Average over inner Monte Carlo (epsilon) for each RA
    # Shape: (M,)
    p_detect_ra = p_detect_per_ra.mean(axis=1)
    
    # Average over outer Monte Carlo (RA samples)
    return float(p_detect_ra.mean())


def find_n_for_single_R(
    R: float,
    T: int,
    gamma: float = 0.9,
    sigma_log: float = 0.5,
    K_inner: int = 1000,
    n_min_search: int = 1000,
    initial_n_high: int = 1_000_000_000,
    tolerance: int = 1000,
    random_state: Optional[Union[int, np.random.Generator]] = None,
) -> int:
    """
    Find the minimum n such that P(detect | R, n) >= gamma for a single R value.
    
    Uses binary search to find the smallest n where detection probability
    meets or exceeds the target for a given RA value.
    
    Parameters:
    -----------
    R : float
        Mean RA at target incidence
    T : int
        Detection threshold
    gamma : float
        Target detection probability (default 0.9)
    sigma_log : float
        Dispersion parameter on log scale (default 0.5)
    K_inner : int
        Number of inner Monte Carlo samples (default 1000)
    n_min_search : int
        Minimum n to start search from (default 1000)
    initial_n_high : int
        Initial upper bound for search (default 1e9)
    tolerance : int
        Convergence tolerance for binary search (default 1000 reads)
    random_state : int or np.random.Generator, optional
        Random seed or generator
    
    Returns:
    --------
    int
        Minimum n such that P(detect | R, n) >= gamma
    """
    rng = np.random.default_rng(random_state)
    
    # Check if n_min_search already meets threshold
    prob_min = detection_prob_given_R(
        R=R,
        n=n_min_search,
        T=T,
        sigma_log=sigma_log,
        K_inner=K_inner,
        random_state=rng,
    )
    
    if prob_min >= gamma:
        return n_min_search
    
    # Expand search range if needed
    n_low = n_min_search
    n_high = initial_n_high
    max_iterations = 50
    
    for i in range(max_iterations):
        prob_high = detection_prob_given_R(
            R=R,
            n=n_high,
            T=T,
            sigma_log=sigma_log,
            K_inner=K_inner,
            random_state=rng,
        )
        
        if prob_high >= gamma:
            break
        else:
            n_low = n_high
            n_high *= 10
            if n_high > 1e15:
                # Return a very large number to indicate failure
                return int(1e15)
    else:
        return int(n_high)
    
    # Binary search within [n_low, n_high]
    while n_high - n_low > tolerance:
        n_mid = (n_low + n_high) // 2
        prob_mid = detection_prob_given_R(
            R=R,
            n=n_mid,
            T=T,
            sigma_log=sigma_log,
            K_inner=K_inner,
            random_state=rng,
        )
        
        if prob_mid >= gamma:
            n_high = n_mid
        else:
            n_low = n_mid
    
    return int(n_high)


def sample_n_distribution(
    RA_samples: np.ndarray,
    T: int,
    gamma: float = 0.9,
    sigma_log: float = 0.5,
    K_inner: int = 1000,
    n_min_search: int = 1000,
    initial_n_high: int = 1_000_000_000,
    random_state: Optional[Union[int, np.random.Generator]] = None,
) -> Dict:
    """
    Sample from RA prior and find n for each sample, creating a distribution of n values.
    
    For each RA sample R, finds the minimum n such that P(detect | R, n) >= gamma.
    Returns the distribution of n values with summary statistics.
    
    Parameters:
    -----------
    RA_samples : np.ndarray
        Array of RA samples from prior predictive distribution
    T : int
        Detection threshold
    gamma : float
        Target detection probability (default 0.9)
    sigma_log : float
        Dispersion parameter on log scale (default 0.5)
    K_inner : int
        Number of inner Monte Carlo samples (default 1000)
    n_min_search : int
        Minimum n to start search from (default 1000)
    initial_n_high : int
        Initial upper bound for search (default 1e9)
    random_state : int or np.random.Generator, optional
        Random seed or generator
    
    Returns:
    --------
    Dict
        Dictionary with:
        - n_samples: array of n values (one per RA sample)
        - median: median of n distribution
        - ci_lower: 5th percentile (lower bound of 90% CI)
        - ci_upper: 95th percentile (upper bound of 90% CI)
        - mean: mean of n distribution
    """
    rng = np.random.default_rng(random_state)
    
    print(f"  Finding n for each of {len(RA_samples)} RA samples...")
    n_samples = []
    
    for i, R in enumerate(RA_samples):
        if (i + 1) % max(1, len(RA_samples) // 10) == 0:
            print(f"    Progress: {i+1}/{len(RA_samples)} ({100*(i+1)/len(RA_samples):.0f}%)")
        
        n = find_n_for_single_R(
            R=R,
            T=T,
            gamma=gamma,
            sigma_log=sigma_log,
            K_inner=K_inner,
            n_min_search=n_min_search,
            initial_n_high=initial_n_high,
            random_state=rng,
        )
        n_samples.append(n)
    
    n_samples = np.array(n_samples)
    
    # Filter out any extremely large values (failures)
    valid_mask = n_samples < 1e14
    if not np.all(valid_mask):
        print(f"    Warning: {np.sum(~valid_mask)} samples failed to find n within limits")
        n_samples = n_samples[valid_mask]
    
    return {
        "n_samples": n_samples,
        "median": float(np.median(n_samples)),
        "ci_lower": float(np.percentile(n_samples, 5)),
        "ci_upper": float(np.percentile(n_samples, 95)),
        "mean": float(np.mean(n_samples)),
    }


def find_minimum_n(
    RA_samples: np.ndarray,
    T: int,
    gamma: float = 0.9,
    sigma_log: float = 0.5,
    K_inner: int = 1000,
    n_min_search: int = 1000,
    initial_n_high: int = 1_000_000_000,
    tolerance: int = 100,
    random_state: Optional[Union[int, np.random.Generator]] = None,
) -> Tuple[int, float]:
    """
    Find the minimum sequencing depth n such that P_det(n) >= gamma.
    
    Uses binary search to find the smallest n where detection probability
    meets or exceeds the target.
    
    Parameters:
    -----------
    RA_samples : np.ndarray
        Array of RA samples from prior predictive distribution
    T : int
        Detection threshold
    gamma : float
        Target detection probability (default 0.9)
    sigma_log : float
        Dispersion parameter on log scale (default 0.5)
    K_inner : int
        Number of inner Monte Carlo samples (default 1000)
    n_min_search : int
        Minimum n to start search from (default 1000)
    initial_n_high : int
        Initial upper bound for search (default 1e9)
    tolerance : int
        Convergence tolerance for binary search (default 100 reads)
    random_state : int or np.random.Generator, optional
        Random seed or generator
    
    Returns:
    --------
    Tuple[int, float]
        (n_min, actual_probability) - minimum reads needed and actual probability
    """
    rng = np.random.default_rng(random_state)
    
    # Check if n_min_search already meets threshold
    prob_min = detection_prob_over_RA(
        RA_samples=RA_samples,
        n=n_min_search,
        T=T,
        sigma_log=sigma_log,
        K_inner=K_inner,
        random_state=rng,
    )
    
    if prob_min >= gamma:
        return n_min_search, prob_min
    
    # Expand search range if needed
    n_low = n_min_search
    n_high = initial_n_high
    max_iterations = 50
    
    for i in range(max_iterations):
        prob_high = detection_prob_over_RA(
            RA_samples=RA_samples,
            n=n_high,
            T=T,
            sigma_log=sigma_log,
            K_inner=K_inner,
            random_state=rng,
        )
        
        if prob_high >= gamma:
            break
        else:
            n_low = n_high
            n_high *= 10
            if n_high > 1e15:
                raise ValueError(
                    f"Even with {n_high} reads, probability is only {prob_high:.4f}, "
                    f"which is less than target {gamma:.4f}."
                )
    else:
        raise ValueError(
            f"Could not find suitable n within {max_iterations} iterations. "
            f"Current n_high: {n_high}, current probability: {prob_high:.4f}."
        )
    
    # Binary search within [n_low, n_high]
    while n_high - n_low > tolerance:
        n_mid = (n_low + n_high) // 2
        prob_mid = detection_prob_over_RA(
            RA_samples=RA_samples,
            n=n_mid,
            T=T,
            sigma_log=sigma_log,
            K_inner=K_inner,
            random_state=rng,
        )
        
        if prob_mid >= gamma:
            n_high = n_mid
        else:
            n_low = n_mid
    
    # Return the higher value to ensure we meet the threshold
    final_n = n_high
    final_prob = detection_prob_over_RA(
        RA_samples=RA_samples,
        n=final_n,
        T=T,
        sigma_log=sigma_log,
        K_inner=K_inner * 2,  # Use more samples for final estimate
        random_state=rng,
    )
    
    return final_n, final_prob


def choose_depth(
    RA_samples: np.ndarray,
    T: int,
    gamma: float,
    sigma_log: float = 0.5,
    K_inner: int = 1000,
    n_min: float = 1e6,
    n_max: float = 1e10,
    num_grid: int = 25,
    refine: bool = True,
    random_state: Optional[Union[int, np.random.Generator]] = None,
) -> Dict:
    """
    Find the smallest n in a log-spaced grid such that P_det(n) >= gamma.
    
    Uses a log-spaced grid of n values, evaluates P_det(n) on that grid,
    and optionally refines with binary search around the found value.
    
    Parameters:
    -----------
    RA_samples : np.ndarray
        Array of RA samples from prior predictive distribution
    T : int
        Detection threshold
    gamma : float
        Target detection probability
    sigma_log : float
        Dispersion parameter on log scale (default 0.5)
    K_inner : int
        Number of inner Monte Carlo samples (default 1000)
    n_min : float
        Minimum n for grid search (default 1e6)
    n_max : float
        Maximum n for grid search (default 1e10)
    num_grid : int
        Number of grid points (default 25)
    refine : bool
        Whether to refine with binary search (default True)
    random_state : int or np.random.Generator, optional
        Random seed or generator
    
    Returns:
    --------
    Dict
        Dictionary with:
        - n_recommended: recommended sequencing depth (int or None)
        - p_det_at_n: detection probability at n_recommended (float or None)
        - n_grid: list of grid points evaluated
        - p_det_grid: list of detection probabilities at each grid point
    """
    rng = np.random.default_rng(random_state)
    
    # Create log-spaced grid
    n_grid = np.logspace(np.log10(n_min), np.log10(n_max), num_grid).astype(int)
    n_grid = np.unique(n_grid)  # Remove duplicates
    
    # Evaluate P_det(n) on grid
    p_det_grid = []
    best_n = None
    best_prob = None
    
    print(f"Evaluating {len(n_grid)} grid points...")
    for i, n in enumerate(n_grid):
        p_det = detection_prob_over_RA(
            RA_samples=RA_samples,
            n=n,
            T=T,
            sigma_log=sigma_log,
            K_inner=K_inner,
            random_state=rng,
        )
        p_det_grid.append(p_det)
        
        if p_det >= gamma and best_n is None:
            best_n = n
            best_prob = p_det
            n_formatted = format_reads_scientific(n)
            print(f"  Found n >= gamma at grid point {i+1}/{len(n_grid)}: n={n_formatted}, P_det={p_det:.4f}")
            # Continue evaluating remaining grid points for plotting purposes
            # but we already have our answer
            if i < len(n_grid) - 1:
                print(f"  Continuing to evaluate remaining {len(n_grid) - i - 1} grid points for plotting...")
                # Continue the loop to evaluate all points
            # Don't break - continue to evaluate all points for plotting
    
    # If not found on grid, try expanding search or refining
    if best_n is None:
        print(f"  Target not met on grid. Trying to expand search...")
        # Find the grid point with highest probability
        max_idx = np.argmax(p_det_grid)
        max_n = n_grid[max_idx]
        max_prob = p_det_grid[max_idx]
        
        # If max probability is still increasing at the end of grid, expand search
        if max_idx == len(n_grid) - 1 and max_prob < gamma:
            print(f"  Maximum probability on grid is {max_prob:.4f} < {gamma:.4f}")
            print(f"  Expanding search range beyond {n_max:.0e}...")
            
            # Use find_minimum_n which has expanding search capability
            if refine:
                try:
                    best_n, best_prob = find_minimum_n(
                        RA_samples=RA_samples,
                        T=T,
                        gamma=gamma,
                        sigma_log=sigma_log,
                        K_inner=K_inner,
                        n_min_search=int(max_n),  # Start from where grid ended
                        initial_n_high=int(n_max * 100),  # Expand significantly
                        tolerance=10000,
                        random_state=rng,
                    )
                    n_formatted = format_reads_scientific(best_n)
                    print(f"  Found solution with expanded search: n={n_formatted}, P_det={best_prob:.4f}")
                    # Add intermediate grid points between last grid point and recommended n
                    # using the same log spacing as the original grid
                    if best_n > n_grid[-1]:
                        # Calculate the log spacing from the original grid
                        log_spacing = np.log10(n_grid[-1]) - np.log10(n_grid[-2])
                        
                        # Continue the grid with the same spacing
                        n_last = n_grid[-1]
                        n_recommended = best_n
                        current_n = n_last
                        intermediate_n = []
                        
                        # Keep adding points with the same log spacing until we reach or exceed recommended n
                        while current_n * (10 ** log_spacing) < n_recommended:
                            current_n = int(current_n * (10 ** log_spacing))
                            if current_n > n_last:  # Make sure we're moving forward
                                intermediate_n.append(current_n)
                        
                        # Add the recommended n as the final point
                        intermediate_n.append(int(n_recommended))
                        intermediate_n = np.unique(intermediate_n)  # Remove duplicates
                        
                        print(f"  Evaluating {len(intermediate_n)} intermediate points for plotting...")
                        for n_inter in intermediate_n:
                            p_det_inter = detection_prob_over_RA(
                                RA_samples=RA_samples,
                                n=n_inter,
                                T=T,
                                sigma_log=sigma_log,
                                K_inner=K_inner,
                                random_state=rng,
                            )
                            n_grid = np.append(n_grid, n_inter)
                            p_det_grid.append(p_det_inter)
                except Exception as e:
                    print(f"  Expanded search failed: {e}")
                    return {
                        "n_recommended": None,
                        "p_det_at_n": None,
                        "n_grid": n_grid.tolist(),
                        "p_det_grid": p_det_grid,
                    }
            else:
                return {
                    "n_recommended": None,
                    "p_det_at_n": None,
                    "n_grid": n_grid.tolist(),
                    "p_det_grid": p_det_grid,
                }
        elif max_prob < gamma:
            # Probability is not increasing, target may be unattainable
            print(f"  Warning: Maximum probability on grid is {max_prob:.4f} < {gamma:.4f}")
            return {
                "n_recommended": None,
                "p_det_at_n": None,
                "n_grid": n_grid.tolist(),
                "p_det_grid": p_det_grid,
            }
        else:
            # Refine with binary search within grid range
            if refine:
                n_low = n_grid[max(0, max_idx - 1)] if max_idx > 0 else n_min
                n_high = n_grid[min(len(n_grid) - 1, max_idx + 1)] if max_idx < len(n_grid) - 1 else n_max
                
                try:
                    best_n, best_prob = find_minimum_n(
                        RA_samples=RA_samples,
                        T=T,
                        gamma=gamma,
                        sigma_log=sigma_log,
                        K_inner=K_inner,
                        n_min_search=int(n_low),
                        initial_n_high=int(n_high),
                        tolerance=1000,
                        random_state=rng,
                    )
                    n_formatted = format_reads_scientific(best_n)
                    print(f"  Refined: n={n_formatted}, P_det={best_prob:.4f}")
                except Exception as e:
                    print(f"  Refinement failed: {e}, using grid result")
                    best_n = max_n
                    best_prob = max_prob
    
    return {
        "n_recommended": int(best_n) if best_n is not None else None,
        "p_det_at_n": float(best_prob) if best_prob is not None else None,
        "n_grid": n_grid.tolist(),
        "p_det_grid": p_det_grid,
    }


# ============================================================================
# Cost Model Configuration (2025 UK-style)
# ============================================================================

# Per-sample processing costs (GBP)
PROC_COST_2025_LOW = 100.0
PROC_COST_2025_MID = 150.0  # default
PROC_COST_2025_HIGH = 250.0

# Sequencing cost per billion reads (GBP)
# 
# Cost Model Strategy:
# - Use OWID/NHGRI data for the decline trend (how costs change over time)
# - Anchor the absolute level to realistic UK metagenomic costs
# - Based on Grimm et al. unenriched NovaSeq runs: ~$600/10^9 → ~£480
# - Using £450 as target 2025 baseline (slightly conservative, calibrated to UK costs)
# 
# This approach:
# 1. Preserves the data-driven decline rate from OWID
# 2. Ensures absolute costs match realistic UK metagenomic surveillance budgets
# 3. Rescales all OWID forecasts: cost_year = OWID_cost_year * (target_2025 / OWID_2025)
#
SEQ_COST_PER_BILLION_2025_REAGENT = 300.0
SEQ_COST_PER_BILLION_2025_ALL_IN = 450.0  # Target 2025 baseline (calibrated to Grimm et al.)

# Derived: cost per read
C_READ_2025 = SEQ_COST_PER_BILLION_2025_ALL_IN / 1e9  # ~4.5e-7 GBP per read

# Forecasting parameters
FORECAST_R_CONSERVATIVE = 0.05  # 5% annual decline
FORECAST_R_BASELINE = 0.10  # 10% annual decline (default)
FORECAST_R_AGGRESSIVE = 0.15  # 15% annual decline
FORECAST_FLOOR_FACTOR = 1.0 / 3.0  # Don't go below 1/3 of 2025 cost

BASE_YEAR = 2025


@dataclass
class CostParams2025:
    """
    Cost parameters for 2025 (base year).
    
    Attributes:
    -----------
    proc_cost : float
        Per-sample processing/library/handling cost (GBP)
    c_read : float
        Marginal cost per read (GBP)
    """
    proc_cost: float
    c_read: float


def make_cost_params_2025(proc_level: str = "mid", all_in: bool = True) -> CostParams2025:
    """
    Create CostParams2025 with standard UK 2025 defaults.
    
    Parameters:
    -----------
    proc_level : str
        Processing cost level: "low" (100), "mid" (150), "high" (250)
    all_in : bool
        If True, use all-in sequencing cost (450/10^9). If False, use reagent-only (300/10^9).
    
    Returns:
    --------
    CostParams2025
        Cost parameters for 2025
    """
    if proc_level == "low":
        proc_cost = PROC_COST_2025_LOW
    elif proc_level == "mid":
        proc_cost = PROC_COST_2025_MID
    elif proc_level == "high":
        proc_cost = PROC_COST_2025_HIGH
    else:
        raise ValueError(f"Unknown proc_level: {proc_level}. Must be 'low', 'mid', or 'high'")
    
    if all_in:
        c_read = SEQ_COST_PER_BILLION_2025_ALL_IN / 1e9
    else:
        c_read = SEQ_COST_PER_BILLION_2025_REAGENT / 1e9
    
    return CostParams2025(proc_cost=proc_cost, c_read=c_read)


def cost_per_sample(n: int, cost_params: CostParams2025) -> float:
    """
    Compute cost per sample for sequencing depth n (UK-style model).
    
    Formula: cost_per_sample(n) = proc_cost + c_read * n
    
    Parameters:
    -----------
    n : int
        Sequencing depth (total reads per sample)
    cost_params : CostParams2025
        Cost parameters for 2025
    
    Returns:
    --------
    float
        Cost per sample (GBP)
    """
    return cost_params.proc_cost + cost_params.c_read * n


def annual_cost_per_site(
    n: int,
    cost_params: CostParams2025,
    freq_per_week: float = 1.0,
) -> float:
    """
    Compute annual cost per sentinel site (UK-style model).
    
    Formula: annual_cost_per_site = 52 * freq_per_week * cost_per_sample(n)
    
    Parameters:
    -----------
    n : int
        Sequencing depth (total reads per sample)
    cost_params : CostParams2025
        Cost parameters for 2025
    freq_per_week : float
        Samples per week per site (default 1.0)
    
    Returns:
    --------
    float
        Annual cost per sentinel site (GBP)
    """
    return 52.0 * freq_per_week * cost_per_sample(n, cost_params)


# ============================================================================
# Cost Forecasting
# ============================================================================

def load_owid_forecasts(filepath: str = "data/sequencing_cost_forecasts.csv") -> Optional[pd.DataFrame]:
    """
    Load OWID-based cost forecasts.
    
    Parameters:
    -----------
    filepath : str
        Path to forecasts CSV file
        
    Returns:
    --------
    pd.DataFrame or None
        DataFrame with forecasts, or None if file doesn't exist
    """
    try:
        forecast_path = Path(filepath)
        if not forecast_path.exists():
            return None
        df = pd.read_csv(forecast_path)
        return df
    except Exception:
        return None


def _get_owid_slopes(
    df_forecast: pd.DataFrame,
    target_2025_per_billion: float,
) -> dict:
    """
    Extract slopes from OWID model fit for each scenario.
    
    Uses the regression model slope for baseline, and calculates slopes from
    prediction interval bounds. If bounds are at floor, uses the model slope
    with adjusted uncertainty.
    
    Parameters:
    -----------
    df_forecast : pd.DataFrame
        OWID forecast DataFrame
    target_2025_per_billion : float
        Target 2025 baseline cost per billion reads
        
    Returns:
    --------
    dict
        Dictionary with slopes for each scenario (on log10 scale)
    """
    # Get 2025 and 2026 values to calculate slopes
    if 2025 not in df_forecast["year"].values or 2026 not in df_forecast["year"].values:
        # Fallback: use first two years
        years = sorted(df_forecast["year"].values)
        if len(years) < 2:
            return None
        year1, year2 = years[0], years[1]
    else:
        year1, year2 = 2025, 2026
    
    row1 = df_forecast[df_forecast["year"] == year1].iloc[0]
    row2 = df_forecast[df_forecast["year"] == year2].iloc[0]
    
    # Calculate baseline slope from mean (this is the regression model slope)
    log_cost_mean_1 = np.log10(row1["seq_cost_per_billion_£_mean"])
    log_cost_mean_2 = np.log10(row2["seq_cost_per_billion_£_mean"])
    slope_baseline = (log_cost_mean_2 - log_cost_mean_1) / (year2 - year1)
    
    # For optimistic and pessimistic, use prediction interval bounds
    # But if they're at floor, calculate from the model's uncertainty
    log_cost_lo_1 = np.log10(row1["seq_cost_per_billion_£_lo"])
    log_cost_lo_2 = np.log10(row2["seq_cost_per_billion_£_lo"])
    slope_optimistic = (log_cost_lo_2 - log_cost_lo_1) / (year2 - year1)
    
    # If optimistic slope is 0 (both values at floor), use a steeper decline
    # Calculate from the difference between mean and lower bound at a non-floored year
    if abs(slope_optimistic) < 1e-6:
        # Find a year where lower bound is not at floor
        for check_year in sorted(df_forecast["year"].values):
            check_row = df_forecast[df_forecast["year"] == check_year].iloc[0]
            if abs(check_row["seq_cost_per_billion_£_mean"] - check_row["seq_cost_per_billion_£_lo"]) >= 0.01:
                # Found non-floored year, calculate relative difference
                log_check_mean = np.log10(check_row["seq_cost_per_billion_£_mean"])
                log_check_lo = np.log10(check_row["seq_cost_per_billion_£_lo"])
                # The optimistic scenario should decline faster (more negative slope)
                # Use the mean slope but make it steeper
                slope_optimistic = slope_baseline * 1.15  # 15% faster decline
                break
        else:
            # All years at floor, use steeper decline
            slope_optimistic = slope_baseline * 1.15
    
    log_cost_hi_1 = np.log10(row1["seq_cost_per_billion_£_hi"])
    log_cost_hi_2 = np.log10(row2["seq_cost_per_billion_£_hi"])
    slope_pessimistic = (log_cost_hi_2 - log_cost_hi_1) / (year2 - year1)
    
    return {
        "baseline": slope_baseline,
        "optimistic": slope_optimistic,
        "pessimistic": slope_pessimistic,
    }


def forecast_c_read(
    year: int,
    scenario: str,
    c_read_2025: float,
    floor_factor: float = FORECAST_FLOOR_FACTOR,
    use_owid_forecasts: bool = True,
    owid_forecast_file: str = "data/sequencing_cost_forecasts.csv",
) -> float:
    """
    Forecast per-read sequencing cost for a given year and scenario.
    
    Uses OWID forecasts for the decline trend, but rescales to match the target
    2025 baseline (calibrated to realistic UK metagenomic costs from Grimm et al.).
    
    Strategy:
    - OWID provides the relative decline rate (trend)
    - Target 2025 baseline provides the absolute level (anchored to UK costs)
    - All forecasts are rescaled: cost_year = OWID_cost_year * (target_2025 / OWID_2025)
    
    Parameters:
    -----------
    year : int
        Target year (can be before 2025 for backwards extrapolation)
    scenario : str
        Uncertainty scenario: "conservative" (uses lower bound = optimistic), 
        "baseline" (uses mean), "aggressive" (uses upper bound = pessimistic)
        Note: These represent uncertainty bounds, not decline rate scenarios.
    c_read_2025 : float
        Target per-read cost in 2025 (GBP) - this is the anchor point
    floor_factor : float
        Minimum cost as fraction of 2025 cost (default 1/3)
    use_owid_forecasts : bool
        Whether to use OWID-based forecasts if available (default True)
    owid_forecast_file : str
        Path to OWID forecasts CSV
        
    Returns:
    --------
    float
        Forecasted per-read cost (GBP), rescaled to match target 2025 baseline
    """
    # Calculate target 2025 cost per billion reads from c_read_2025
    target_2025_per_billion = c_read_2025 * 1e9
    
    # Try to use OWID forecasts first
    if use_owid_forecasts:
        df_forecast = load_owid_forecasts(owid_forecast_file)
        if df_forecast is not None and len(df_forecast) > 0:
            # Get OWID 2025 forecast for anchor points
            if 2025 in df_forecast["year"].values:
                row_2025 = df_forecast[df_forecast["year"] == 2025].iloc[0]
                owid_2025_mean = row_2025["seq_cost_per_billion_£_mean"]
                owid_2025_lo = row_2025["seq_cost_per_billion_£_lo"]
                owid_2025_hi = row_2025["seq_cost_per_billion_£_hi"]
            else:
                # If 2025 not in forecasts, use first available year as proxy
                first_year = df_forecast["year"].min()
                row_first = df_forecast[df_forecast["year"] == first_year].iloc[0]
                owid_2025_mean = row_first["seq_cost_per_billion_£_mean"]
                owid_2025_lo = row_first["seq_cost_per_billion_£_lo"]
                owid_2025_hi = row_first["seq_cost_per_billion_£_hi"]
            
            # For 2025: All scenarios start at the anchored baseline
            if year == 2025:
                cost_per_billion = target_2025_per_billion
                # Apply floor
                floor_per_billion = target_2025_per_billion * floor_factor
                cost_per_billion = max(cost_per_billion, floor_per_billion)
                c_read = cost_per_billion / 1e9
                return c_read
            
            # For years after 2025: Use constant slopes from OWID model fit
            # Extract slopes by comparing 2025 and 2026 (or first two available years)
            slopes = _get_owid_slopes(df_forecast, target_2025_per_billion)
            if slopes is None:
                # Fallback to exponential decline if we can't get slopes
                pass
            else:
                # Map scenario to slope
                if scenario == "conservative":
                    slope = slopes["optimistic"]  # Optimistic = faster decline
                elif scenario == "baseline":
                    slope = slopes["baseline"]
                elif scenario == "aggressive":
                    slope = slopes["pessimistic"]  # Pessimistic = slower decline
                else:
                    slope = slopes["baseline"]
                
                # Apply slope to anchored 2025 baseline
                # For log-linear model: log10(cost) = log10(cost_2025) + slope * (year - 2025)
                log_cost_2025 = np.log10(target_2025_per_billion)
                years_from_2025 = year - 2025
                log_cost = log_cost_2025 + slope * years_from_2025
                cost_per_billion = 10 ** log_cost
                
                # Apply floor
                floor_per_billion = target_2025_per_billion * floor_factor
                cost_per_billion = max(cost_per_billion, floor_per_billion)
                
                c_read = cost_per_billion / 1e9
                return c_read
            
            # Fallback: if we can't use OWID slopes, use old method
            # Check if we have the year in forecasts
            if year in df_forecast["year"].values:
                row = df_forecast[df_forecast["year"] == year].iloc[0]
                
                # OWID data is only used for trend (relative decline), not for flooring
                # If the OWID value is at its floor (mean == lo), we need to continue
                # the trend naturally instead of using the floored value
                mean_at_owid_floor = abs(row["seq_cost_per_billion_£_mean"] - row["seq_cost_per_billion_£_lo"]) < 0.01
                
                # Map scenario to forecast column, but for conservative we'll extrapolate
                if scenario == "conservative":
                    # Lower bound is always at OWID floor - will extrapolate below
                    cost_per_billion_owid = row["seq_cost_per_billion_£_lo"]
                elif scenario == "baseline":
                    cost_per_billion_owid = row["seq_cost_per_billion_£_mean"]
                elif scenario == "aggressive":
                    cost_per_billion_owid = row["seq_cost_per_billion_£_hi"]
                else:
                    # Fall back to mean
                    cost_per_billion_owid = row["seq_cost_per_billion_£_mean"]
                
                # For conservative (lower bound), it's always at OWID floor, so we need to extrapolate
                # using the mean trend (regardless of whether mean is at floor)
                if scenario == "conservative":
                    # Lower bound is at OWID floor - extrapolate using mean trend
                    # Use the most recent year (year - 1) if available, otherwise find last non-floored year
                    df_before = df_forecast[df_forecast["year"] < year].copy()
                    if len(df_before) > 0:
                        # First try the most recent year (year - 1)
                        prev_year = year - 1
                        prev_year_used = False
                        if prev_year in df_before["year"].values:
                            prev_row = df_forecast[df_forecast["year"] == prev_year].iloc[0]
                            prev_mean = prev_row["seq_cost_per_billion_£_mean"]
                            prev_lo = prev_row["seq_cost_per_billion_£_lo"]
                            # Check if prev_mean is at floor
                            prev_mean_at_floor = abs(prev_mean - prev_lo) < 0.01
                            
                            # Calculate the ratio between mean and lo
                            # If prev_mean is at floor, find a non-floored year to get the ratio
                            if prev_mean_at_floor:
                                # Find a non-floored year to get lo_ratio
                                for check_year in sorted(df_before[df_before["year"] < prev_year]["year"], reverse=True):
                                    check_row = df_forecast[df_forecast["year"] == check_year].iloc[0]
                                    if abs(check_row["seq_cost_per_billion_£_mean"] - check_row["seq_cost_per_billion_£_lo"]) >= 0.01:
                                        lo_ratio = check_row["seq_cost_per_billion_£_lo"] / check_row["seq_cost_per_billion_£_mean"]
                                        break
                                else:
                                    lo_ratio = 0.64  # Default ratio from data
                            else:
                                lo_ratio = prev_lo / prev_mean if prev_mean > 0 else 0.5
                            
                            # Try to use current year's mean if it's not at floor
                            if not mean_at_owid_floor:
                                # Calculate mean's decline rate
                                current_mean = row["seq_cost_per_billion_£_mean"]
                                
                                # If prev_mean is at floor, we need to extrapolate it from a non-floored year
                                if prev_mean_at_floor:
                                    # Find previous non-floored mean to extrapolate
                                    for check_year in sorted(df_before[df_before["year"] < prev_year]["year"], reverse=True):
                                        check_row = df_forecast[df_forecast["year"] == check_year].iloc[0]
                                        if abs(check_row["seq_cost_per_billion_£_mean"] - check_row["seq_cost_per_billion_£_lo"]) >= 0.01:
                                            check_mean = check_row["seq_cost_per_billion_£_mean"]
                                            # Extrapolate prev_mean from check_mean using trend
                                            years_back = prev_year - check_year
                                            # Find decline rate from even earlier year if available
                                            if check_year > df_forecast["year"].min():
                                                prev_check_year = df_forecast[df_forecast["year"] < check_year]["year"].max()
                                                prev_check_row = df_forecast[df_forecast["year"] == prev_check_year].iloc[0]
                                                if abs(prev_check_row["seq_cost_per_billion_£_mean"] - prev_check_row["seq_cost_per_billion_£_lo"]) >= 0.01:
                                                    prev_check_mean = prev_check_row["seq_cost_per_billion_£_mean"]
                                                    mean_decline = check_mean / prev_check_mean
                                                    prev_mean = check_mean * (mean_decline ** years_back)
                                                    break
                                    else:
                                        # No non-floored year found, use current_mean to estimate
                                        prev_mean = current_mean / 0.85  # Rough estimate
                                
                                mean_decline_rate = current_mean / prev_mean if prev_mean > 0 else 0.85
                                
                                # For conservative (optimistic), apply faster decline
                                # Use 1.15x the mean decline rate (15% faster decline)
                                conservative_decline_rate = mean_decline_rate ** 1.15
                                
                                # Extrapolate mean forward with faster decline, then apply lo_ratio
                                # This ensures we use the mean trend, not the floored prev_lo
                                extrapolated_mean = prev_mean * conservative_decline_rate
                                cost_per_billion_owid = extrapolated_mean * lo_ratio
                                prev_year_used = True
                        
                        # If most recent year not available or mean at floor, find last non-floored year
                        if not prev_year_used:
                            for prev_year in sorted(df_before["year"], reverse=True):
                                prev_row = df_forecast[df_forecast["year"] == prev_year].iloc[0]
                                if abs(prev_row["seq_cost_per_billion_£_mean"] - prev_row["seq_cost_per_billion_£_lo"]) >= 0.01:
                                    # Found a non-floored mean, use it to extrapolate lower bound
                                    prev_mean = prev_row["seq_cost_per_billion_£_mean"]
                                    prev_lo = prev_row["seq_cost_per_billion_£_lo"]
                                    # Calculate the ratio between mean and lo
                                    if prev_mean > 0:
                                        lo_ratio = prev_lo / prev_mean
                                    else:
                                        lo_ratio = 0.5  # Default ratio
                                    
                                    # Mean is at floor, need to extrapolate using trend
                                    # Use the mean's decline rate and apply faster decline for conservative
                                    years_diff = year - prev_year
                                    
                                    # Calculate mean's annual decline rate from recent trend
                                    if prev_year > df_forecast["year"].min():
                                        prev_prev_year = df_forecast[df_forecast["year"] < prev_year]["year"].max()
                                        prev_prev_row = df_forecast[df_forecast["year"] == prev_prev_year].iloc[0]
                                        prev_prev_mean = prev_prev_row["seq_cost_per_billion_£_mean"]
                                        
                                        if abs(prev_prev_mean - prev_prev_row["seq_cost_per_billion_£_lo"]) >= 0.01:
                                            # Calculate annual decline rate from mean trend
                                            log_prev = np.log(prev_mean)
                                            log_prev_prev = np.log(prev_prev_mean)
                                            annual_decline_rate = (log_prev_prev - log_prev) / (prev_year - prev_prev_year)
                                            
                                            # For conservative, apply faster decline (1.15x the decline rate)
                                            conservative_decline_rate = annual_decline_rate * 1.15
                                            
                                            # Extrapolate mean forward with faster decline
                                            log_cost_mean = log_prev - conservative_decline_rate * years_diff
                                            extrapolated_mean = np.exp(log_cost_mean)
                                            
                                            # Apply the lo_ratio to get lower bound
                                            cost_per_billion_owid = extrapolated_mean * lo_ratio
                                        else:
                                            # Need to go back further to find trend
                                            # Use simple multiplicative decline with faster rate
                                            if prev_year > df_forecast["year"].min():
                                                # Find mean decline rate from two steps back
                                                prev_prev_prev_year = df_forecast[df_forecast["year"] < prev_prev_year]["year"].max()
                                                if not pd.isna(prev_prev_prev_year):
                                                    prev_prev_prev_row = df_forecast[df_forecast["year"] == prev_prev_prev_year].iloc[0]
                                                    prev_prev_prev_mean = prev_prev_prev_row["seq_cost_per_billion_£_mean"]
                                                    if prev_prev_prev_mean > 0:
                                                        # Calculate mean decline rate
                                                        mean_decline_rate = prev_mean / prev_prev_prev_mean
                                                        # Apply faster decline (1.15x)
                                                        conservative_decline_rate = mean_decline_rate ** 1.15
                                                        # Extrapolate mean
                                                        extrapolated_mean = prev_mean * (conservative_decline_rate ** years_diff)
                                                        # Apply lo_ratio
                                                        cost_per_billion_owid = extrapolated_mean * lo_ratio
                                                    else:
                                                        # Fallback: use default faster decline
                                                        cost_per_billion_owid = prev_mean * lo_ratio * (0.85 ** years_diff)
                                                else:
                                                    cost_per_billion_owid = prev_mean * lo_ratio * (0.85 ** years_diff)
                                            else:
                                                cost_per_billion_owid = prev_mean * lo_ratio * (0.85 ** years_diff)
                                    else:
                                        # No previous year, use faster decline from current mean
                                        cost_per_billion_owid = prev_mean * lo_ratio * (0.85 ** years_diff)
                                else:
                                    cost_per_billion_owid = prev_mean * lo_ratio
                                break
                        else:
                            # All previous values at floor, use current value
                            cost_per_billion_owid = row["seq_cost_per_billion_£_lo"]
                    else:
                        # No previous years, use current value
                        cost_per_billion_owid = row["seq_cost_per_billion_£_lo"]
                elif mean_at_owid_floor and scenario == "baseline":
                    # Mean hit OWID floor - continue trend from last non-floored value
                    # Find the last year where mean wasn't at floor
                    df_before = df_forecast[df_forecast["year"] < year].copy()
                    if len(df_before) > 0:
                        # Get the last non-floored mean value
                        for prev_year in sorted(df_before["year"], reverse=True):
                            prev_row = df_forecast[df_forecast["year"] == prev_year].iloc[0]
                            if abs(prev_row["seq_cost_per_billion_£_mean"] - prev_row["seq_cost_per_billion_£_lo"]) >= 0.01:
                                # Found a non-floored value, extrapolate trend
                                prev_mean = prev_row["seq_cost_per_billion_£_mean"]
                                # Calculate annual decline rate
                                if prev_year < year:
                                    years_diff = year - prev_year
                                    # Use log-linear extrapolation
                                    log_prev = np.log(prev_mean)
                                    # Estimate decline from previous trend
                                    if prev_year > df_forecast["year"].min():
                                        prev_prev_year = df_forecast[df_forecast["year"] < prev_year]["year"].max()
                                        prev_prev_row = df_forecast[df_forecast["year"] == prev_prev_year].iloc[0]
                                        prev_prev_mean = prev_prev_row["seq_cost_per_billion_£_mean"]
                                        if abs(prev_prev_mean - prev_prev_row["seq_cost_per_billion_£_lo"]) >= 0.01:
                                            log_prev_prev = np.log(prev_prev_mean)
                                            annual_decline_rate = (log_prev_prev - log_prev) / (prev_year - prev_prev_year)
                                            log_cost = log_prev - annual_decline_rate * years_diff
                                            cost_per_billion_owid = np.exp(log_cost)
                                        else:
                                            cost_per_billion_owid = prev_mean
                                    else:
                                        cost_per_billion_owid = prev_mean
                                else:
                                    cost_per_billion_owid = prev_mean
                                break
                        else:
                            # All previous values at floor, use current value
                            cost_per_billion_owid = row["seq_cost_per_billion_£_mean"]
                    else:
                        # No previous years, use current value
                        cost_per_billion_owid = row["seq_cost_per_billion_£_mean"]
                    
                    # cost_per_billion_owid has been updated with extrapolated value
                    pass
                
                # Calculate relative decline rate from OWID and apply to anchored baseline
                # Each scenario uses its own 2025 baseline to calculate decline rate,
                # ensuring monotonic decline while all start at the same anchor point
                if scenario == "conservative":
                    # For conservative, we extrapolated from mean trend, so we need to use
                    # the extrapolated 2025 lower bound (based on mean trend), not the floored OWID value
                    # The key insight: we should use the same extrapolation method we use for forward years
                    # Find the first non-floored year after 2025 to get the trend
                    row_2025 = df_forecast[df_forecast["year"] == BASE_YEAR].iloc[0]
                    if abs(row_2025["seq_cost_per_billion_£_mean"] - row_2025["seq_cost_per_billion_£_lo"]) >= 0.01:
                        # 2025 mean is not at floor, use actual ratio
                        owid_2025_baseline = owid_2025_lo
                    else:
                        # 2025 mean is at floor, need to extrapolate backwards
                        # Find first non-floored year to get the trend and ratio
                        for check_year in sorted(df_forecast[df_forecast["year"] > BASE_YEAR]["year"]):
                            check_row = df_forecast[df_forecast["year"] == check_year].iloc[0]
                            if abs(check_row["seq_cost_per_billion_£_mean"] - check_row["seq_cost_per_billion_£_lo"]) >= 0.01:
                                # Found non-floored year, get ratio and extrapolate backwards
                                check_mean = check_row["seq_cost_per_billion_£_mean"]
                                check_lo = check_row["seq_cost_per_billion_£_lo"]
                                lo_ratio = check_lo / check_mean
                                
                                # Extrapolate 2025 mean backwards from this year using mean trend
                                # Find previous non-floored year to get decline rate
                                for prev_check_year in sorted(df_forecast[df_forecast["year"] < check_year]["year"], reverse=True):
                                    prev_check_row = df_forecast[df_forecast["year"] == prev_check_year].iloc[0]
                                    if abs(prev_check_row["seq_cost_per_billion_£_mean"] - prev_check_row["seq_cost_per_billion_£_lo"]) >= 0.01:
                                        prev_check_mean = prev_check_row["seq_cost_per_billion_£_mean"]
                                        # Calculate mean decline rate
                                        mean_decline = check_mean / prev_check_mean
                                        # Extrapolate backwards to 2025
                                        years_back = check_year - BASE_YEAR
                                        mean_2025_extrapolated = check_mean / (mean_decline ** years_back)
                                        # Apply lo_ratio
                                        owid_2025_baseline = mean_2025_extrapolated * lo_ratio
                                        break
                                else:
                                    # No previous non-floored year, use simple ratio
                                    owid_2025_baseline = owid_2025_mean * lo_ratio
                                break
                        else:
                            # All years at floor, use default ratio
                            owid_2025_baseline = owid_2025_mean * 0.64  # Approximate ratio from data
                elif scenario == "baseline":
                    # Use mean baseline for relative decline
                    owid_2025_baseline = owid_2025_mean
                elif scenario == "aggressive":
                    # Use upper bound baseline for relative decline
                    owid_2025_baseline = owid_2025_hi
                else:
                    owid_2025_baseline = owid_2025_mean
                
                # Calculate relative decline from scenario's own 2025 baseline
                relative_decline = cost_per_billion_owid / owid_2025_baseline
                # Apply to anchored 2025 baseline (all scenarios start at same point)
                cost_per_billion_scaled = target_2025_per_billion * relative_decline
                
                # Apply our floor based on scaled 2025 baseline
                # This is independent of OWID's floor - we use OWID only for trend
                floor_per_billion = target_2025_per_billion * floor_factor
                cost_per_billion = max(cost_per_billion_scaled, floor_per_billion)
                
                # Convert to per-read cost
                c_read = cost_per_billion / 1e9
                return c_read
            elif year < df_forecast["year"].min():
                # Extrapolate backwards from first available year using OWID trend
                # Get first two years to calculate trend
                first_year = df_forecast["year"].min()
                second_year = df_forecast[df_forecast["year"] > first_year]["year"].min()
                
                row_first = df_forecast[df_forecast["year"] == first_year].iloc[0]
                row_second = df_forecast[df_forecast["year"] == second_year].iloc[0]
                
                # Map scenario to forecast column
                if scenario == "conservative":
                    col = "seq_cost_per_billion_£_lo"
                elif scenario == "baseline":
                    col = "seq_cost_per_billion_£_mean"
                elif scenario == "aggressive":
                    col = "seq_cost_per_billion_£_hi"
                else:
                    col = "seq_cost_per_billion_£_mean"
                
                cost_first = row_first[col]
                cost_second = row_second[col]
                
                # Calculate annual decline rate (on log scale for exponential extrapolation)
                if cost_first > 0 and cost_second > 0:
                    # Log-linear trend: log(cost) = a + b * year
                    # b = (log(cost_second) - log(cost_first)) / (second_year - first_year)
                    log_cost_first = np.log(cost_first)
                    log_cost_second = np.log(cost_second)
                    b = (log_cost_second - log_cost_first) / (second_year - first_year)
                    
                    # Extrapolate backwards: log(cost_year) = log(cost_first) + b * (year - first_year)
                    log_cost_year = log_cost_first + b * (year - first_year)
                    cost_per_billion_owid = np.exp(log_cost_year)
                else:
                    # Fallback: use first year value if we can't calculate trend
                    cost_per_billion_owid = cost_first
                
                # Calculate relative decline rate and apply to anchored baseline
                relative_decline = cost_per_billion_owid / owid_2025_mean
                cost_per_billion = target_2025_per_billion * relative_decline
                
                # Apply floor based on scaled 2025 baseline
                floor_per_billion = target_2025_per_billion * floor_factor
                cost_per_billion = max(cost_per_billion, floor_per_billion)
                
                c_read = cost_per_billion / 1e9
                return c_read
            else:
                # Year not in forecasts, interpolate if within range
                if (df_forecast["year"].min() <= year <= df_forecast["year"].max()):
                    # Interpolate
                    if scenario == "conservative":
                        col = "seq_cost_per_billion_£_lo"
                    elif scenario == "baseline":
                        col = "seq_cost_per_billion_£_mean"
                    elif scenario == "aggressive":
                        col = "seq_cost_per_billion_£_hi"
                    else:
                        col = "seq_cost_per_billion_£_mean"
                    
                    cost_per_billion_owid = np.interp(year, df_forecast["year"], df_forecast[col])
                    
                    # Calculate relative decline rate and apply to anchored baseline
                    relative_decline = cost_per_billion_owid / owid_2025_mean
                    cost_per_billion = target_2025_per_billion * relative_decline
                    
                    # Apply floor based on scaled 2025 baseline
                    floor_per_billion = target_2025_per_billion * floor_factor
                    cost_per_billion = max(cost_per_billion, floor_per_billion)
                    
                    c_read = cost_per_billion / 1e9
                    return c_read
    
    # Fallback to exponential decline model
    if scenario == "conservative":
        r = FORECAST_R_CONSERVATIVE
    elif scenario == "baseline":
        r = FORECAST_R_BASELINE
    elif scenario == "aggressive":
        r = FORECAST_R_AGGRESSIVE
    else:
        raise ValueError(f"Unknown scenario: {scenario}. Must be 'conservative', 'baseline', or 'aggressive'")
    
    t0 = BASE_YEAR
    dt = max(0, year - t0)
    
    c = c_read_2025 * ((1 - r) ** dt)
    floor_val = c_read_2025 * floor_factor
    
    return max(c, floor_val)


def forecast_proc_cost(
    year: int,
    proc_cost_2025: float,
    annual_decline: float = 0.0,
) -> float:
    """
    Forecast per-sample processing cost for a given year.
    
    Uses exponential decline model: proc_cost_year = proc_cost_2025 * (1 - annual_decline)^(year - 2025)
    Default annual_decline=0 means flat in real terms.
    
    Parameters:
    -----------
    year : int
        Target year (>= 2025)
    proc_cost_2025 : float
        Base processing cost in 2025 (GBP)
    annual_decline : float
        Annual fractional decline (default 0.0, i.e., flat)
    
    Returns:
    --------
    float
        Forecasted processing cost (GBP)
    """
    t0 = BASE_YEAR
    dt = max(0, year - t0)
    
    return proc_cost_2025 * ((1 - annual_decline) ** dt)


@dataclass
class CostParams:
    """
    Cost parameters for a specific year and scenario.
    
    Attributes:
    -----------
    year : int
        Year for these cost parameters
    proc_cost : float
        Per-sample processing cost (GBP)
    c_read : float
        Marginal cost per read (GBP)
    scenario : str
        Uncertainty scenario used ("conservative" = lower bound/optimistic, 
        "baseline" = mean, "aggressive" = upper bound/pessimistic)
        Note: These represent uncertainty bounds from OWID forecasts, not decline rate scenarios.
    """
    year: int
    proc_cost: float
    c_read: float
    scenario: str


def make_cost_params_for_year(
    year: int,
    scenario: str,
    base_cost_params_2025: CostParams2025,
    proc_annual_decline: float = 0.0,
    use_owid_forecasts: bool = True,
    owid_forecast_file: str = "data/sequencing_cost_forecasts.csv",
) -> CostParams:
    """
    Create CostParams for a specific year by forecasting from 2025 base.
    
    Uses OWID-based forecasts if available, otherwise falls back to exponential decline.
    
    Parameters:
    -----------
    year : int
        Target year (>= 2025)
    scenario : str
        Uncertainty scenario for sequencing cost: "conservative" (lower bound = optimistic), 
        "baseline" (mean), "aggressive" (upper bound = pessimistic)
        Note: These represent uncertainty bounds from OWID forecasts, not decline rate scenarios.
    base_cost_params_2025 : CostParams2025
        Base cost parameters for 2025
    proc_annual_decline : float
        Annual decline rate for processing cost (default 0.0, flat)
    use_owid_forecasts : bool
        Whether to use OWID-based forecasts if available (default True)
    owid_forecast_file : str
        Path to OWID forecasts CSV
        
    Returns:
    --------
    CostParams
        Cost parameters for the specified year
    """
    c_read_year = forecast_c_read(
        year, scenario, base_cost_params_2025.c_read,
        use_owid_forecasts=use_owid_forecasts,
        owid_forecast_file=owid_forecast_file,
    )
    proc_year = forecast_proc_cost(year, base_cost_params_2025.proc_cost, proc_annual_decline)
    
    return CostParams(year=year, proc_cost=proc_year, c_read=c_read_year, scenario=scenario)


def cost_per_sample_year(n: int, cost_params_year: CostParams) -> float:
    """
    Compute cost per sample for a given year's cost parameters.
    
    Formula: cost_per_sample(n) = proc_cost + c_read * n
    
    Parameters:
    -----------
    n : int
        Sequencing depth (total reads per sample)
    cost_params_year : CostParams
        Cost parameters for a specific year
    
    Returns:
    --------
    float
        Cost per sample (GBP)
    """
    return cost_params_year.proc_cost + cost_params_year.c_read * n


def annual_cost_per_site_year(
    n: int,
    cost_params_year: CostParams,
    freq_per_week: float = 1.0,
) -> float:
    """
    Compute annual cost per sentinel site for a given year's cost parameters.
    
    Formula: annual_cost_per_site = 52 * freq_per_week * cost_per_sample_year(n)
    
    Parameters:
    -----------
    n : int
        Sequencing depth (total reads per sample)
    cost_params_year : CostParams
        Cost parameters for a specific year
    freq_per_week : float
        Samples per week per site (default 1.0)
    
    Returns:
    --------
    float
        Annual cost per sentinel site (GBP)
    """
    return 52.0 * freq_per_week * cost_per_sample_year(n, cost_params_year)


# ============================================================================
# UK-wide Monitoring Scheme Costs
# ============================================================================

# Default UK site counts (based on typical wastewater surveillance network)
UK_STW_COUNT = 302  # Sewage Treatment Works
UK_STS_COUNT = 197  # Sewer Network Sites (Sewer Treatment Sites)
UK_TOTAL_SITES = UK_STW_COUNT + UK_STS_COUNT  # 499 total sites


def annual_cost_uk_wide(
    n: int,
    cost_params: CostParams2025,
    num_stw: int = UK_STW_COUNT,
    num_sts: int = UK_STS_COUNT,
    freq_per_week: float = 1.0,
) -> float:
    """
    Compute total annual cost for UK-wide monitoring scheme.
    
    Formula: total_cost = (num_stw + num_sts) * 52 * freq_per_week * cost_per_sample(n)
    
    Parameters:
    -----------
    n : int
        Sequencing depth (total reads per sample)
    cost_params : CostParams2025
        Cost parameters for 2025
    num_stw : int
        Number of Sewage Treatment Works (default 302)
    num_sts : int
        Number of Sewer Network Sites (default 197)
    freq_per_week : float
        Samples per week per site (default 1.0)
    
    Returns:
    --------
    float
        Total annual cost for UK-wide monitoring scheme (GBP)
    """
    total_sites = num_stw + num_sts
    cost_per_sample_val = cost_per_sample(n, cost_params)
    total_samples_per_year = total_sites * 52.0 * freq_per_week
    return total_samples_per_year * cost_per_sample_val


def annual_cost_uk_wide_year(
    n: int,
    cost_params_year: CostParams,
    num_stw: int = UK_STW_COUNT,
    num_sts: int = UK_STS_COUNT,
    freq_per_week: float = 1.0,
) -> float:
    """
    Compute total annual cost for UK-wide monitoring scheme for a given year.
    
    Formula: total_cost = (num_stw + num_sts) * 52 * freq_per_week * cost_per_sample_year(n)
    
    Parameters:
    -----------
    n : int
        Sequencing depth (total reads per sample)
    cost_params_year : CostParams
        Cost parameters for a specific year
    num_stw : int
        Number of Sewage Treatment Works (default 302)
    num_sts : int
        Number of Sewer Network Sites (default 197)
    freq_per_week : float
        Samples per week per site (default 1.0)
    
    Returns:
    --------
    float
        Total annual cost for UK-wide monitoring scheme (GBP)
    """
    total_sites = num_stw + num_sts
    cost_per_sample_val = cost_per_sample_year(n, cost_params_year)
    total_samples_per_year = total_sites * 52.0 * freq_per_week
    return total_samples_per_year * cost_per_sample_val


def plan_depth_for_class(
    class_name: str,
    I_star: float,
    T: int,
    gamma: float,
    sigma_log: float = 0.5,
    K_inner: int = 1000,
    cost_params: Optional[CostParams2025] = None,
    freq_per_week: float = 1.0,
    cost_scenario: str = "baseline",
    forecast_years: Optional[range] = None,
    proc_annual_decline: float = 0.0,
    mixture_weights: Optional[Dict[str, float]] = None,
    data_filepath: str = "data/ra_1pct_posterior_draws.csv",
    n_min: float = 1e6,
    n_max: float = 1e10,
    num_grid: int = 25,
    random_state: Optional[Union[int, np.random.Generator]] = None,
) -> Dict:
    """
    High-level function to plan sequencing depth for a given class.
    
    This function:
    1. Loads RA_1pct draws from CSV
    2. Builds class_priors
    3. If class_name != "unknown", uses that class's prior
    4. If class_name == "unknown", builds mixture RA_samples
    5. Calls choose_depth() to get n_recommended
    6. Computes annual cost with provided cost parameters
    7. Optionally forecasts costs for future years
    
    Parameters:
    -----------
    class_name : str
        Class name (e.g., "DNA", "RNA_respiratory", "RNA_enteric", "unknown")
    I_star : float
        Target weekly incidence (e.g., 0.01 for 1%)
    T : int
        Detection threshold
    gamma : float
        Target detection probability
    sigma_log : float
        Dispersion parameter on log scale (default 0.5)
    K_inner : int
        Number of inner Monte Carlo samples (default 1000)
    cost_params : CostParams2025, optional
        Cost parameters for 2025. If None, uses defaults (mid level, all-in).
    freq_per_week : float
        Samples per week per site (default 1.0)
    cost_scenario : str
        Uncertainty scenario for future years: "conservative" (lower bound = optimistic), 
        "baseline" (mean), "aggressive" (upper bound = pessimistic) (default "baseline")
        Note: These represent uncertainty bounds from OWID forecasts, not decline rate scenarios.
    forecast_years : range, optional
        Years to forecast costs for (e.g., range(2025, 2036)). If None, no forecasting.
    proc_annual_decline : float
        Annual decline rate for processing cost in forecasts (default 0.0, flat)
    mixture_weights : Dict[str, float], optional
        Class weights for unknown-class mixture (default: uniform)
    data_filepath : str
        Path to RA posterior CSV file
    n_min : float
        Minimum n for grid search
    n_max : float
        Maximum n for grid search
    num_grid : int
        Number of grid points
    random_state : int or np.random.Generator, optional
        Random seed or generator
    
    Returns:
    --------
    Dict
        Dictionary with:
        - class_name
        - I_star
        - T, gamma, sigma_log
        - n_recommended
        - p_det_at_n
        - cost_per_sample_2025
        - annual_cost_per_site_2025
        - cost_forecast: dict mapping year to annual_cost (if forecast_years provided)
        - n_grid, p_det_grid (from choose_depth)
    """
    # Default cost parameters (2025, mid level, all-in)
    if cost_params is None:
        cost_params = make_cost_params_2025(proc_level="mid", all_in=True)
    
    # Load data and build priors
    print(f"Loading data from {data_filepath}...")
    df = load_ra_data(data_filepath)
    class_priors = build_class_priors(df)
    
    # Get RA samples
    if class_name == "unknown":
        print(f"Sampling from unknown-class mixture...")
        RA_samples = sample_unknown_RA(
            class_priors=class_priors,
            weights=mixture_weights,
            I_star=I_star,
            M_total=min(1000, sum(len(v) for v in class_priors.values())),
            random_state=random_state,
        )
    else:
        if class_name not in class_priors:
            raise ValueError(
                f"Class '{class_name}' not found. Available classes: {list(class_priors.keys())}"
            )
        print(f"Using class '{class_name}' prior...")
        RA_samples = scale_RA_to_incidence(class_priors[class_name], I_star)
        # Use subset if too large for performance
        if len(RA_samples) > 10000:
            rng = np.random.default_rng(random_state)
            RA_samples = rng.choice(RA_samples, size=10000, replace=False)
    
    print(f"Using {len(RA_samples)} RA samples")
    
    # Choose depth
    result = choose_depth(
        RA_samples=RA_samples,
        T=T,
        gamma=gamma,
        sigma_log=sigma_log,
        K_inner=K_inner,
        n_min=n_min,
        n_max=n_max,
        num_grid=num_grid,
        random_state=random_state,
    )
    
    # Compute 2025 costs
    if result["n_recommended"] is not None:
        cost_per_sample_2025 = cost_per_sample(n=result["n_recommended"], cost_params=cost_params)
        annual_cost_2025 = annual_cost_per_site(
            n=result["n_recommended"],
            cost_params=cost_params,
            freq_per_week=freq_per_week,
        )
    else:
        cost_per_sample_2025 = None
        annual_cost_2025 = None
    
    # Forecast costs for future years if requested
    cost_forecast = {}
    if forecast_years is not None and result["n_recommended"] is not None:
        # Check if OWID forecasts are available
        owid_forecasts = load_owid_forecasts()
        using_owid = owid_forecasts is not None
        if using_owid:
            print(f"Forecasting costs for years {min(forecast_years)}-{max(forecast_years)} (scenario: {cost_scenario}, using OWID-based forecasts)...")
        else:
            print(f"Forecasting costs for years {min(forecast_years)}-{max(forecast_years)} (scenario: {cost_scenario}, using exponential decline model)...")
        for year in forecast_years:
            cost_params_year = make_cost_params_for_year(
                year=year,
                scenario=cost_scenario,
                base_cost_params_2025=cost_params,
                proc_annual_decline=proc_annual_decline,
                use_owid_forecasts=using_owid,
            )
            annual_cost_year = annual_cost_per_site_year(
                n=result["n_recommended"],
                cost_params_year=cost_params_year,
                freq_per_week=freq_per_week,
            )
            cost_forecast[year] = annual_cost_year
    
    # Build result dictionary
    return {
        "class_name": class_name,
        "I_star": I_star,
        "T": T,
        "gamma": gamma,
        "sigma_log": sigma_log,
        "n_recommended": result["n_recommended"],
        "p_det_at_n": result["p_det_at_n"],
        "cost_per_sample_2025": cost_per_sample_2025,
        "annual_cost_per_site_2025": annual_cost_2025,
        "cost_forecast": cost_forecast if cost_forecast else None,
        "n_grid": result["n_grid"],
        "p_det_grid": result["p_det_grid"],
    }

