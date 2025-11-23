#!/usr/bin/env python3
"""
Binomial model with lognormal overdispersion for read counts.

For a fixed read threshold T, finds the number of total reads required
to hit at least T viral reads with probability p%.
"""

import numpy as np
from scipy import stats
from scipy.optimize import brentq
from typing import Optional, Tuple


def binomial_with_lognormal_overdispersion(
    n_total: int,
    mean_ra: float,
    sigma_ra: float,
    n_samples: int = 10000,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """
    Sample viral read counts from a binomial model with lognormal overdispersion.
    
    The model:
    - Relative abundance RA ~ Lognormal(log(mean_ra) - 0.5*sigma_ra^2, sigma_ra)
      (parameterized so that E[RA] = mean_ra)
    - Success probability p = RA (clamped to [0, 1])
    - Viral reads y ~ Binomial(n_total, p)
    
    Parameters:
    -----------
    n_total : int
        Total number of reads
    mean_ra : float
        Mean relative abundance (expected value of RA)
    sigma_ra : float
        Standard deviation parameter for lognormal distribution (on log scale)
    n_samples : int
        Number of samples to generate
    random_state : int, optional
        Random seed for reproducibility
    
    Returns:
    --------
    np.ndarray
        Array of viral read counts
    """
    rng = np.random.default_rng(random_state)
    
    # Parameterize lognormal so E[RA] = mean_ra
    # If X ~ Lognormal(mu, sigma), then E[X] = exp(mu + 0.5*sigma^2)
    # So we need: mu = log(mean_ra) - 0.5*sigma_ra^2
    mu_ra = np.log(mean_ra) - 0.5 * sigma_ra**2
    
    # Sample relative abundances from lognormal
    ra_samples = rng.lognormal(mean=mu_ra, sigma=sigma_ra, size=n_samples)
    
    # Clamp to [0, 1] for probability
    p_samples = np.clip(ra_samples, 0.0, 1.0)
    
    # Sample binomial counts
    viral_reads = rng.binomial(n=n_total, p=p_samples)
    
    return viral_reads


def probability_above_threshold(
    n_total: int,
    threshold: int,
    mean_ra: float,
    sigma_ra: float,
    n_samples: int = 10000,
    random_state: Optional[int] = None,
) -> float:
    """
    Calculate the probability that viral reads >= threshold.
    
    Parameters:
    -----------
    n_total : int
        Total number of reads
    threshold : int
        Minimum number of viral reads required
    mean_ra : float
        Mean relative abundance
    sigma_ra : float
        Standard deviation parameter for lognormal distribution
    n_samples : int
        Number of Monte Carlo samples for estimation
    random_state : int, optional
        Random seed for reproducibility
    
    Returns:
    --------
    float
        Probability that viral_reads >= threshold
    """
    viral_reads = binomial_with_lognormal_overdispersion(
        n_total=n_total,
        mean_ra=mean_ra,
        sigma_ra=sigma_ra,
        n_samples=n_samples,
        random_state=random_state,
    )
    
    return np.mean(viral_reads >= threshold)


def find_reads_for_threshold(
    threshold: int,
    mean_ra: float,
    sigma_ra: float,
    target_probability: float = 0.9,
    n_samples: int = 10000,
    random_state: Optional[int] = None,
    n_min: int = 100,
    n_max: Optional[int] = None,
) -> Tuple[int, float]:
    """
    Find the number of total reads required to hit at least threshold viral reads
    with target_probability probability.
    
    Uses binary search to find the minimum n_total such that
    P(viral_reads >= threshold) >= target_probability.
    
    Parameters:
    -----------
    threshold : int
        Minimum number of viral reads required (T)
    mean_ra : float
        Mean relative abundance
    sigma_ra : float
        Standard deviation parameter for lognormal distribution
    target_probability : float
        Target probability (default 0.9 for 90%)
    n_samples : int
        Number of Monte Carlo samples for probability estimation
    random_state : int, optional
        Random seed for reproducibility
    n_min : int
        Minimum number of reads to search from
    n_max : int, optional
        Maximum number of reads to search to (if None, will search until found)
    
    Returns:
    --------
    Tuple[int, float]
        (n_total, actual_probability) - number of reads needed and actual probability achieved
    """
    rng = np.random.default_rng(random_state)
    
    # First, check if n_min already gives us enough probability
    prob_min = probability_above_threshold(
        n_total=n_min,
        threshold=threshold,
        mean_ra=mean_ra,
        sigma_ra=sigma_ra,
        n_samples=n_samples,
        random_state=rng,
    )
    
    if prob_min >= target_probability:
        return n_min, prob_min
    
    # If n_max is not specified, start with a reasonable upper bound and expand if needed
    if n_max is None:
        # Start with a large but reasonable upper bound
        n_max = 10**12  # 1 trillion reads
        # We'll expand this if needed
    
    # Binary search
    n_low = n_min
    n_high = n_max
    
    # Expand upper bound if needed
    max_iterations = 50  # Prevent infinite loops
    iteration = 0
    
    while iteration < max_iterations:
        # Check current upper bound
        prob_high = probability_above_threshold(
            n_total=n_high,
            threshold=threshold,
            mean_ra=mean_ra,
            sigma_ra=sigma_ra,
            n_samples=n_samples,
            random_state=rng,
        )
        
        if prob_high >= target_probability:
            # We have an upper bound that works, proceed with binary search
            break
        else:
            # Expand the upper bound
            n_high = n_high * 10
            iteration += 1
            if iteration >= max_iterations:
                # If we've expanded too much, use the current n_high anyway
                # and return a warning via the probability
                break
    
    # Use a tolerance for convergence (relative to current range)
    tolerance = max(100, n_high // 10000)  # At least 100 reads, or 0.01% of current max
    
    # Binary search
    while n_high - n_low > tolerance:
        n_mid = (n_low + n_high) // 2
        prob_mid = probability_above_threshold(
            n_total=n_mid,
            threshold=threshold,
            mean_ra=mean_ra,
            sigma_ra=sigma_ra,
            n_samples=n_samples,
            random_state=rng,
        )
        
        if prob_mid >= target_probability:
            n_high = n_mid
        else:
            n_low = n_mid
    
    # Return the higher value to ensure we meet the threshold
    final_n = n_high
    final_prob = probability_above_threshold(
        n_total=final_n,
        threshold=threshold,
        mean_ra=mean_ra,
        sigma_ra=sigma_ra,
        n_samples=n_samples * 2,  # Use more samples for final estimate
        random_state=rng,
    )
    
    return final_n, final_prob


def estimate_parameters_from_data(
    viral_reads: np.ndarray,
    total_reads: np.ndarray,
) -> Tuple[float, float]:
    """
    Estimate mean_ra and sigma_ra from observed data.
    
    Parameters:
    -----------
    viral_reads : np.ndarray
        Array of observed viral read counts
    total_reads : np.ndarray
        Array of total read counts
    
    Returns:
    --------
    Tuple[float, float]
        (mean_ra, sigma_ra) estimated from data
    """
    # Calculate observed relative abundances
    observed_ra = viral_reads / total_reads
    
    # Remove zeros for lognormal fitting (or use a small pseudocount)
    # Use a small pseudocount to handle zeros
    pseudocount = np.min(observed_ra[observed_ra > 0]) / 10 if np.any(observed_ra > 0) else 1e-10
    observed_ra_adj = observed_ra + pseudocount
    
    # Fit lognormal distribution
    log_ra = np.log(observed_ra_adj)
    mean_log_ra = np.mean(log_ra)
    std_log_ra = np.std(log_ra)
    
    # Convert to parameters for our model
    # E[RA] = exp(mean_log_ra + 0.5*std_log_ra^2)
    mean_ra = np.exp(mean_log_ra + 0.5 * std_log_ra**2)
    sigma_ra = std_log_ra
    
    return mean_ra, sigma_ra


if __name__ == "__main__":
    # Example usage
    print("=" * 70)
    print("Binomial Model with Lognormal Overdispersion")
    print("=" * 70)
    
    # Example parameters
    threshold = 100
    target_prob = 0.9
    
    # Example: DNA virus (low RA) - using more realistic values
    print(f"\nExample 1: DNA virus (low relative abundance)")
    print(f"  Threshold T = {threshold}")
    print(f"  Target probability = {target_prob*100:.0f}%")
    
    # Using a higher RA value that's still realistic for DNA viruses
    # This represents a DNA virus at the upper end of the distribution
    mean_ra_dna = 1e-8  # Higher end of DNA range
    sigma_ra_dna = 1.5  # Moderate to high overdispersion
    
    print(f"  Mean RA = {mean_ra_dna:.2e}")
    print(f"  Sigma RA = {sigma_ra_dna:.2f}")
    
    try:
        n_reads_dna, prob_dna = find_reads_for_threshold(
            threshold=threshold,
            mean_ra=mean_ra_dna,
            sigma_ra=sigma_ra_dna,
            target_probability=target_prob,
            n_samples=5000,
            random_state=42,
            n_max=None,  # No upper limit
        )
        print(f"  Result: Need {n_reads_dna:,} total reads")
        print(f"  Actual probability: {prob_dna:.4f} ({prob_dna*100:.2f}%)")
    except Exception as e:
        print(f"  Error: {e}")
    
    # Example: RNA virus (higher RA) - using realistic values from data
    print(f"\nExample 2: RNA virus (higher relative abundance)")
    print(f"  Threshold T = {threshold}")
    print(f"  Target probability = {target_prob*100:.0f}%")
    
    # Using 0.9 quantile from RNA distribution
    mean_ra_rna = 3.7e-5  # 0.9 quantile from RNA data
    sigma_ra_rna = 1.5
    
    print(f"  Mean RA = {mean_ra_rna:.2e}")
    print(f"  Sigma RA = {sigma_ra_rna:.2f}")
    
    try:
        n_reads_rna, prob_rna = find_reads_for_threshold(
            threshold=threshold,
            mean_ra=mean_ra_rna,
            sigma_ra=sigma_ra_rna,
            target_probability=target_prob,
            n_samples=5000,
            random_state=42,
            n_max=None,  # No upper limit
        )
        print(f"  Result: Need {n_reads_rna:,} total reads")
        print(f"  Actual probability: {prob_rna:.4f} ({prob_rna*100:.2f}%)")
    except ValueError as e:
        print(f"  Error: {e}")
    
    print("\n" + "=" * 70)

