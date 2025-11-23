#!/usr/bin/env python3
"""Functions to sample from DNA, RNA, and mixture distributions of RA"""

import numpy as np
import pandas as pd
from typing import Optional


# Load data once at module level
_data_cache: Optional[dict] = None


def _load_data() -> dict:
    """Load and cache the data"""
    global _data_cache
    if _data_cache is not None:
        return _data_cache
    
    print("Loading fits_with_na_type.tsv...")
    df = pd.read_csv("fits_with_na_type.tsv", sep="\t")
    
    # Filter for Overall location only
    df_overall = df[df["location"] == "Overall"].copy()
    
    # Separate DNA and RNA
    dna_data = df_overall[df_overall["nucleic_acid_type"] == "DNA"]["ra_at_1in100"].values
    rna_data = df_overall[df_overall["nucleic_acid_type"] == "RNA"]["ra_at_1in100"].values
    
    _data_cache = {
        "dna": dna_data,
        "rna": rna_data,
    }
    
    print(f"Loaded {len(dna_data)} DNA samples and {len(rna_data)} RNA samples")
    return _data_cache


def sample_rna(size: int = 1, random_state: Optional[int] = None) -> np.ndarray:
    """
    Sample from the distribution of RNA-based viruses.
    
    Parameters:
    -----------
    size : int
        Number of samples to draw
    random_state : int, optional
        Random seed for reproducibility
    
    Returns:
    --------
    np.ndarray
        Array of sampled RA values from RNA viruses
    """
    data = _load_data()
    rng = np.random.default_rng(random_state)
    return rng.choice(data["rna"], size=size)


def sample_dna(size: int = 1, random_state: Optional[int] = None) -> np.ndarray:
    """
    Sample from the distribution of DNA-based viruses.
    
    Parameters:
    -----------
    size : int
        Number of samples to draw
    random_state : int, optional
        Random seed for reproducibility
    
    Returns:
    --------
    np.ndarray
        Array of sampled RA values from DNA viruses
    """
    data = _load_data()
    rng = np.random.default_rng(random_state)
    return rng.choice(data["dna"], size=size)


def sample_mixture(size: int = 1, prior_rna: float = 0.5, random_state: Optional[int] = None) -> np.ndarray:
    """
    Sample from the mixture distribution of RNA and DNA-based viruses.
    
    First selects RNA or DNA with probability given by prior_rna (default 0.5),
    then samples from the selected distribution.
    
    Parameters:
    -----------
    size : int
        Number of samples to draw
    prior_rna : float
        Prior probability of selecting RNA distribution (default 0.5)
    random_state : int, optional
        Random seed for reproducibility
    
    Returns:
    --------
    np.ndarray
        Array of sampled RA values from the mixture distribution
    """
    data = _load_data()
    rng = np.random.default_rng(random_state)
    
    # First, decide which distribution to sample from for each draw
    is_rna = rng.random(size) < prior_rna
    
    # Sample from appropriate distribution
    samples = np.zeros(size)
    samples[is_rna] = rng.choice(data["rna"], size=np.sum(is_rna))
    samples[~is_rna] = rng.choice(data["dna"], size=np.sum(~is_rna))
    
    return samples


def get_distribution_stats() -> dict:
    """
    Get summary statistics for DNA and RNA distributions.
    
    Returns:
    --------
    dict
        Dictionary with 'dna' and 'rna' keys, each containing summary statistics
    """
    data = _load_data()
    
    def stats(arr):
        return {
            "mean": np.mean(arr),
            "median": np.median(arr),
            "std": np.std(arr),
            "min": np.min(arr),
            "max": np.max(arr),
            "q25": np.percentile(arr, 25),
            "q75": np.percentile(arr, 75),
            "count": len(arr),
        }
    
    return {
        "dna": stats(data["dna"]),
        "rna": stats(data["rna"]),
    }


if __name__ == "__main__":
    # Example usage
    print("=" * 60)
    print("Example usage of sampling functions")
    print("=" * 60)
    
    # Get distribution statistics
    stats = get_distribution_stats()
    print("\nDistribution Statistics:")
    print(f"\nDNA viruses:")
    for key, value in stats["dna"].items():
        print(f"  {key}: {value:.2e}" if isinstance(value, float) else f"  {key}: {value}")
    
    print(f"\nRNA viruses:")
    for key, value in stats["rna"].items():
        print(f"  {key}: {value:.2e}" if isinstance(value, float) else f"  {key}: {value}")
    
    # Sample examples
    print("\n" + "=" * 60)
    print("Sampling examples (with random_state=42 for reproducibility)")
    print("=" * 60)
    
    print("\n5 samples from RNA distribution:")
    rna_samples = sample_rna(size=5, random_state=42)
    for i, val in enumerate(rna_samples, 1):
        print(f"  Sample {i}: {val:.2e}")
    
    print("\n5 samples from DNA distribution:")
    dna_samples = sample_dna(size=5, random_state=42)
    for i, val in enumerate(dna_samples, 1):
        print(f"  Sample {i}: {val:.2e}")
    
    print("\n10 samples from mixture distribution (prior_rna=0.5):")
    mixture_samples = sample_mixture(size=10, prior_rna=0.5, random_state=42)
    for i, val in enumerate(mixture_samples, 1):
        print(f"  Sample {i}: {val:.2e}")

