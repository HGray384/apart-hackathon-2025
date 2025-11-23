#!/usr/bin/env python3
"""Plot histograms and report quantiles for DNA, RNA, and mixture distributions"""

from pathlib import Path

import matplotlib.pyplot as plt  # type: ignore
import numpy as np

from sample_dna_rna import sample_dna, sample_rna, sample_mixture


def plot_histograms_and_quantiles(
    n_samples: int = 10000,
    random_state: int = 42,
    prior_rna: float = 0.5,
) -> plt.Figure:
    """
    Plot histograms for DNA, RNA, and mixture distributions and report quantiles.
    
    Parameters:
    -----------
    n_samples : int
        Number of samples to draw for each distribution
    random_state : int
        Random seed for reproducibility
    prior_rna : float
        Prior probability for RNA in mixture distribution
    
    Returns:
    --------
    plt.Figure
        Figure with three subplots
    """
    # Sample from each distribution
    print(f"Sampling {n_samples} values from each distribution...")
    dna_samples = sample_dna(size=n_samples, random_state=random_state)
    rna_samples = sample_rna(size=n_samples, random_state=random_state)
    mixture_samples = sample_mixture(
        size=n_samples, prior_rna=prior_rna, random_state=random_state
    )
    
    # Calculate quantiles
    quantiles = [0.1, 0.5, 0.9]
    dna_quantiles = np.quantile(dna_samples, quantiles)
    rna_quantiles = np.quantile(rna_samples, quantiles)
    mixture_quantiles = np.quantile(mixture_samples, quantiles)
    
    # Print quantiles
    print("\n" + "=" * 70)
    print("Quantiles for each distribution:")
    print("=" * 70)
    print(f"\nDNA distribution (n={n_samples}):")
    for q, val in zip(quantiles, dna_quantiles):
        print(f"  {q:.1f} quantile: {val:.2e}")
    
    print(f"\nRNA distribution (n={n_samples}):")
    for q, val in zip(quantiles, rna_quantiles):
        print(f"  {q:.1f} quantile: {val:.2e}")
    
    print(f"\nMixture distribution (prior_rna={prior_rna}, n={n_samples}):")
    for q, val in zip(quantiles, mixture_quantiles):
        print(f"  {q:.1f} quantile: {val:.2e}")
    print("=" * 70 + "\n")
    
    # Create figure with three subplots
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # Create log-spaced bins that span the data range
    all_samples = np.concatenate([dna_samples, rna_samples, mixture_samples])
    min_val = np.min(all_samples[all_samples > 0])  # Avoid log(0)
    max_val = np.max(all_samples)
    bins = np.logspace(np.log10(min_val), np.log10(max_val), 50)
    
    # Plot DNA histogram
    ax = axes[0]
    ax.hist(
        dna_samples,
        bins=bins,
        alpha=0.7,
        color="blue",
        edgecolor="black",
        linewidth=0.5,
        density=True,  # Use density instead of frequency
    )
    ax.set_xlabel("RA (relative abundance at 1% prevalence)")
    ax.set_ylabel("Density")
    ax.set_title("DNA Viruses")
    ax.set_xscale("log")
    ax.grid(True, alpha=0.3)
    
    # Add quantile lines
    for q, val in zip(quantiles, dna_quantiles):
        ax.axvline(val, color="red", linestyle="--", linewidth=1.5, alpha=0.7)
        ax.text(
            val,
            ax.get_ylim()[1] * (0.9 - quantiles.index(q) * 0.1),
            f"{q:.1f}",
            rotation=90,
            verticalalignment="bottom",
            fontsize=8,
        )
    
    # Plot RNA histogram
    ax = axes[1]
    ax.hist(
        rna_samples,
        bins=bins,
        alpha=0.7,
        color="green",
        edgecolor="black",
        linewidth=0.5,
        density=True,  # Use density instead of frequency
    )
    ax.set_xlabel("RA (relative abundance at 1% prevalence)")
    ax.set_ylabel("Density")
    ax.set_title("RNA Viruses")
    ax.set_xscale("log")
    ax.grid(True, alpha=0.3)
    
    # Add quantile lines
    for q, val in zip(quantiles, rna_quantiles):
        ax.axvline(val, color="red", linestyle="--", linewidth=1.5, alpha=0.7)
        ax.text(
            val,
            ax.get_ylim()[1] * (0.9 - quantiles.index(q) * 0.1),
            f"{q:.1f}",
            rotation=90,
            verticalalignment="bottom",
            fontsize=8,
        )
    
    # Plot mixture histogram
    ax = axes[2]
    ax.hist(
        mixture_samples,
        bins=bins,
        alpha=0.7,
        color="purple",
        edgecolor="black",
        linewidth=0.5,
        density=True,  # Use density instead of frequency
    )
    ax.set_xlabel("RA (relative abundance at 1% prevalence)")
    ax.set_ylabel("Density")
    ax.set_title(f"Mixture (DNA/RNA, prior={prior_rna:.1f})")
    ax.set_xscale("log")
    ax.grid(True, alpha=0.3)
    
    # Add quantile lines
    for q, val in zip(quantiles, mixture_quantiles):
        ax.axvline(val, color="red", linestyle="--", linewidth=1.5, alpha=0.7)
        ax.text(
            val,
            ax.get_ylim()[1] * (0.9 - quantiles.index(q) * 0.1),
            f"{q:.1f}",
            rotation=90,
            verticalalignment="bottom",
            fontsize=8,
        )
    
    plt.tight_layout()
    
    return fig


def main():
    figdir = Path("fig")
    figdir.mkdir(exist_ok=True)
    
    print("Creating histograms and calculating quantiles...")
    fig = plot_histograms_and_quantiles(n_samples=10000, random_state=42, prior_rna=0.5)
    
    # Save as both PNG and PDF
    for ext in ["png", "pdf"]:
        output_path = figdir / f"dna-rna-mixture-histograms.{ext}"
        fig.savefig(output_path, bbox_inches="tight", dpi=600)
        print(f"Saved: {output_path}")
    
    plt.close(fig)
    print("\nDone!")


if __name__ == "__main__":
    main()

