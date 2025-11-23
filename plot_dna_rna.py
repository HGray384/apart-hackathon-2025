#!/usr/bin/env python3
"""Plot posterior distributions of RA for DNA-based and RNA-based viruses"""

from pathlib import Path

import matplotlib.pyplot as plt  # type: ignore
import matplotlib.ticker as ticker  # type: ignore
import numpy as np
import pandas as pd
import seaborn as sns  # type: ignore

plt.rcParams["font.size"] = 8


def format_func(value, tick_number):
    return r"$10^{{{}}}$".format(int(value))


def plot_dna_rna_comparison() -> plt.Figure:
    """Create violin plot comparing DNA vs RNA virus RA distributions"""
    
    # Read the data
    print("Reading fits_with_na_type.tsv...")
    df = pd.read_csv("fits_with_na_type.tsv", sep="\t")
    
    # Filter for Overall location only
    df = df[df["location"] == "Overall"].copy()
    
    # Add log10 of RA
    df["log10ra"] = np.log10(df["ra_at_1in100"])
    
    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(6, 4))
    
    # Create violin plot
    sns.violinplot(
        ax=ax,
        data=df,
        x="log10ra",
        y="nucleic_acid_type",
        order=["DNA", "RNA"],
        inner=None,
        linewidth=0.0,
        bw_adjust=0.5,
        density_norm="area",
        cut=0,
    )
    
    # Format axes
    ax.set_xlabel(
        r"$\mathrm{RA}(1\%)$: expected relative abundance at 1% prevalence"
    )
    ax.set_ylabel("Nucleic Acid Type")
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(format_func))
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    
    # Add vertical lines at x-ticks
    ax.vlines(
        ax.get_xticks()[1:-1],
        *ax.get_ylim(),
        linewidth=0.05,
        color="black",
        zorder=-1,
    )
    
    plt.tight_layout()
    
    return fig


def main():
    figdir = Path("fig")
    figdir.mkdir(exist_ok=True)
    
    print("Creating DNA vs RNA comparison plot...")
    fig = plot_dna_rna_comparison()
    
    # Save as both PNG and PDF (following existing convention)
    for ext in ["png", "pdf"]:
        output_path = figdir / f"dna-rna-violin.{ext}"
        fig.savefig(output_path, bbox_inches="tight", dpi=600)
        print(f"Saved: {output_path}")
    
    plt.close(fig)
    print("Done!")


if __name__ == "__main__":
    main()

