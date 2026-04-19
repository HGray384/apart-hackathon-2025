#!/usr/bin/env python3
"""
Cost sensitivity analysis for sequencing depth recommendations.

Tests the impact of varying cost parameters on annual costs for different scenarios.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Depths from validation results
DEPTHS = {
    "RNA_respiratory": 7.32e12,
    "RNA_enteric": 1.93e10,
    "DNA": 1.03e14,
    "unknown_median": 2.07e9,
    "unknown_robust": 6.59e11,
}

# Cost parameter ranges
PROC_COST = 150  # £ per sample (fixed)
COST_PER_BILLION_RANGE = np.linspace(300, 600, 13)  # £ per billion reads

# UK network parameters
SAMPLES_PER_YEAR = 52  # 1 sample/week
UK_SITES = 200  # Default network size

def cost_per_sample(n_reads, proc_cost, cost_per_billion):
    """Calculate cost per sample."""
    c_read = cost_per_billion / 1e9  # Convert to cost per read
    return proc_cost + (n_reads * c_read)

def annual_cost_per_site(n_reads, proc_cost, cost_per_billion):
    """Calculate annual cost per site."""
    return cost_per_sample(n_reads, proc_cost, cost_per_billion) * SAMPLES_PER_YEAR

def annual_cost_network(n_reads, proc_cost, cost_per_billion, n_sites):
    """Calculate total annual network cost."""
    return annual_cost_per_site(n_reads, proc_cost, cost_per_billion) * n_sites

# Run sensitivity analysis
results = []

for scenario, n_reads in DEPTHS.items():
    for cost_per_billion in COST_PER_BILLION_RANGE:
        cost_sample = cost_per_sample(n_reads, PROC_COST, cost_per_billion)
        cost_site = annual_cost_per_site(n_reads, PROC_COST, cost_per_billion)
        cost_network = annual_cost_network(n_reads, PROC_COST, cost_per_billion, UK_SITES)
        
        results.append({
            "scenario": scenario,
            "n_reads": n_reads,
            "cost_per_billion_gbp": cost_per_billion,
            "cost_per_sample_gbp": cost_sample,
            "annual_cost_per_site_gbp": cost_site,
            "annual_cost_network_gbp": cost_network,
            "annual_cost_network_millions": cost_network / 1e6,
        })

df = pd.DataFrame(results)

# Save results
output_dir = Path("tables")
output_dir.mkdir(exist_ok=True)
df.to_csv(output_dir / "cost_sensitivity_analysis.csv", index=False)

# Create visualization
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Plot 1: Per-sample cost vs sequencing cost parameter
ax = axes[0, 0]
for scenario in DEPTHS.keys():
    data = df[df["scenario"] == scenario]
    ax.plot(data["cost_per_billion_gbp"], data["cost_per_sample_gbp"], 
            marker='o', label=scenario, linewidth=2)
ax.set_xlabel("Sequencing cost (£ per billion reads)", fontsize=11)
ax.set_ylabel("Cost per sample (£)", fontsize=11)
ax.set_title("Per-Sample Cost Sensitivity", fontsize=12, fontweight='bold')
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)
ax.set_yscale('log')

# Plot 2: Annual cost per site
ax = axes[0, 1]
for scenario in DEPTHS.keys():
    data = df[df["scenario"] == scenario]
    ax.plot(data["cost_per_billion_gbp"], data["annual_cost_per_site_gbp"], 
            marker='o', label=scenario, linewidth=2)
ax.set_xlabel("Sequencing cost (£ per billion reads)", fontsize=11)
ax.set_ylabel("Annual cost per site (£)", fontsize=11)
ax.set_title("Annual Per-Site Cost Sensitivity", fontsize=12, fontweight='bold')
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)
ax.set_yscale('log')

# Plot 3: Network-wide cost (200 sites)
ax = axes[1, 0]
for scenario in DEPTHS.keys():
    data = df[df["scenario"] == scenario]
    ax.plot(data["cost_per_billion_gbp"], data["annual_cost_network_millions"], 
            marker='o', label=scenario, linewidth=2)
ax.set_xlabel("Sequencing cost (£ per billion reads)", fontsize=11)
ax.set_ylabel("Annual network cost (£ millions)", fontsize=11)
ax.set_title(f"UK Network Cost Sensitivity (N={UK_SITES} sites)", fontsize=12, fontweight='bold')
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)
ax.set_yscale('log')

# Plot 4: Cost ratio (robust vs median)
ax = axes[1, 1]
median_data = df[df["scenario"] == "unknown_median"]
robust_data = df[df["scenario"] == "unknown_robust"]
cost_ratio = robust_data["annual_cost_per_site_gbp"].values / median_data["annual_cost_per_site_gbp"].values
ax.plot(COST_PER_BILLION_RANGE, cost_ratio, marker='o', linewidth=2.5, color='red')
ax.axhline(y=1, color='black', linestyle='--', alpha=0.5, label='1:1 ratio')
ax.set_xlabel("Sequencing cost (£ per billion reads)", fontsize=11)
ax.set_ylabel("Cost ratio (robust / median)", fontsize=11)
ax.set_title("Robust Detection Cost Premium", fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3)
ax.legend(fontsize=9)

plt.tight_layout()
fig_path = Path("fig") / "cost_sensitivity_analysis.png"
fig.savefig(fig_path, dpi=300, bbox_inches='tight')
print(f"\n✓ Saved figure: {fig_path}")

# Print summary at baseline (£450/billion) and extremes
print("\n" + "="*70)
print("COST SENSITIVITY ANALYSIS SUMMARY")
print("="*70)

for cost_val in [300, 450, 600]:
    print(f"\n### Sequencing cost: £{cost_val} per billion reads ###")
    subset = df[df["cost_per_billion_gbp"] == cost_val]
    for scenario in ["unknown_median", "unknown_robust"]:
        row = subset[subset["scenario"] == scenario].iloc[0]
        print(f"\n{scenario}:")
        print(f"  Per-sample cost: £{row['cost_per_sample_gbp']:,.0f}")
        print(f"  Annual cost/site: £{row['annual_cost_per_site_gbp']:,.0f}")
        print(f"  Network cost (200 sites): £{row['annual_cost_network_millions']:.1f}M")

print(f"\n✓ Saved table: {output_dir / 'cost_sensitivity_analysis.csv'}")
print("\nAnalysis complete!")
