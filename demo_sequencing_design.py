#!/usr/bin/env python3
"""
Demo script for sequencing design library.

Shows how to:
1. Load RA posterior data
2. Build class-specific priors
3. Sample from unknown-class mixture
4. Calculate detection probabilities
5. Find minimum sequencing depth for target detection probability
"""

import numpy as np
from sequencing_design import (
    load_ra_data,
    build_class_priors,
    scale_RA_to_incidence,
    sample_unknown_RA,
    detection_prob_given_R,
    detection_prob_over_RA,
    find_minimum_n,
)


def main():
    print("=" * 70)
    print("Sequencing Design Library Demo")
    print("=" * 70)
    
    # 1. Load data
    print("\n1. Loading RA posterior data...")
    try:
        df = load_ra_data("data/ra_1pct_posterior_draws.csv")
        print(f"   Loaded {len(df)} posterior draws")
        print(f"   Classes: {sorted(df['class_id'].unique())}")
        print(f"   Viruses: {df['virus_id'].nunique()} unique viruses")
    except FileNotFoundError:
        print("   ERROR: data/ra_1pct_posterior_draws.csv not found.")
        print("   Please run prepare_ra_data.py first to create the data file.")
        return
    
    # 2. Build class priors
    print("\n2. Building class-specific prior predictive distributions...")
    class_priors = build_class_priors(df)
    for class_id, ra_draws in class_priors.items():
        print(f"   {class_id}: {len(ra_draws)} draws, "
              f"median RA_1pct = {np.median(ra_draws):.2e}")
    
    # 3. Scale to different incidence levels
    print("\n3. Scaling RA to different incidence levels...")
    I_star_examples = [0.001, 0.01, 0.02]  # 0.1%, 1%, 2%
    for I_star in I_star_examples:
        # Use DNA class as example
        if "DNA" in class_priors:
            ra_scaled = scale_RA_to_incidence(class_priors["DNA"], I_star)
            print(f"   At {I_star*100:.1f}% incidence: "
                  f"median RA = {np.median(ra_scaled):.2e}")
    
    # 4. Sample from unknown-class mixture
    print("\n4. Sampling from unknown-class mixture prior...")
    mixture_samples = sample_unknown_RA(
        class_priors=class_priors,
        weights=None,  # Uniform weights
        I_star=0.01,  # 1% incidence
        M_total=1000,
        random_state=42,
    )
    print(f"   Generated {len(mixture_samples)} samples")
    print(f"   Median RA = {np.median(mixture_samples):.2e}")
    print(f"   Range: [{np.min(mixture_samples):.2e}, {np.max(mixture_samples):.2e}]")
    
    # 5. Detection probability for a single R
    print("\n5. Computing detection probability for a single RA value...")
    R_example = 1e-6  # Example RA
    n_example = 10_000_000  # 10M reads
    T = 100  # Threshold
    prob_single = detection_prob_given_R(
        R=R_example,
        n=n_example,
        T=T,
        sigma_log=0.5,
        K_inner=1000,
        random_state=42,
    )
    print(f"   R = {R_example:.2e}, n = {n_example:,}, T = {T}")
    print(f"   P(detect | R, n) = {prob_single:.4f} ({prob_single*100:.2f}%)")
    
    # 6. Detection probability over RA prior
    print("\n6. Computing detection probability over RA prior...")
    # Use a subset of mixture samples for faster computation
    ra_subset = mixture_samples[:500]  # Use 500 samples for demo
    prob_over_ra = detection_prob_over_RA(
        RA_samples=ra_subset,
        n=n_example,
        T=T,
        sigma_log=0.5,
        K_inner=500,  # Fewer inner samples for demo speed
        random_state=42,
    )
    print(f"   Using {len(ra_subset)} RA samples")
    print(f"   n = {n_example:,}, T = {T}")
    print(f"   P_det(n) = {prob_over_ra:.4f} ({prob_over_ra*100:.2f}%)")
    
    # 7. Find minimum n for target probability
    print("\n7. Finding minimum sequencing depth for target detection probability...")
    gamma = 0.9  # 90% detection probability
    print(f"   Target: P_det(n) >= {gamma:.0%}")
    print(f"   Threshold: T = {T}")
    print(f"   This may take a few minutes...")
    
    try:
        n_min, actual_prob = find_minimum_n(
            RA_samples=ra_subset,
            T=T,
            gamma=gamma,
            sigma_log=0.5,
            K_inner=500,  # Fewer samples for demo speed
            n_min_search=1000,
            random_state=42,
        )
        print(f"\n   Result:")
        print(f"   Minimum reads needed: {n_min:,}")
        print(f"   Actual probability: {actual_prob:.4f} ({actual_prob*100:.2f}%)")
    except Exception as e:
        print(f"   Error: {e}")
        print(f"   (This may occur if the target is too high for the available RA samples)")
    
    # 8. Example: Class-specific design
    print("\n8. Class-specific design examples...")
    for class_id in ["DNA", "RNA_respiratory", "RNA_enteric"]:
        if class_id in class_priors:
            # Scale to 1% incidence
            ra_class = scale_RA_to_incidence(class_priors[class_id], I_star=0.01)
            # Use subset for speed
            ra_class_subset = ra_class[:500] if len(ra_class) > 500 else ra_class
            
            try:
                n_min_class, prob_class = find_minimum_n(
                    RA_samples=ra_class_subset,
                    T=T,
                    gamma=gamma,
                    sigma_log=0.5,
                    K_inner=500,
                    n_min_search=1000,
                    random_state=42,
                )
                print(f"   {class_id}:")
                print(f"     Minimum reads: {n_min_class:,}")
                print(f"     Probability: {prob_class:.4f} ({prob_class*100:.2f}%)")
            except Exception as e:
                print(f"   {class_id}: Error - {e}")
    
    print("\n" + "=" * 70)
    print("Demo complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()

