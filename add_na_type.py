#!/usr/bin/env python3
"""Add nucleic acid type (DNA/RNA) classification to fits_summary.tsv"""

import pandas as pd

# Define DNA vs RNA classification
DNA_VIRUSES = {
    "aav2", "aav5", "aav6", "bkv", "cmv", "ebv", "hbv", "hpv", 
    "hsv_1", "hsv_2", "jcv", "mcv"
}

# RNA viruses are: hiv, hcv, norovirus, sars_cov_2, influenza

def main():
    # Read the fits.tsv
    input_file = "fits.tsv"
    output_file = "fits_with_na_type.tsv"
    
    print(f"Reading {input_file}...")
    df = pd.read_csv(input_file, sep="\t")
    
    # Add nucleic_acid_type column
    df["nucleic_acid_type"] = df["pathogen"].apply(
        lambda x: "DNA" if x in DNA_VIRUSES else "RNA"
    )
    
    # Save to new file
    print(f"Writing to {output_file}...")
    df.to_csv(output_file, sep="\t", index=False)
    
    print(f"\nAdded nucleic_acid_type column:")
    print(df["nucleic_acid_type"].value_counts())
    print(f"\nTotal rows: {len(df)}")
    print(f"Output saved to: {output_file}")

if __name__ == "__main__":
    main()

