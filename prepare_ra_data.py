#!/usr/bin/env python3
"""
Convert fits_with_na_type.tsv to the required CSV format for sequencing design.

Creates data/ra_1pct_posterior_draws.csv with columns:
- virus_id: pathogen identifier
- class_id: class label (RNA_respiratory, RNA_enteric, DNA)
- draw_id: index of posterior draw
- RA_1pct: relative abundance at 1% weekly incidence
"""

import pandas as pd
from pathlib import Path


# Define class assignments based on pathogen properties
# RNA_respiratory: respiratory RNA viruses
# RNA_enteric: enteric RNA viruses
# DNA: all DNA viruses

RNA_RESPIRATORY = {"sars_cov_2", "influenza"}
RNA_ENTERIC = {"norovirus"}
RNA_OTHER = {"hiv", "hcv"}  # Other RNA viruses (not clearly respiratory/enteric)
DNA_VIRUSES = {
    "aav2", "aav5", "aav6", "bkv", "cmv", "ebv", "hbv", "hpv",
    "hsv_1", "hsv_2", "jcv", "mcv"
}


def assign_class(pathogen: str, na_type: str) -> str:
    """Assign class_id based on pathogen and nucleic acid type."""
    if na_type == "DNA":
        return "DNA"
    elif pathogen in RNA_RESPIRATORY:
        return "RNA_respiratory"
    elif pathogen in RNA_ENTERIC:
        return "RNA_enteric"
    elif na_type == "RNA":
        # For other RNA viruses, assign to RNA_respiratory as default
        # (could be refined based on additional information)
        return "RNA_respiratory"
    else:
        raise ValueError(f"Unknown pathogen/NA type: {pathogen}, {na_type}")


def convert_to_ra_format(
    input_file: str = "fits_with_na_type.tsv",
    output_file: str = "data/ra_1pct_posterior_draws.csv",
) -> None:
    """
    Convert fits_with_na_type.tsv to the required CSV format.
    
    Parameters:
    -----------
    input_file : str
        Path to input TSV file
    output_file : str
        Path to output CSV file
    """
    print(f"Reading {input_file}...")
    df = pd.read_csv(input_file, sep="\t")
    
    # Filter for "Overall" location only (as per sample_dna_rna.py)
    df_overall = df[df["location"] == "Overall"].copy()
    print(f"Filtered to {len(df_overall)} rows with location='Overall'")
    
    # Assign class_id
    df_overall["class_id"] = df_overall.apply(
        lambda row: assign_class(row["pathogen"], row["nucleic_acid_type"]),
        axis=1
    )
    
    # Create output dataframe with required columns
    # virus_id: use pathogen name
    # class_id: assigned above
    # draw_id: create sequential index per virus
    # RA_1pct: use ra_at_1in100
    
    # Create draw_id by grouping by virus_id and assigning sequential indices
    df_overall = df_overall.sort_values(["pathogen"])
    df_overall["draw_id"] = df_overall.groupby("pathogen").cumcount()
    
    # Create output dataframe
    output_df = pd.DataFrame({
        "virus_id": df_overall["pathogen"],
        "class_id": df_overall["class_id"],
        "draw_id": df_overall["draw_id"],
        "RA_1pct": df_overall["ra_at_1in100"],
    })
    
    # Create output directory if it doesn't exist
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Save to CSV
    print(f"Writing to {output_file}...")
    output_df.to_csv(output_file, index=False)
    
    # Print summary
    print("\n" + "=" * 60)
    print("Conversion Summary")
    print("=" * 60)
    print(f"Total rows: {len(output_df)}")
    print(f"\nViruses by class:")
    print(output_df.groupby("class_id")["virus_id"].nunique())
    print(f"\nDraws by class:")
    print(output_df["class_id"].value_counts())
    print(f"\nUnique viruses:")
    print(output_df["virus_id"].unique())
    print(f"\nOutput saved to: {output_file}")


if __name__ == "__main__":
    convert_to_ra_format()

