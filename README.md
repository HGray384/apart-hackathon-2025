# Prevalence to Relative Abundance (p2ra) - Extended Repository

> **⚠️ Disclaimer:** This repository was developed as a rapid prototype for the Apart Research def/Acc Hackathon 2025. The code and documentation are provided "as-is" without warranty of any kind, express or implied. The software may contain errors, inaccuracies, or bugs. Use at your own risk.

This repository extends the original [p2ra](https://github.com/naobservatory/p2ra) repository with a comprehensive sequencing design library and results generation pipeline for wastewater metagenomic surveillance.

## Code Generation Acknowledgement

**Important:** The code in this repository (specifically the new additions listed below) was generated with the assistance of Large Language Models (LLMs). However, the mathematical formulation, statistical modeling, research design, and all scientific decisions were made by the repository author. The LLM was used as a coding assistant to implement the author's specifications and requirements.

## Repository Structure

### Code from Original p2ra Repository

The following code was cloned from the original p2ra repository and remains unchanged:

**Core Model & Fitting:**
- `fit.py` - Fits the p2ra statistical model
- `model.stan` - Stan model definition
- `model.md` - Model documentation
- `stats.py`, `mgs.py`, `populations.py` - Core statistical utilities

**Pathogen Data:**
- `pathogens/` - Directory containing pathogen-specific prevalence estimation modules
- `pathogen_properties.py` - Pathogen property definitions

**Data Processing & Visualization:**
- `summarize.py` - Overview of prevalence data
- `plot_summaries.py` - Generates RA posterior distribution plots
- `add_na_type.py` - Adds NA type annotations to fits
- `figures/` - Original plotting scripts

**Development Tools:**
- `test.py` - Test suite
- `check.sh` - Presubmit checks (formatting, types, tests)
- `requirements.txt`, `requirements-dev.txt` - Dependencies

**Original Simple Demo:**
- `generate_numbers_for_discussion.py` - Simple cost calculation script

### New Code (This Repository's Additions)

**Core Sequencing Design Library:**
- `sequencing_design.py` - Main library module with all sequencing design functionality
  - RA data loading and class prior construction
  - Detection probability models (binomial + logit-normal)
  - Minimum depth computation
  - Cost modeling and forecasting

**Results Generation:**
- `generate_results_section.py` - **Main script** that generates comprehensive Results section
  - Produces all figures (1-11) and tables (1-7) for a complete Results section
  - Sections: RA priors, detection curves, minimum depths, cost analysis, stealth scenarios
  - Usage: `python generate_results_section.py [--fast] [--data-file PATH] [--n-sites N]`

**Demo Scripts:**
- `demo_sequencing_planner.py` - Comprehensive interactive demo with plots
  - Usage: `python demo_sequencing_planner.py [--fast] [--no-cache]`
- `demo_sequencing_design.py` - Simpler demo script

**Data Preparation:**
- `prepare_ra_data.py` - Converts `fits_with_na_type.tsv` to `data/ra_1pct_posterior_draws.csv`
  - Required before running sequencing design scripts
  - Usage: `python prepare_ra_data.py`

**Cost Modeling:**
- `fit_sequencing_cost_model.py` - Fits cost forecasting model from OWID data
  - Optional: Only needed for cost forecasting features
  - Usage: `python fit_sequencing_cost_model.py`
  - Requires: `data/owid_sequencing_cost.csv` (download from OWID website)

**Streamlit Interactive Demo:**
- `demos/demo_app.py` - Interactive web app for exploring results
- `demos/precompute_demo_data.py` - Precomputes data for fast Streamlit app
  - Run once: `python demos/precompute_demo_data.py`
  - Then run: `streamlit run demos/demo_app.py`

**Documentation:**
- `MODEL_SUMMARY.md` - Mathematical model description

## Quick Start Guide

### 1. Installation

```bash
# Clone this repository
git clone <your-repo-url>
cd p2ra

# Install dependencies
pip install -r requirements.txt
```

### 2. Prepare Data

**Required:** Generate RA posterior draws from p2ra model fits:

```bash
# First, fit the p2ra model (from original repo)
python fit.py

# Then convert fits to RA data format
python prepare_ra_data.py
```

This creates `data/ra_1pct_posterior_draws.csv`, which is required for all sequencing design scripts.

**Optional:** For cost forecasting features:

1. Download OWID sequencing cost data:
   - Visit: https://ourworldindata.org/grapher/cost-of-sequencing-a-full-human-genome
   - Download as CSV and save to `data/owid_sequencing_cost.csv`

2. Fit cost model:
   ```bash
   python fit_sequencing_cost_model.py
   ```

### 3. Run Main Results Generation

Generate all figures and tables for the Results section:

```bash
# Full run (may take 30+ minutes)
python generate_results_section.py

# Fast mode (reduced accuracy, ~10 minutes)
python generate_results_section.py --fast

# Custom options
python generate_results_section.py --data-file data/ra_1pct_posterior_draws.csv --n-sites 200
```

**Output:**
- Figures: `fig/figure1_*.png` through `fig/figure11_*.png`
- Tables: `tables/table1_*.csv` through `tables/table7_*.csv`

### 4. Run Interactive Demos

**Option A: Comprehensive Python Demo**

```bash
# Full demo with all plots
python demo_sequencing_planner.py

# Fast mode
python demo_sequencing_planner.py --fast
```

**Option B: Streamlit Web App**

```bash
# Step 1: Precompute data (run once, takes ~5-10 minutes)
python demos/precompute_demo_data.py

# Step 2: Launch web app
streamlit run demos/demo_app.py
```

The app will open in your browser with interactive tabs for:
- Overview: Design depths and costs
- Detection Explorer: Interactive detection curves
- Cost & Network Planner: Cost forecasting
- Stealth Scenario: Low-RA pathogen analysis

## Script Reference

### Main Scripts

| Script | Purpose | Required Input | Output |
|--------|---------|----------------|--------|
| `generate_results_section.py` | Generate complete Results section | `data/ra_1pct_posterior_draws.csv` | Figures + tables |
| `demo_sequencing_planner.py` | Interactive demo with plots | `data/ra_1pct_posterior_draws.csv` | Plots to `fig/` |
| `prepare_ra_data.py` | Convert model fits to RA data | `fits_with_na_type.tsv` | `data/ra_1pct_posterior_draws.csv` |
| `fit_sequencing_cost_model.py` | Fit cost forecasting model | `data/owid_sequencing_cost.csv` | `data/sequencing_cost_forecasts.csv` |

### Streamlit App Scripts

| Script | Purpose | When to Run |
|--------|---------|-------------|
| `demos/precompute_demo_data.py` | Precompute data for app | Once before first use |
| `demos/demo_app.py` | Launch web app | After precomputation |

### Original p2ra Scripts

| Script | Purpose | Notes |
|--------|---------|-------|
| `fit.py` | Fit p2ra statistical model | From original repo |
| `plot_summaries.py` | Generate RA posterior plots | From original repo |
| `summarize.py` | Overview of prevalence data | From original repo |

## Key Features

### Detection Model
- **Binomial + logit-normal overdispersion** (Grimm-style model)
- Handles class-specific RA uncertainty
- Supports unknown-class mixture priors
- Computes both weekly and cumulative detection probabilities

### Design Targets
- **Weekly detection target:** 70% (γ_week = 0.7)
- **Detection threshold:** T = 100 reads
- **Target incidence:** I* = 1% prevalence
- **Sampling frequency:** 1 sample/week/site

### Cost Modeling
- UK-style cost model (processing + per-read sequencing costs)
- Multi-year forecasting (2025-2035)
- Network-wide cost scaling
- OWID-based cost trajectory projections

## Required Data Files

- `data/ra_1pct_posterior_draws.csv` (required) - Generated by `prepare_ra_data.py`
- `data/owid_sequencing_cost.csv` (optional) - For cost forecasting
- `data/sequencing_cost_forecasts.csv` (auto-generated) - Created by `fit_sequencing_cost_model.py`

## Output Directories

- `fig/` - All generated figures (PNG format, 300 DPI)
- `tables/` - All generated tables (CSV format)
- `data/` - Precomputed data files (for Streamlit app)
- `cache/` - Cached RA samples (for faster re-runs)

## Documentation

- [MODEL_SUMMARY.md](MODEL_SUMMARY.md) - Mathematical model description

## Development

### Running Tests

```bash
# Run test suite (from original repo)
python test.py
```

### Code Quality Checks

```bash
# Run presubmit checks (formatting, types, tests)
./check.sh

# Auto-fix formatting issues
./check.sh --fix
```

### Making Changes

Follow the original p2ra workflow:
1. Create a branch: `yourname-purpose`
2. Make changes
3. Run `./check.sh` before committing
4. Create pull request

## Differences from Original p2ra

This repository extends the original p2ra with:

1. **Sequencing Design Library** (`sequencing_design.py`) - Complete API for depth planning
2. **Results Generation Pipeline** (`generate_results_section.py`) - Automated figure/table generation
3. **Interactive Demos** - Both Python and Streamlit-based
4. **Cost Modeling** - UK-style cost model with forecasting
5. **Extended Analysis** - Stealth pathogen scenarios, network-wide planning

The original p2ra model fitting and pathogen data remain unchanged and can be used as before.

## Troubleshooting

**Error: `data/ra_1pct_posterior_draws.csv` not found**
- Run `python prepare_ra_data.py` first (requires `fits_with_na_type.tsv` from `fit.py`)

**Error: Streamlit import not found**
- Install streamlit: `pip install streamlit`

**Slow execution**
- Use `--fast` flag for reduced Monte Carlo samples
- Precomputed data is cached in `cache/` directory

**Cost forecasting not working**
- Ensure `data/owid_sequencing_cost.csv` exists and run `fit_sequencing_cost_model.py`

## References

### Sequencing Cost Data

The cost forecasting functionality uses sequencing cost data from Our World in Data (OWID), which aggregates data from the NHGRI Genome Sequencing Program. When using cost forecasting features, please cite:

**NHGRI Genome Sequencing Program:**
Wetterstrand KA. DNA Sequencing Costs: Data from the NHGRI Genome Sequencing Program (GSP) Available at: www.genome.gov/sequencingcostsdata. Accessed [2025-11-23].

**Our World in Data:**
The OWID dataset is available at: https://ourworldindata.org/grapher/cost-of-sequencing-a-full-human-genome
