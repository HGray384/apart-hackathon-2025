#!/usr/bin/env python3
"""
Streamlit demo app for wastewater detection & cost modelling.

This app loads precomputed data and provides interactive visualizations
without doing heavy Monte Carlo at runtime.
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.interpolate import interp1d
import json
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Data directory
DATA_DIR = Path(__file__).parent.parent / "data"

# Page config
st.set_page_config(
    page_title="Wastewater Detection & Cost Modelling Demo",
    page_icon="🧬",
    layout="wide",
)

# Cache data loading
@st.cache_data
def load_detection_curves():
    """Load precomputed detection curves."""
    filepath = DATA_DIR / "demo_detection_curves.npz"
    if not filepath.exists():
        st.error(f"Detection curves file not found: {filepath}")
        st.stop()
    data = np.load(filepath)
    return {
        "n_reads_grid": data["n_reads_grid"],
        "p_det_week": {
            "rna_respiratory": data["p_det_week_rna_respiratory"],
            "rna_enteric": data["p_det_week_rna_enteric"],
            "dna": data["p_det_week_dna"],
        },
        "p_det_cum": {
            "rna_respiratory": data["p_det_cum_rna_respiratory"],
            "rna_enteric": data["p_det_cum_rna_enteric"],
            "dna": data["p_det_cum_dna"],
        },
        "p_det_week_unknown_median": data["p_det_week_unknown_median"],
        "p_det_week_unknown_p5": data["p_det_week_unknown_p5"],
        "p_det_week_unknown_p95": data["p_det_week_unknown_p95"],
        "p_det_cum_unknown_median": data["p_det_cum_unknown_median"],
        "p_det_cum_unknown_p5": data["p_det_cum_unknown_p5"],
        "p_det_cum_unknown_p95": data["p_det_cum_unknown_p95"],
    }


@st.cache_data
def load_ra_stats():
    """Load RA statistics and histograms."""
    filepath = DATA_DIR / "demo_ra_stats.json"
    if not filepath.exists():
        st.error(f"RA stats file not found: {filepath}")
        st.stop()
    with open(filepath, "r") as f:
        return json.load(f)


@st.cache_data
def load_design_depths():
    """Load design depths."""
    filepath = DATA_DIR / "demo_design_depths.json"
    if not filepath.exists():
        st.error(f"Design depths file not found: {filepath}")
        st.stop()
    with open(filepath, "r") as f:
        return json.load(f)


@st.cache_data
def load_costs():
    """Load cost data."""
    npz_file = DATA_DIR / "demo_costs.npz"
    json_file = DATA_DIR / "demo_cost_summary.json"
    
    if not npz_file.exists() or not json_file.exists():
        st.error(f"Cost files not found")
        st.stop()
    
    npz_data = np.load(npz_file)
    with open(json_file, "r") as f:
        json_data = json.load(f)
    
    return {
        "n_reads_grid": npz_data["n_reads_grid"],
        "cost_per_sample_2025": npz_data["cost_per_sample_2025"],
        "annual_cost_per_site_2025": npz_data["annual_cost_per_site_2025"],
        "cost_summary": json_data,
    }


@st.cache_data
def load_stealth():
    """Load stealth scenario data."""
    filepath = DATA_DIR / "demo_stealth.npz"
    if not filepath.exists():
        st.error(f"Stealth file not found: {filepath}")
        st.stop()
    data = np.load(filepath)
    return {
        "n_reads_grid": data["n_reads_grid"],
        "p_det_week_stealth": data["p_det_week_stealth"],
        "p_det_cum_stealth_H8": data["p_det_cum_stealth_H8"],
        "ra_stealth": float(data["ra_stealth"]),
    }


def interpolate_detection(n_reads: float, n_grid: np.ndarray, p_grid: np.ndarray) -> float:
    """Interpolate detection probability at given depth."""
    # Use log-space interpolation
    log_n = np.log10(n_reads)
    log_n_grid = np.log10(n_grid)
    
    # Clamp to grid bounds
    if log_n < log_n_grid[0]:
        return float(p_grid[0])
    if log_n > log_n_grid[-1]:
        return float(p_grid[-1])
    
    # Interpolate
    f = interp1d(log_n_grid, p_grid, kind="linear", bounds_error=False, fill_value="extrapolate")
    return float(f(log_n))


def format_reads(n: float) -> str:
    """Format reads in scientific notation."""
    if n < 1e6:
        return f"{n:.0f}"
    exp = int(np.floor(np.log10(n)))
    mantissa = n / (10 ** exp)
    return f"{mantissa:.2f} × 10^{exp}"


# Load all data
try:
    detection_data = load_detection_curves()
    ra_stats_data = load_ra_stats()
    design_depths = load_design_depths()
    cost_data = load_costs()
    stealth_data = load_stealth()
except Exception as e:
    st.error(f"Error loading data: {e}")
    st.info("Please run `python demos/precompute_demo_data.py` first to generate the precomputed data.")
    st.stop()

# Sidebar
st.sidebar.title("🧬 Detection & Cost Demo")
st.sidebar.markdown("---")

# Main app
st.title("Wastewater Detection & Cost Modelling Demo")
st.markdown("""
This demo showcases the wastewater detection and cost modelling functionality
without running heavy Monte Carlo simulations at runtime.

**Assumptions:**
- Sampling frequency: 1 sample per week per site
- Detection threshold: T = 100 reads
- Target incidence: 1% prevalence
- Weekly detection target: 70% (γ_week = 0.7)
- Detection horizon: 8 weeks (for cumulative detection)
""")

# Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "Overview",
    "Detection Explorer",
    "Cost & Network Planner",
    "Stealth Scenario",
])

# ============================================================================
# Tab 1: Overview
# ============================================================================
with tab1:
    st.header("Overview")
    
    # Pathogen class selector
    class_selected = st.selectbox(
        "Pathogen Class",
        ["rna_respiratory", "rna_enteric", "dna", "unknown"],
        key="overview_class",
    )
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Design Depth")
        if class_selected == "unknown":
            n_min_median = design_depths["unknown"].get("n_min_70_median")
            n_min_robust = design_depths["unknown"].get("n_min_70_robust")
            if n_min_median is not None:
                st.metric("n_min_70 (median)", format_reads(n_min_median))
            else:
                st.metric("n_min_70 (median)", "Not reached")
            if n_min_robust is not None:
                st.metric("n_min_70 (robust)", format_reads(n_min_robust))
            else:
                st.metric("n_min_70 (robust)", "Not reached")
            n_min_display = n_min_median  # Use median for display
        else:
            n_min = design_depths[class_selected].get("n_min_70")
            if n_min is not None:
                st.metric("n_min_70", format_reads(n_min))
                n_min_display = n_min
            else:
                st.warning("n_min_70 not available (target not reached)")
                n_min_display = None
    
    with col2:
        st.subheader("Detection at Design Depth")
        if n_min_display is not None:
            n_grid = detection_data["n_reads_grid"]
            
            if class_selected == "unknown":
                p_week = interpolate_detection(
                    n_min_display, n_grid, detection_data["p_det_week_unknown_median"]
                )
                p_cum = interpolate_detection(
                    n_min_display, n_grid, detection_data["p_det_cum_unknown_median"]
                )
            else:
                p_week = interpolate_detection(
                    n_min_display, n_grid, detection_data["p_det_week"][class_selected]
                )
                p_cum = interpolate_detection(
                    n_min_display, n_grid, detection_data["p_det_cum"][class_selected]
                )
            
            st.metric("Weekly Detection", f"{p_week:.1%}")
            st.metric("Cumulative (8 weeks)", f"{p_cum:.1%}")
    
    # Cost section
    st.subheader("Cost (2025)")
    if n_min_display is not None:
        n_grid = cost_data["n_reads_grid"]
        cost_per_site = interpolate_detection(
            n_min_display, n_grid, cost_data["annual_cost_per_site_2025"]
        )
        
        N_sites = st.slider("Number of Sites", 1, 500, 150, key="overview_n_sites")
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Annual Cost per Site", f"£{cost_per_site:,.0f}")
        with col2:
            st.metric("Annual Network Cost", f"£{cost_per_site * N_sites:,.0f}")


# ============================================================================
# Tab 2: Detection Explorer
# ============================================================================
with tab2:
    st.header("Detection Explorer")
    
    # Sidebar controls
    with st.sidebar:
        st.subheader("Controls")
        class_selected = st.selectbox(
            "Pathogen",
            ["rna_respiratory", "rna_enteric", "dna", "unknown"],
            key="detection_class",
        )
        detection_type = st.radio(
            "Detection Type",
            ["Weekly", "Cumulative (8 weeks)"],
            key="detection_type",
        )
        
        n_grid = detection_data["n_reads_grid"]
        log_n_min = np.log10(n_grid[0])
        log_n_max = np.log10(n_grid[-1])
        log_n_selected = st.slider(
            "log₁₀(Depth)",
            min_value=float(log_n_min),
            max_value=float(log_n_max),
            value=float((log_n_min + log_n_max) / 2),
            step=0.1,
            key="detection_depth",
        )
        n_selected = 10 ** log_n_selected
        
        show_70_line = st.checkbox("Show 70% detection line", value=True)
    
    # Main area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # RA histogram
        st.subheader("RA Distribution")
        if class_selected in ra_stats_data["ra_hist"]:
            hist_data = ra_stats_data["ra_hist"][class_selected]
            bin_edges = np.array(hist_data["bin_edges"])
            counts = np.array(hist_data["counts"])
            
            fig, ax = plt.subplots(figsize=(8, 4))
            bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
            ax.bar(bin_centers, counts, width=bin_edges[1:] - bin_edges[:-1], alpha=0.7)
            ax.set_xlabel("RA (log₁₀ scale)")
            ax.set_ylabel("Count")
            ax.set_xscale("log")
            ax.set_title(f"RA Distribution: {class_selected}")
            st.pyplot(fig)
        else:
            st.warning("RA histogram not available")
    
    with col2:
        # Summary stats
        st.subheader("Summary Statistics")
        if class_selected in ra_stats_data["ra_stats"]:
            stats = ra_stats_data["ra_stats"][class_selected]
            st.metric("Median", f"{stats['median']:.2e}")
            st.metric("5th percentile", f"{stats['p5']:.2e}")
            st.metric("95th percentile", f"{stats['p95']:.2e}")
    
    # Detection curve
    st.subheader("Detection Curve")
    n_grid = detection_data["n_reads_grid"]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    if class_selected == "unknown":
        if detection_type == "Weekly":
            p_median = detection_data["p_det_week_unknown_median"]
            p_p5 = detection_data["p_det_week_unknown_p5"]
            p_p95 = detection_data["p_det_week_unknown_p95"]
        else:
            p_median = detection_data["p_det_cum_unknown_median"]
            p_p5 = detection_data["p_det_cum_unknown_p5"]
            p_p95 = detection_data["p_det_cum_unknown_p95"]
        
        ax.plot(n_grid, p_median, label="Median", linewidth=2)
        ax.fill_between(n_grid, p_p5, p_p95, alpha=0.3, label="5th-95th percentile")
    else:
        if detection_type == "Weekly":
            p_data = detection_data["p_det_week"][class_selected]
        else:
            p_data = detection_data["p_det_cum"][class_selected]
        
        ax.plot(n_grid, p_data, label=class_selected, linewidth=2)
    
    # 70% line
    if show_70_line:
        ax.axhline(y=0.7, color="r", linestyle="--", label="70% detection", alpha=0.7)
    
    # Selected depth marker
    if class_selected == "unknown":
        p_selected = interpolate_detection(n_selected, n_grid, p_median)
    else:
        if detection_type == "Weekly":
            p_selected = interpolate_detection(n_selected, n_grid, detection_data["p_det_week"][class_selected])
        else:
            p_selected = interpolate_detection(n_selected, n_grid, detection_data["p_det_cum"][class_selected])
    
    ax.axvline(x=n_selected, color="g", linestyle="--", alpha=0.7, label=f"Selected: {format_reads(n_selected)}")
    ax.scatter([n_selected], [p_selected], color="g", s=100, zorder=5)
    
    ax.set_xlabel("Sequencing Depth (reads)")
    ax.set_ylabel(f"{detection_type} Detection Probability")
    ax.set_xscale("log")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_title(f"{detection_type} Detection: {class_selected}")
    
    st.pyplot(fig)
    
    # Numeric readout
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Depth", format_reads(n_selected))
    with col2:
        st.metric(f"{detection_type} Detection", f"{p_selected:.1%}")
    with col3:
        if detection_type == "Weekly":
            # Also show cumulative
            if class_selected == "unknown":
                p_cum = interpolate_detection(n_selected, n_grid, detection_data["p_det_cum_unknown_median"])
            else:
                p_cum = interpolate_detection(n_selected, n_grid, detection_data["p_det_cum"][class_selected])
            st.metric("Cumulative (8 weeks)", f"{p_cum:.1%}")


# ============================================================================
# Tab 3: Cost & Network Planner
# ============================================================================
with tab3:
    st.header("Cost & Network Planner")
    
    # Sidebar controls
    with st.sidebar:
        st.subheader("Controls")
        design_type = st.selectbox(
            "Design Type",
            ["Median unknown design", "Robust unknown design"],
            key="cost_design",
        )
        
        years = cost_data["cost_summary"]["years"]
        year_selected = st.slider(
            "Year",
            min_value=int(years[0]),
            max_value=int(years[-1]),
            value=2025,
            key="cost_year",
        )
        
        N_sites = st.slider(
            "N_sites",
            1,
            500,
            150,
            key="cost_n_sites",
        )
    
    # Get design depth
    if design_type == "Median unknown design":
        n_design = design_depths["unknown"].get("n_min_70_median")
        design_key = "median"
    else:
        n_design = design_depths["unknown"].get("n_min_70_robust")
        design_key = "robust"
    
    # Main area
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Design Summary")
        if n_design is None:
            st.warning(f"Design depth not available for {design_type} (70% target not reached on grid)")
            st.metric("Design Depth", "N/A")
            st.metric("Weekly Detection", "N/A")
            st.metric("Cumulative (8 weeks)", "N/A")
            cost_per_site = None
        else:
            st.metric("Design Depth", format_reads(n_design))
            
            # Detection at design depth
            n_grid = detection_data["n_reads_grid"]
            p_week = interpolate_detection(n_design, n_grid, detection_data["p_det_week_unknown_median"])
            p_cum = interpolate_detection(n_design, n_grid, detection_data["p_det_cum_unknown_median"])
            st.metric("Weekly Detection", f"{p_week:.1%}")
            st.metric("Cumulative (8 weeks)", f"{p_cum:.1%}")
            
            # Cost for selected year
            year_idx = years.index(year_selected)
            cost_per_site = cost_data["cost_summary"]["unknown"][design_key]["annual_cost_per_site"][year_idx]
        
        if cost_per_site is not None:
            st.metric("Annual Cost per Site", f"£{cost_per_site:,.0f}")
            st.metric("Annual Network Cost", f"£{cost_per_site * N_sites:,.0f}")
        else:
            st.metric("Annual Cost per Site", "N/A")
            st.metric("Annual Network Cost", "N/A")
    
    with col2:
        st.subheader("Cost Forecast")
        
        # Plot cost vs year
        fig, ax = plt.subplots(figsize=(8, 5))
        
        years_array = np.array(years)
        cost_median = np.array(cost_data["cost_summary"]["unknown"]["median"]["annual_cost_network_for_N=150"])
        cost_robust = np.array(cost_data["cost_summary"]["unknown"]["robust"]["annual_cost_network_for_N=150"])
        
        ax.plot(years_array, cost_median, label="Median design (N=150)", marker="o")
        ax.plot(years_array, cost_robust, label="Robust design (N=150)", marker="s")
        
        # Highlight selected year
        year_idx = years.index(year_selected)
        ax.axvline(x=year_selected, color="r", linestyle="--", alpha=0.5)
        
        ax.set_xlabel("Year")
        ax.set_ylabel("Annual Network Cost (GBP, N=150 sites)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_title("Cost Forecast: Unknown Class Designs")
        
        st.pyplot(fig)


# ============================================================================
# Tab 4: Stealth Scenario
# ============================================================================
with tab4:
    st.header("Stealth Scenario")
    
    st.markdown("""
    The stealth scenario uses the 10th percentile RA from the unknown class
    distribution, representing a pathogen that is harder to detect.
    """)
    
    # Sidebar controls
    with st.sidebar:
        st.subheader("Controls")
        horizon = st.selectbox(
            "Cumulative Horizon (weeks)",
            [4, 8, 12],
            index=1,  # Default to 8
            key="stealth_horizon",
        )
        
        n_grid = stealth_data["n_reads_grid"]
        log_n_min = np.log10(n_grid[0])
        log_n_max = np.log10(n_grid[-1])
        log_n_selected = st.slider(
            "log₁₀(Depth)",
            min_value=float(log_n_min),
            max_value=float(log_n_max),
            value=float((log_n_min + log_n_max) / 2),
            step=0.1,
            key="stealth_depth",
        )
        n_selected = 10 ** log_n_selected
    
    # Stealth RA info
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Stealth RA (10th percentile)", f"{stealth_data['ra_stealth']:.2e}")
    with col2:
        unknown_median_ra = ra_stats_data["ra_stats"]["unknown"]["median"]
        st.metric("Unknown Median RA", f"{unknown_median_ra:.2e}")
    
    # Plot 1: Weekly detection
    st.subheader("Weekly Detection")
    fig, ax = plt.subplots(figsize=(10, 6))
    
    n_grid = stealth_data["n_reads_grid"]
    p_unknown = detection_data["p_det_week_unknown_median"]
    p_stealth = stealth_data["p_det_week_stealth"]
    
    ax.plot(n_grid, p_unknown, label="Unknown (median)", linewidth=2)
    ax.plot(n_grid, p_stealth, label="Stealth (10th percentile)", linewidth=2, linestyle="--")
    
    # Selected depth
    p_unknown_selected = interpolate_detection(n_selected, n_grid, p_unknown)
    p_stealth_selected = interpolate_detection(n_selected, n_grid, p_stealth)
    
    ax.axvline(x=n_selected, color="g", linestyle="--", alpha=0.7)
    ax.scatter([n_selected], [p_unknown_selected], color="b", s=100, zorder=5)
    ax.scatter([n_selected], [p_stealth_selected], color="r", s=100, zorder=5)
    
    ax.set_xlabel("Sequencing Depth (reads)")
    ax.set_ylabel("Weekly Detection Probability")
    ax.set_xscale("log")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    st.pyplot(fig)
    
    # Plot 2: Cumulative detection
    st.subheader(f"Cumulative Detection (H={horizon} weeks)")
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Compute cumulative for selected horizon
    p_cum_unknown = 1 - (1 - p_unknown) ** horizon
    p_cum_stealth = 1 - (1 - p_stealth) ** horizon
    
    ax.plot(n_grid, p_cum_unknown, label="Unknown (median)", linewidth=2)
    ax.plot(n_grid, p_cum_stealth, label="Stealth (10th percentile)", linewidth=2, linestyle="--")
    
    # Selected depth
    p_cum_unknown_selected = interpolate_detection(n_selected, n_grid, p_cum_unknown)
    p_cum_stealth_selected = interpolate_detection(n_selected, n_grid, p_cum_stealth)
    
    ax.axvline(x=n_selected, color="g", linestyle="--", alpha=0.7)
    ax.scatter([n_selected], [p_cum_unknown_selected], color="b", s=100, zorder=5)
    ax.scatter([n_selected], [p_cum_stealth_selected], color="r", s=100, zorder=5)
    
    ax.axhline(y=0.7, color="gray", linestyle=":", alpha=0.5, label="70% detection")
    
    ax.set_xlabel("Sequencing Depth (reads)")
    ax.set_ylabel(f"Cumulative Detection Probability (H={horizon})")
    ax.set_xscale("log")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    st.pyplot(fig)
    
    # Numeric summary
    st.subheader("Summary at Selected Depth")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Depth", format_reads(n_selected))
    with col2:
        st.metric("P_det_week (unknown)", f"{p_unknown_selected:.1%}")
    with col3:
        st.metric("P_det_week (stealth)", f"{p_stealth_selected:.1%}")
    with col4:
        st.metric(f"P_det_cum (stealth, H={horizon})", f"{p_cum_stealth_selected:.1%}")
    
    # Required depths
    st.subheader("Required Depths for 70% Detection")
    n_min_unknown = design_depths["unknown"].get("n_min_70_median")
    
    # Find n_min_stealth (approximate from precomputed curve)
    n_grid = stealth_data["n_reads_grid"]
    p_stealth = stealth_data["p_det_week_stealth"]
    valid_indices = np.where(p_stealth >= 0.7)[0]
    if len(valid_indices) > 0:
        n_min_stealth = int(n_grid[valid_indices[0]])
    else:
        n_min_stealth = None
    
    col1, col2 = st.columns(2)
    with col1:
        if n_min_unknown is not None:
            st.metric("n_min_70 (unknown median)", format_reads(n_min_unknown))
        else:
            st.metric("n_min_70 (unknown median)", "Not reached")
    with col2:
        if n_min_stealth is not None:
            st.metric("n_min_70 (stealth)", format_reads(n_min_stealth))
        else:
            st.metric("n_min_70 (stealth)", "Not achievable")
    
    # Cost comparison
    if n_min_stealth is not None:
        st.subheader("Cost Comparison")
        n_grid_cost = cost_data["n_reads_grid"]
        cost_unknown = interpolate_detection(n_min_unknown, n_grid_cost, cost_data["annual_cost_per_site_2025"])
        cost_stealth = interpolate_detection(n_min_stealth, n_grid_cost, cost_data["annual_cost_per_site_2025"])
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Annual Cost per Site (unknown)", f"£{cost_unknown:,.0f}")
        with col2:
            st.metric("Annual Cost per Site (stealth)", f"£{cost_stealth:,.0f}")

