"""Data Profiling Module

This module generates comprehensive profiling reports to understand data quality,
schema compliance, temporal coverage, and cross-dataset consistency.
"""

import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from asie.config import VISUALIZATIONS_DIR, PROFILES_DIR, log_processing_metadata

logger = logging.getLogger(__name__)


def profile_schema(df: pd.DataFrame) -> Dict:
    """Profile schema: list columns, types, detect mixed types, compute null percentages.

    Args:
        df: DataFrame to profile

    Returns:
        Dict with schema information:
        {
            'columns': [...],
            'dtypes': {...},
            'mixed_types': [...],
            'null_percentages': {...}
        }
    """
    logger.info(f"Profiling schema for DataFrame with {len(df)} rows")

    # List all columns and types
    columns = list(df.columns)
    dtypes = {col: str(dtype) for col, dtype in df.dtypes.items()}

    # Detect mixed types (columns where multiple Python types exist)
    mixed_types = []
    for col in df.columns:
        if len(df) > 0:
            type_counts = df[col].dropna().map(type).nunique()
            if type_counts > 1:
                mixed_types.append(col)

    # Compute null percentage per column
    null_percentages = {}
    if len(df) > 0:
        null_counts = df.isnull().sum()
        null_percentages = {col: float(null_counts[col] / len(df) * 100) for col in df.columns}
    else:
        null_percentages = {col: 0.0 for col in df.columns}

    profile = {"columns": columns, "dtypes": dtypes, "mixed_types": mixed_types, "null_percentages": null_percentages}

    logger.info(f"Schema profile: {len(columns)} columns, {len(mixed_types)} mixed types")

    return profile


def profile_date_ranges(df: pd.DataFrame) -> Dict:
    """Profile date ranges: overall min/max, per-region ranges, temporal gaps.

    Args:
        df: DataFrame with 'date', 'state', 'district' columns

    Returns:
        Dict with date range information:
        {
            'overall': {'min': ..., 'max': ..., 'days': ...},
            'per_region': [{region: ..., min: ..., max: ...}, ...],
            'gaps': [date_strings...]
        }
    """
    logger.info("Profiling date ranges")

    if len(df) == 0 or "date" not in df.columns:
        return {"overall": {"min": None, "max": None, "days": 0}, "per_region": [], "gaps": []}

    # Overall min/max dates
    min_date = df["date"].min()
    max_date = df["date"].max()
    total_days = (max_date - min_date).days + 1

    overall = {
        "min": min_date.isoformat() if pd.notna(min_date) else None,
        "max": max_date.isoformat() if pd.notna(max_date) else None,
        "days": int(total_days),
    }

    # Per-region date ranges
    per_region = []
    if "state" in df.columns and "district" in df.columns:
        grouped = df.groupby(["state", "district"])["date"].agg(["min", "max"])
        for (state, district), row in grouped.iterrows():
            per_region.append(
                {
                    "region": f"{state}/{district}",
                    "min": row["min"].isoformat() if pd.notna(row["min"]) else None,
                    "max": row["max"].isoformat() if pd.notna(row["max"]) else None,
                    "days": (
                        int((row["max"] - row["min"]).days + 1) if pd.notna(row["min"]) and pd.notna(row["max"]) else 0
                    ),
                }
            )

    # Identify temporal gaps
    if pd.notna(min_date) and pd.notna(max_date):
        expected_dates = pd.date_range(start=min_date, end=max_date, freq="D")
        actual_dates = pd.to_datetime(df["date"].unique())

        # Handle timezone compatibility for comparison
        if expected_dates.tz is not None and actual_dates.tz is None:
            # Expected is tz-aware, actual is tz-naive
            actual_dates = actual_dates.tz_localize(expected_dates.tz)
        elif expected_dates.tz is None and actual_dates.tz is not None:
            # Expected is tz-naive, actual is tz-aware
            expected_dates = expected_dates.tz_localize(actual_dates.tz)
        elif expected_dates.tz is not None and actual_dates.tz is not None:
            # Both tz-aware - convert actual to expected timezone
            if expected_dates.tz != actual_dates.tz:
                actual_dates = actual_dates.tz_convert(expected_dates.tz)
        # else: both tz-naive, no conversion needed

        missing_dates = expected_dates.difference(actual_dates)
        gaps = [d.isoformat() for d in missing_dates]
    else:
        gaps = []

    profile = {"overall": overall, "per_region": per_region, "gaps": gaps}

    logger.info(f"Date range: {overall['min']} to {overall['max']} ({total_days} days, {len(gaps)} gaps)")

    return profile


def profile_cardinality(df: pd.DataFrame) -> Dict:
    """Profile cardinality: unique states, districts, detect duplicates.

    Args:
        df: DataFrame with 'state', 'district', 'date' columns

    Returns:
        Dict with cardinality information:
        {
            'unique_states': int,
            'unique_districts': int,
            'duplicate_records': int
        }
    """
    logger.info("Profiling cardinality")

    unique_states = int(df["state"].nunique()) if "state" in df.columns and len(df) > 0 else 0
    unique_districts = int(df["district"].nunique()) if "district" in df.columns and len(df) > 0 else 0

    # Detect duplicates on (date, state, district)
    duplicate_count = 0
    if all(col in df.columns for col in ["date", "state", "district"]) and len(df) > 0:
        duplicate_count = int(df.duplicated(subset=["date", "state", "district"]).sum())

    profile = {
        "unique_states": unique_states,
        "unique_districts": unique_districts,
        "duplicate_records": duplicate_count,
    }

    logger.info(f"Cardinality: {unique_states} states, {unique_districts} districts, {duplicate_count} duplicates")

    return profile


def profile_distributions(df: pd.DataFrame, save_visualizations: bool = True) -> Dict:
    """Profile distributions: compute statistics, detect zero-variance, generate histograms.

    Args:
        df: DataFrame with signal columns
        save_visualizations: Whether to save histogram plots

    Returns:
        Dict with distribution statistics per signal:
        {
            'signal_name': {
                'mean': ..., 'std': ..., 'min': ..., 'max': ...,
                'q1': ..., 'median': ..., 'q3': ...,
                'zero_variance': bool
            }
        }
    """
    logger.info("Profiling distributions")

    # Identify signal columns (exclude date, state, district, pincode)
    exclude_cols = ["date", "state", "district", "pincode"]
    signal_cols = [col for col in df.columns if col not in exclude_cols]

    distributions = {}
    zero_variance_signals = []

    # Ensure visualization directory exists
    if save_visualizations:
        viz_dir = Path(VISUALIZATIONS_DIR)
        viz_dir.mkdir(parents=True, exist_ok=True)

    for col in signal_cols:
        if df[col].dtype in ["float64", "int64", "float32", "int32"]:
            # Compute statistics
            stats = df[col].describe()
            std_val = df[col].std()

            distributions[col] = {
                "mean": float(stats["mean"]) if pd.notna(stats["mean"]) else None,
                "std": float(std_val) if pd.notna(std_val) else 0.0,
                "min": float(stats["min"]) if pd.notna(stats["min"]) else None,
                "max": float(stats["max"]) if pd.notna(stats["max"]) else None,
                "q1": float(stats["25%"]) if pd.notna(stats["25%"]) else None,
                "median": float(stats["50%"]) if pd.notna(stats["50%"]) else None,
                "q3": float(stats["75%"]) if pd.notna(stats["75%"]) else None,
                "zero_variance": bool(std_val == 0 or pd.isna(std_val)),
            }

            # Track zero-variance signals
            if distributions[col]["zero_variance"]:
                zero_variance_signals.append(col)

            # Generate histogram
            if save_visualizations and len(df[col].dropna()) > 0:
                try:
                    plt.figure(figsize=(10, 6))
                    df[col].dropna().hist(bins=50)
                    plt.title(f"Distribution of {col}")
                    plt.xlabel(col)
                    plt.ylabel("Frequency")
                    plt.grid(True, alpha=0.3)

                    hist_path = viz_dir / f"histogram_{col}.png"
                    plt.savefig(hist_path, dpi=100, bbox_inches="tight")
                    plt.close()

                    logger.debug(f"Saved histogram: {hist_path}")
                except Exception as e:
                    logger.warning(f"Failed to generate histogram for {col}: {e}")
                    plt.close()

    logger.info(f"Profiled {len(distributions)} signals, {len(zero_variance_signals)} zero-variance")

    return distributions


def profile_cross_dataset_alignment(
    enrolment_df: pd.DataFrame, demographic_df: pd.DataFrame, biometric_df: pd.DataFrame
) -> Dict:
    """Profile cross-dataset alignment: identify regions missing in each dataset.

    Args:
        enrolment_df: Enrolment DataFrame
        demographic_df: Demographic DataFrame
        biometric_df: Biometric DataFrame

    Returns:
        Dict with alignment information:
        {
            'missing_in_demographic': [...],
            'missing_in_biometric': [...],
            'missing_in_enrolment': [...]
        }
    """
    logger.info("Profiling cross-dataset alignment")

    # Extract unique (state, district) tuples from each dataset
    def get_regions(df):
        if "state" in df.columns and "district" in df.columns and len(df) > 0:
            return set(zip(df["state"], df["district"]))
        return set()

    enrolment_regions = get_regions(enrolment_df)
    demographic_regions = get_regions(demographic_df)
    biometric_regions = get_regions(biometric_df)

    # Compute set differences
    missing_in_demographic = enrolment_regions - demographic_regions
    missing_in_biometric = enrolment_regions - biometric_regions
    missing_in_enrolment = (demographic_regions | biometric_regions) - enrolment_regions

    # Convert tuples to readable strings
    alignment = {
        "missing_in_demographic": [f"{state}/{district}" for state, district in sorted(missing_in_demographic)],
        "missing_in_biometric": [f"{state}/{district}" for state, district in sorted(missing_in_biometric)],
        "missing_in_enrolment": [f"{state}/{district}" for state, district in sorted(missing_in_enrolment)],
    }

    logger.info(
        f"Alignment: {len(missing_in_demographic)} missing in demographic, "
        f"{len(missing_in_biometric)} missing in biometric, "
        f"{len(missing_in_enrolment)} missing in enrolment"
    )

    return alignment


def generate_profiling_report(
    canonical_df: pd.DataFrame,
    enrolment_df: Optional[pd.DataFrame] = None,
    demographic_df: Optional[pd.DataFrame] = None,
    biometric_df: Optional[pd.DataFrame] = None,
    save_to_file: bool = True,
) -> Dict:
    """Generate comprehensive profiling report.

    Calls all profile_*() functions, aggregates results, emits warnings for:
    - High missing values (>10%)
    - Temporal gaps >7 days
    - Zero-variance signals
    - Regions missing across datasets

    Args:
        canonical_df: Canonical dataset to profile
        enrolment_df: Optional enrolment dataset for alignment check
        demographic_df: Optional demographic dataset for alignment check
        biometric_df: Optional biometric dataset for alignment check
        save_to_file: Whether to save report to JSON file

    Returns:
        Profiling report dict
    """
    logger.info("Generating profiling report")

    # Collect all profiling results
    report = {
        "profiling_timestamp": datetime.now().isoformat(),
        "dataset_type": "canonical",
        "record_count": len(canonical_df),
        "schema": profile_schema(canonical_df),
        "date_range": profile_date_ranges(canonical_df),
        "cardinality": profile_cardinality(canonical_df),
        "distributions": profile_distributions(canonical_df),
        "warnings": [],
    }

    # Add cross-dataset alignment if source datasets provided
    if enrolment_df is not None and demographic_df is not None and biometric_df is not None:
        report["cross_dataset_alignment"] = profile_cross_dataset_alignment(enrolment_df, demographic_df, biometric_df)

    # Generate warnings
    warnings = []

    # Check for high missing values
    for col, null_pct in report["schema"]["null_percentages"].items():
        if null_pct > 10.0:
            warnings.append(f"High missing values in '{col}': {null_pct:.1f}%")

    # Check for temporal gaps >7 days
    gaps = report["date_range"]["gaps"]
    if len(gaps) > 7:
        warnings.append(f"Temporal gaps detected: {len(gaps)} missing dates")

    # Check for zero-variance signals
    zero_variance_cols = [col for col, stats in report["distributions"].items() if stats.get("zero_variance", False)]
    if zero_variance_cols:
        warnings.append(f"Zero-variance signals detected: {', '.join(zero_variance_cols)}")

    # Check for duplicate records
    if report["cardinality"]["duplicate_records"] > 0:
        warnings.append(f"Duplicate records detected: {report['cardinality']['duplicate_records']}")

    # Check for cross-dataset misalignment
    if "cross_dataset_alignment" in report:
        alignment = report["cross_dataset_alignment"]
        if alignment["missing_in_demographic"]:
            warnings.append(f"Regions missing in demographic: {len(alignment['missing_in_demographic'])}")
        if alignment["missing_in_biometric"]:
            warnings.append(f"Regions missing in biometric: {len(alignment['missing_in_biometric'])}")
        if alignment["missing_in_enrolment"]:
            warnings.append(f"Regions missing in enrolment: {len(alignment['missing_in_enrolment'])}")

    report["warnings"] = warnings

    # Log warnings
    if warnings:
        logger.warning(f"Profiling warnings: {len(warnings)} issues detected")
        for warning in warnings:
            logger.warning(f"  - {warning}")
    else:
        logger.info("No profiling warnings")

    # Save to file
    if save_to_file:
        profiles_dir = Path(PROFILES_DIR)
        profiles_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = profiles_dir / f"profile_report_{timestamp}.json"

        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)

        logger.info(f"Saved profiling report to {report_path}")
        report["report_path"] = str(report_path)

    # Log profiling metadata
    log_processing_metadata(
        "profiling",
        dataset_type="canonical",
        record_count=len(canonical_df),
        schema_summary=f"{len(report['schema']['columns'])} columns",
        warnings_issued=warnings,
        date_range_covered=f"{report['date_range']['overall']['min']} to {report['date_range']['overall']['max']}",
    )

    return report
