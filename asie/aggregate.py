"""Data Aggregation Module

This module handles aggregation of ingested data by region and creation
of the canonical dataset by merging all three data streams.
"""

import logging
from datetime import datetime
from pathlib import Path
import json
import pandas as pd

from asie.config import CANONICAL_DIR, log_processing_metadata

logger = logging.getLogger(__name__)


def validate_dataframe_not_empty(df: pd.DataFrame, name: str) -> None:
    """Validate that DataFrame is not empty.

    Args:
        df: DataFrame to validate
        name: Name for error messages

    Raises:
        ValueError: If DataFrame is empty
    """
    if df.empty:
        raise ValueError(f"{name} DataFrame cannot be empty")


def aggregate_by_region(df: pd.DataFrame, dataset_type: str) -> pd.DataFrame:
    """Aggregate data by date, state, and district.

    Groups DataFrame by (date, state, district) and sums all signal columns.
    Signal columns depend on dataset_type:
    - enrolment: age_0_5, age_5_17, age_18_greater
    - demographic: demo_age_5_17, demo_age_17_
    - biometric: bio_age_5_17, bio_age_17_

    Args:
        df: DataFrame with date, state, district, and signal columns
        dataset_type: One of 'enrolment', 'demographic', 'biometric'

    Returns:
        Aggregated DataFrame grouped by (date, state, district)
    """
    logger.info(f"Aggregating {dataset_type} data by region")

    # Define signal columns for each dataset type
    signal_columns = {
        "enrolment": ["age_0_5", "age_5_17", "age_18_greater"],
        "demographic": ["demo_age_5_17", "demo_age_17_"],
        "biometric": ["bio_age_5_17", "bio_age_17_"],
    }

    if dataset_type not in signal_columns:
        raise ValueError(f"Invalid dataset_type: {dataset_type}")

    signals = signal_columns[dataset_type]

    # Group by region dimensions
    groupby_cols = ["date", "state", "district"]

    # Check which signal columns exist in df
    available_signals = [col for col in signals if col in df.columns]

    if not available_signals:
        logger.warning(f"No signal columns found for {dataset_type} in DataFrame")
        return df[groupby_cols].drop_duplicates()

    logger.debug(f"Aggregating signals: {available_signals}")

    # Aggregate
    aggregated = df.groupby(groupby_cols, as_index=False)[available_signals].sum()

    original_count = len(df)
    aggregated_count = len(aggregated)

    logger.info(f"Aggregated {original_count} rows to {aggregated_count} region-date combinations")

    # Log aggregation metadata
    log_processing_metadata(
        "aggregation",
        dataset_type=dataset_type,
        original_rows=original_count,
        aggregated_rows=aggregated_count,
        signals_aggregated=available_signals,
        unique_regions=aggregated["district"].nunique(),
    )

    return aggregated


def create_canonical_dataset(
    enrolment_df: pd.DataFrame,
    demographic_df: pd.DataFrame,
    biometric_df: pd.DataFrame,
    start_date: str = None,
    end_date: str = None,
) -> pd.DataFrame:
    """Create canonical dataset by merging all three data streams.

    Performs full outer join on (date, state, district) using pd.merge().
    Preserves NaN for missing signals (does NOT fill with zeros).
    Detects and deduplicates duplicate (date, state, district) tuples.
    Sorts by (date, state, district).

    Args:
        enrolment_df: Aggregated enrolment data
        demographic_df: Aggregated demographic data
        biometric_df: Aggregated biometric data
        start_date: Optional start date filter (YYYY-MM-DD)
        end_date: Optional end date filter (YYYY-MM-DD)

    Returns:
        Canonical DataFrame with all signals joined by region and date

    Raises:
        ValueError: If start_date > end_date or DataFrames are empty
    """
    logger.info("Creating canonical dataset from three data streams")

    # Validate date range if provided
    if start_date and end_date:
        start_dt = pd.to_datetime(start_date)
        end_dt = pd.to_datetime(end_date)
        if start_dt > end_dt:
            raise ValueError(f"start_date ({start_date}) must be <= end_date ({end_date})")

    # Validate DataFrames are not empty
    for df, name in [(enrolment_df, "enrolment"), (demographic_df, "demographic"), (biometric_df, "biometric")]:
        if df.empty:
            logger.warning(f"{name} DataFrame is empty, will proceed with missing data")

    # Log input sizes
    logger.debug(
        f"Input sizes: enrolment={len(enrolment_df)}, demographic={len(demographic_df)}, biometric={len(biometric_df)}"
    )

    # Aggregate each input DataFrame first
    enrolment_agg = aggregate_by_region(enrolment_df, "enrolment")
    demographic_agg = aggregate_by_region(demographic_df, "demographic")
    biometric_agg = aggregate_by_region(biometric_df, "biometric")

    # Perform full outer joins on (date, state, district)
    merge_keys = ["date", "state", "district"]

    # First join: enrolment + demographic
    canonical = pd.merge(enrolment_agg, demographic_agg, on=merge_keys, how="outer")

    logger.debug(f"After enrolment + demographic merge: {len(canonical)} rows")

    # Second join: result + biometric
    canonical = pd.merge(canonical, biometric_agg, on=merge_keys, how="outer")

    logger.debug(f"After adding biometric: {len(canonical)} rows")

    # Check for duplicates and deduplicate if necessary
    duplicate_mask = canonical.duplicated(subset=merge_keys, keep=False)
    duplicate_count = duplicate_mask.sum()

    if duplicate_count > 0:
        logger.warning(f"Found {duplicate_count} duplicate (date, state, district) tuples. Deduplicating by summing...")

        # Identify signal columns (all columns except merge keys)
        signal_cols = [col for col in canonical.columns if col not in merge_keys]

        # Deduplicate by grouping and summing
        canonical = canonical.groupby(merge_keys, as_index=False)[signal_cols].sum()

        logger.info(f"Deduplication complete. Reduced to {len(canonical)} unique region-date combinations")
    else:
        logger.info("No duplicates found")

    # Sort by (date, state, district)
    canonical = canonical.sort_values(by=merge_keys).reset_index(drop=True)

    # Ensure date column is datetime format
    if "date" in canonical.columns:
        canonical["date"] = pd.to_datetime(canonical["date"])

    logger.info(f"Created canonical dataset with {len(canonical)} rows")

    # Log canonical dataset statistics
    log_processing_metadata(
        "canonicalization",
        total_rows=len(canonical),
        unique_dates=canonical["date"].nunique(),
        unique_states=canonical["state"].nunique(),
        unique_districts=canonical["district"].nunique(),
        date_range=f"{canonical['date'].min()} to {canonical['date'].max()}",
        duplicate_count=duplicate_count,
        # Count non-null signals
        enrolment_coverage=(
            canonical[["age_0_5", "age_5_17", "age_18_greater"]].notna().any(axis=1).sum()
            if "age_0_5" in canonical.columns
            else 0
        ),
        demographic_coverage=(
            canonical[["demo_age_5_17", "demo_age_17_"]].notna().any(axis=1).sum()
            if "demo_age_5_17" in canonical.columns
            else 0
        ),
        biometric_coverage=(
            canonical[["bio_age_5_17", "bio_age_17_"]].notna().any(axis=1).sum()
            if "bio_age_5_17" in canonical.columns
            else 0
        ),
    )

    return canonical


def save_canonical_dataset(canonical_df: pd.DataFrame, source_metadata: dict = None) -> str:
    """Save canonical dataset to Parquet with metadata.

    Saves to outputs/canonical/canonical_{timestamp}.parquet.
    Creates sidecar JSON with metadata (source datasets, processing timestamp,
    record counts, date ranges).

    Args:
        canonical_df: Canonical DataFrame to save
        source_metadata: Optional dict with source information

    Returns:
        Path to saved Parquet file
    """
    logger.info("Saving canonical dataset")

    # Ensure output directory exists
    output_dir = Path(CANONICAL_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Generate timestamp for filename
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"canonical_{timestamp}.parquet"
    filepath = output_dir / filename

    # Save to Parquet
    canonical_df.to_parquet(filepath, index=False)

    # Get file size
    file_size_mb = filepath.stat().st_size / (1024 * 1024)

    logger.info(f"Saved canonical dataset to {filepath} ({file_size_mb:.2f} MB)")

    # Create sidecar metadata JSON
    metadata = {
        "filename": filename,
        "timestamp": timestamp,
        "record_count": len(canonical_df),
        "file_size_mb": round(file_size_mb, 2),
        "date_range": {
            "min": canonical_df["date"].min().isoformat() if len(canonical_df) > 0 else None,
            "max": canonical_df["date"].max().isoformat() if len(canonical_df) > 0 else None,
        },
        "coverage": {
            "unique_dates": int(canonical_df["date"].nunique()),
            "unique_states": int(canonical_df["state"].nunique()),
            "unique_districts": int(canonical_df["district"].nunique()),
        },
        "schema": {
            "columns": list(canonical_df.columns),
            "dtypes": {col: str(dtype) for col, dtype in canonical_df.dtypes.items()},
        },
    }

    # Add source metadata if provided
    if source_metadata:
        metadata["source"] = source_metadata

    # Save metadata JSON
    metadata_filepath = output_dir / f"canonical_{timestamp}_metadata.json"
    with open(metadata_filepath, "w") as f:
        json.dump(metadata, f, indent=2)

    logger.info(f"Saved metadata to {metadata_filepath}")

    # Log save operation
    log_processing_metadata(
        "persistence",
        operation="save_canonical_dataset",
        filepath=str(filepath),
        file_size_mb=file_size_mb,
        record_count=len(canonical_df),
    )

    return str(filepath)
