"""Data Preprocessing Module

This module handles normalization of region names and dates to ensure
consistency across datasets from different sources.
"""

import logging
from datetime import datetime, timezone
import pandas as pd

from asie.config import log_processing_metadata

logger = logging.getLogger(__name__)


# State name normalization mapping
STATE_NAME_MAPPING = {
    "delhi": "NCT of Delhi",
    "nct of delhi": "NCT of Delhi",
    "orissa": "Odisha",
    "pondicherry": "Puducherry",
    "uttaranchal": "Uttarakhand",
    "chhattisgarh": "Chhattisgarh",
    "dadra and nagar haveli": "Dadra and Nagar Haveli and Daman and Diu",
    "daman and diu": "Dadra and Nagar Haveli and Daman and Diu",
    # Add more variations as needed
}


def normalize_region_names(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize state and district names to standard format.

    Applies .str.strip() and .str.title() to state/district columns,
    maps using STATE_NAME_MAPPING dictionary, logs unmapped variations
    as warnings.

    Args:
        df: DataFrame with 'state' and 'district' columns

    Returns:
        DataFrame with normalized region names
    """
    logger.info(f"Normalizing region names for {len(df)} rows")

    # Track original unique states for logging
    original_states = set(df["state"].unique())

    # Strip whitespace and apply title case
    df["state"] = df["state"].str.strip().str.title()
    df["district"] = df["district"].str.strip().str.title()

    # Apply state name mapping
    df["state_lower"] = df["state"].str.lower()
    df["state"] = df["state_lower"].map(STATE_NAME_MAPPING).fillna(df["state"])
    df = df.drop(columns=["state_lower"])

    # Log unmapped state variations
    normalized_states = set(df["state"].unique())

    # Check for variations that might need mapping
    potential_variations = []
    for state in normalized_states:
        state_lower = state.lower()
        if state_lower not in STATE_NAME_MAPPING and state not in STATE_NAME_MAPPING.values():
            # Check if this might be a variation
            if any(keyword in state_lower for keyword in ["and", "nagar", "pradesh", "union"]):
                potential_variations.append(state)

    if potential_variations:
        logger.warning(f"Potential unmapped state name variations: {potential_variations}")

    logger.info(f"Normalized {len(original_states)} unique states to {len(normalized_states)} standard names")

    # Log preprocessing metadata
    log_processing_metadata(
        "preprocessing",
        operation="normalize_region_names",
        original_state_count=len(original_states),
        normalized_state_count=len(normalized_states),
        row_count=len(df),
    )

    return df


def normalize_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize date column to consistent datetime64 format.

    Parses date column to datetime64 using pd.to_datetime(),
    ensures consistent timezone (UTC), filters out future dates
    (date > today), logs filtered count.

    Args:
        df: DataFrame with 'date' column

    Returns:
        DataFrame with normalized dates (no future dates)
    """
    logger.info(f"Normalizing dates for {len(df)} rows")

    original_count = len(df)

    # Parse to datetime64 with robust format handling
    # Handles "DD-MM-YYYY" (common in some sources) and "YYYY-MM-DD"
    # dayfirst=True prioritizes DD-MM-YYYY interpretation for ambiguous cases
    df["date"] = pd.to_datetime(df["date"], dayfirst=True, format="mixed", errors="coerce")
    
    # Drop rows where date parsing failed
    null_dates = df['date'].isna().sum()
    if null_dates > 0:
        logger.warning(f"Dropping {null_dates} rows with unparsable dates")
        df = df[df['date'].notna()].copy()

    # Ensure UTC timezone (localize if naive, convert if aware)
    if df["date"].dt.tz is None:
        df["date"] = df["date"].dt.tz_localize("UTC")
    else:
        df["date"] = df["date"].dt.tz_convert("UTC")

    # Get current date in UTC
    today = datetime.now(timezone.utc)

    # Filter out future dates
    future_mask = df["date"] > today
    future_count = future_mask.sum()

    if future_count > 0:
        logger.warning(f"Filtering out {future_count} rows with future dates")
        df = df[~future_mask].copy()

    filtered_count = len(df)

    logger.info(
        f"Normalized dates: {original_count} rows -> {filtered_count} rows ({future_count} future dates removed)"
    )

    # Log preprocessing metadata
    log_processing_metadata(
        "preprocessing",
        operation="normalize_dates",
        original_count=original_count,
        filtered_count=filtered_count,
        future_dates_removed=future_count,
        date_range=f"{df['date'].min()} to {df['date'].max()}" if len(df) > 0 else "N/A",
    )

    return df
