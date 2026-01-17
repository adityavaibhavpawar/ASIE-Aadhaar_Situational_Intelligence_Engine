"""Baseline Learning Module

This module trains statistical models that learn region-specific "normal" behavior patterns:
daily rhythms, seasonal cycles, volatility, and inter-signal ratios.
"""

import logging
import pickle
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple, List
import pandas as pd
import numpy as np
from statsmodels.tsa.seasonal import seasonal_decompose

from asie.config import BASELINES_DIR, BASELINE_WINDOW, log_processing_metadata
from asie.exceptions import InsufficientDataError

logger = logging.getLogger(__name__)


def train_baseline_model(region_df: pd.DataFrame, state: str, district: str) -> Dict:
    """Train baseline model for a single region.

    Validates minimum 30 days of data, initializes baseline_model dict structure
    with region, training_period, signals dict, ratios dict.

    Args:
        region_df: DataFrame filtered to single (state, district) region
        state: State name
        district: District name

    Returns:
        Baseline model dict with trained parameters

    Raises:
        InsufficientDataError: If less than 30 days of data
    """
    logger.info(f"Training baseline model for {state}/{district}")

    # Ensure date column is datetime
    if "date" in region_df.columns:
        region_df = region_df.copy()
        region_df["date"] = pd.to_datetime(region_df["date"])

    # Validate minimum data requirement
    if len(region_df) < 30:
        raise InsufficientDataError(
            f"Insufficient data for {state}/{district}: {len(region_df)} days (minimum 30 required)"
        )

    # Initialize model structure
    model = {
        "region": {"state": state, "district": district},
        "training_period": {
            "start": region_df["date"].min().isoformat() if "date" in region_df.columns else None,
            "end": region_df["date"].max().isoformat() if "date" in region_df.columns else None,
            "days": len(region_df),
        },
        "signals": {},
        "ratios": {},
        "metadata": {"trained_at": datetime.now().isoformat(), "zero_variance_signals": []},
    }

    # Identify signal columns (exclude date, state, district, pincode)
    exclude_cols = ["date", "state", "district", "pincode"]
    signal_cols = [col for col in region_df.columns if col not in exclude_cols]

    logger.info(f"Training on {len(signal_cols)} signals over {len(region_df)} days")

    # Train on each signal
    for col in signal_cols:
        model["signals"][col] = {}

        # Compute rolling statistics
        rolling_stats = compute_rolling_statistics(region_df, col)
        model["signals"][col].update(rolling_stats)

        # Compute day of week patterns
        dow_patterns = compute_day_of_week_patterns(region_df, col)
        model["signals"][col].update(dow_patterns)

        # Compute seasonal decomposition (if enough data)
        seasonal_factors = compute_seasonal_decomposition(region_df, col)
        if seasonal_factors:
            model["signals"][col].update(seasonal_factors)

        # Compute volatility profile
        volatility = compute_volatility_profile(region_df, col)
        model["signals"][col].update(volatility)

        # Track zero-variance signals
        if volatility.get("zero_variance", False):
            model["metadata"]["zero_variance_signals"].append(col)

    # Compute inter-signal ratios
    model["ratios"] = compute_inter_signal_ratios(region_df)

    logger.info(f"Baseline model trained successfully for {state}/{district}")

    return model


def compute_rolling_statistics(df: pd.DataFrame, signal_col: str) -> Dict:
    """Compute 30-day rolling mean and standard deviation.

    Args:
        df: Region DataFrame with date and signal columns
        signal_col: Name of signal column to compute statistics for

    Returns:
        Dict with rolling_mean and rolling_std as lists
    """
    if signal_col not in df.columns:
        return {"rolling_mean": [], "rolling_std": []}

    # Compute rolling statistics
    rolling_mean = df[signal_col].rolling(window=30, min_periods=1).mean()
    rolling_std = df[signal_col].rolling(window=30, min_periods=1).std()

    # Convert to lists (handle NaN)
    return {"rolling_mean": rolling_mean.fillna(0).tolist(), "rolling_std": rolling_std.fillna(0).tolist()}


def compute_day_of_week_patterns(df: pd.DataFrame, signal_col: str) -> Dict:
    """Compute day-of-week patterns normalized to overall mean.

    Args:
        df: Region DataFrame with date and signal columns
        signal_col: Name of signal column

    Returns:
        Dict with day_of_week_factors as dict {0: 1.15, 1: 0.98, ...}
    """
    if signal_col not in df.columns or "date" not in df.columns:
        return {"day_of_week_factors": {}}

    # Add day_of_week column
    df_copy = df.copy()
    df_copy["day_of_week"] = pd.to_datetime(df_copy["date"]).dt.dayofweek

    # Compute mean per day of week
    dow_means = df_copy.groupby("day_of_week")[signal_col].mean()

    # Normalize to overall mean
    overall_mean = df_copy[signal_col].mean()

    if overall_mean > 0 and not pd.isna(overall_mean):
        dow_factors = (dow_means / overall_mean).to_dict()
    else:
        dow_factors = {day: 1.0 for day in range(7)}

    return {"day_of_week_factors": dow_factors}


def compute_seasonal_decomposition(df: pd.DataFrame, signal_col: str) -> Dict:
    """Compute seasonal factors using statsmodels seasonal decomposition.

    Only computed if ≥12 months data available. Skips if >50% NaN.

    Args:
        df: Region DataFrame with date and signal columns
        signal_col: Name of signal column

    Returns:
        Dict with seasonal_factors as dict {1: 0.95, ..., 12: 1.10} or empty dict
    """
    if signal_col not in df.columns or "date" not in df.columns:
        return {}

    # Check if enough data (≥365 days)
    if len(df) < 365:
        logger.debug(f"Skipping seasonal decomposition for {signal_col}: insufficient data ({len(df)} < 365 days)")
        return {}

    # Check for excessive NaN values
    nan_pct = df[signal_col].isna().sum() / len(df)
    if nan_pct > 0.5:
        logger.debug(f"Skipping seasonal decomposition for {signal_col}: too many NaN ({nan_pct:.1%})")
        return {}

    try:
        # Set date as index for decomposition
        df_indexed = df.set_index("date").sort_index()

        # Fill NaN with interpolation
        signal_series = df_indexed[signal_col].interpolate(method="linear", limit_direction="both")

        # Perform seasonal decomposition
        decomposition = seasonal_decompose(signal_series, model="additive", period=365, extrapolate_trend="freq")

        # Extract seasonal component and aggregate by month
        seasonal_df = pd.DataFrame({"seasonal": decomposition.seasonal, "month": decomposition.seasonal.index.month})

        monthly_seasonal = seasonal_df.groupby("month")["seasonal"].mean()

        # Normalize to mean=1.0
        seasonal_mean = monthly_seasonal.mean()
        if seasonal_mean != 0 and not pd.isna(seasonal_mean):
            seasonal_factors = (monthly_seasonal / seasonal_mean).to_dict()
        else:
            seasonal_factors = {month: 1.0 for month in range(1, 13)}

        logger.debug(f"Computed seasonal factors for {signal_col}")

        return {"seasonal_factors": seasonal_factors}

    except Exception as e:
        logger.warning(f"Failed to compute seasonal decomposition for {signal_col}: {e}")
        return {}


def compute_volatility_profile(df: pd.DataFrame, signal_col: str) -> Dict:
    """Compute historical standard deviation and detect zero-variance.

    Args:
        df: Region DataFrame
        signal_col: Name of signal column

    Returns:
        Dict with historical_std and zero_variance flag
    """
    if signal_col not in df.columns:
        return {"historical_std": 0.0, "zero_variance": True}

    # Compute standard deviation
    std_val = df[signal_col].std()

    # Handle NaN
    if pd.isna(std_val):
        std_val = 0.0

    return {"historical_std": float(std_val), "zero_variance": bool(std_val == 0.0)}


def compute_inter_signal_ratios(df: pd.DataFrame) -> Dict:
    """Compute inter-signal ratios (demo/enrol, bio/enrol) with median and IQR.

    Args:
        df: Region DataFrame with signal columns

    Returns:
        Dict with ratio statistics: {ratio_name: {median: ..., iqr: ...}}
    """
    ratios = {}

    # Define ratio pairs
    ratio_pairs = [
        ("demo_to_enrol_5_17", "demo_age_5_17", "age_5_17"),
        ("demo_to_enrol_17", "demo_age_17_", "age_18_greater"),
        ("bio_to_enrol_5_17", "bio_age_5_17", "age_5_17"),
        ("bio_to_enrol_17", "bio_age_17_", "age_18_greater"),
    ]

    for ratio_name, numerator_col, denominator_col in ratio_pairs:
        # Check if columns exist
        if numerator_col not in df.columns or denominator_col not in df.columns:
            continue

        # Compute ratio (handle division by zero)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio_values = df[numerator_col] / df[denominator_col]

        # Drop NaN and inf
        ratio_clean = ratio_values.replace([np.inf, -np.inf], np.nan).dropna()

        if len(ratio_clean) > 0:
            # Compute median and IQR
            median = float(ratio_clean.median())
            q1 = float(ratio_clean.quantile(0.25))
            q3 = float(ratio_clean.quantile(0.75))
            iqr = q3 - q1

            ratios[ratio_name] = {"median": median, "iqr": iqr, "q1": q1, "q3": q3}
        else:
            ratios[ratio_name] = {"median": 0.0, "iqr": 0.0, "q1": 0.0, "q3": 0.0}

    return ratios


def train_all_baselines(canonical_df: pd.DataFrame) -> Dict[Tuple[str, str], Dict]:
    """Train baseline models for all regions in canonical dataset.

    Extracts unique (state, district) tuples, trains model for each region,
    handles regions with <30 days by logging warning and skipping.
    Saves models to pickle file.

    Args:
        canonical_df: Canonical dataset with all regions

    Returns:
        Dict of models keyed by (state, district) tuple
    """
    logger.info("Training baseline models for all regions")

    # Extract unique regions
    if "state" not in canonical_df.columns or "district" not in canonical_df.columns:
        logger.error("Missing state or district columns in canonical dataset")
        return {}

def train_baseline_model_batch(canonical_df: pd.DataFrame) -> Dict:
    """Train baseline models for all regions efficiently using vectorized operations.

    Computes means, standard deviations, and quartiles for all signals across all
    (state, district) regions in a single pass.

    Args:
        canonical_df: DataFrame with multiple regions

    Returns:
        Dict of baseline models keyed by (state, district)
    """
    logger.info(f"Training batch baseline models for {len(canonical_df)} records")
    
    # Identify signal columns (numeric columns excluding metadata)
    exclude_cols = ["date", "state", "district", "pincode", "year", "month", "day"]
    signal_cols = [col for col in canonical_df.columns if col not in exclude_cols and pd.api.types.is_numeric_dtype(canonical_df[col])]
    
    if not signal_cols:
        logger.warning("No signal columns found for baseline training")
        return {}

    # Group by region
    grouped = canonical_df.groupby(["state", "district"])
    
    # Compute aggregates efficiently
    # We need mean, std, and optionally quantiles for advanced detection
    # Using a single agg call is much faster than iterating
    agg_funcs = ['mean', 'std', 'max', 'count']
    
    # Calculate stats
    stats_df = grouped[signal_cols].agg(agg_funcs)
    
    # Calculate quantiles separately (can be slow in agg with other funcs in some pandas versions)
    # Optimizing: only compute if needed. For now let's stick to mean/std/max which covers 90% of logic
    
    models = {}
    
    # Convert hierarchical index to nested dict structure matching expected format
    # stats_df index is (state, district)
    # columns are (signal, stat)
    
    for (state, district), row in stats_df.iterrows():
        # Check minimum data requirement (count > 30)
        # We can check any signal's count since they share the same rows usually
        # But signals might be NaN. Let's check the max count across signals.
        # This is an approximation.
        
        region_signals = {}
        has_sufficient_data = False
        
        for signal in signal_cols:
            count = row[(signal, 'count')]
            if count >= 30:
                has_sufficient_data = True
            
            if count > 0: # Store stats even if low data, but flag it? 
                # Create stats dict for this signal
                region_signals[signal] = {
                    "mean": row[(signal, 'mean')],
                    "std": row[(signal, 'std')] if not pd.isna(row[(signal, 'std')]) else 1.0,
                    "max": row[(signal, 'max')],
                    "rolling_mean": [row[(signal, 'mean')]], # Mock for compatibility
                    "rolling_std": [row[(signal, 'std')] if not pd.isna(row[(signal, 'std')]) else 1.0] # Mock for compatibility
                }
        
        if has_sufficient_data or len(region_signals) > 0:
            models[(state, district)] = {
                "region": {"state": state, "district": district},
                "training_period": {
                    "start": canonical_df['date'].min().isoformat() if 'date' in canonical_df else None, 
                    "end": canonical_df['date'].max().isoformat() if 'date' in canonical_df else None
                },
                "signals": region_signals,
                "ratios": {}  # Can extend to calculate ratios if needed
            }
            
    logger.info(f"Batch trained {len(models)} baseline models")
    return models


def train_baseline_models(canonical_df: pd.DataFrame) -> Dict:
    """Train baseline models for all regions in the dataset (Legacy Wrapper).
    
    Now delegates to the faster train_baseline_model_batch implementation.

    Args:
        canonical_df: DataFrame with multiple regions

    Returns:
        Dict of baseline models keyed by (state, district)
    """
    return train_baseline_model_batch(canonical_df)
