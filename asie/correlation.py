"""Signal Correlation and Multi-Stream Analysis Module

This module analyzes relationships between signals (enrolment, demographic, biometric)
and detects divergences from expected correlations.
"""

import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Tuple, Any
import pandas as pd
import numpy as np

from asie.config import INTELLIGENCE_DIR

logger = logging.getLogger(__name__)


def compute_signal_correlation(canonical_df: pd.DataFrame) -> List[Dict]:
    """Compute Pearson correlation between paired signals for each region.

    For each (state, district) region, extract paired signal columns and compute
    correlation. Identify regions with abnormally low correlation (<0.3).

    Signal pairs:
    - age_5_17 and demo_age_5_17
    - age_5_17 and bio_age_5_17
    - age_18_greater and demo_age_17_
    - age_18_greater and bio_age_17_

    Args:
        canonical_df: Canonical dataset with all regions

    Returns:
        List of correlation dicts with region, signal_pair, correlation_coefficient,
        is_abnormal flag
    """
    logger.info("Computing signal correlations")

    # Define signal pairs
    signal_pairs = [
        ("age_5_17", "demo_age_5_17", "enrol_5_17_vs_demo_5_17"),
        ("age_5_17", "bio_age_5_17", "enrol_5_17_vs_bio_5_17"),
        ("age_18_greater", "demo_age_17_", "enrol_18+_vs_demo_17+"),
        ("age_18_greater", "bio_age_17_", "enrol_18+_vs_bio_17+"),
    ]

    correlations = []

    # Get unique regions
    if "state" not in canonical_df.columns or "district" not in canonical_df.columns:
        logger.warning("Missing state or district columns")
        return correlations

    regions = canonical_df[["state", "district"]].drop_duplicates()

    for _, region_row in regions.iterrows():
        state = region_row["state"]
        district = region_row["district"]

        # Filter to region
        region_df = canonical_df[(canonical_df["state"] == state) & (canonical_df["district"] == district)].copy()

        # Compute correlation for each pair
        for col1, col2, pair_name in signal_pairs:
            # Check if columns exist
            if col1 not in region_df.columns or col2 not in region_df.columns:
                continue

            # Drop NaN values
            clean_df = region_df[[col1, col2]].dropna()

            # Need at least 10 points for meaningful correlation
            if len(clean_df) < 10:
                continue

            # Compute Pearson correlation
            try:
                correlation = clean_df[col1].corr(clean_df[col2])
            except (ValueError, ZeroDivisionError):
                correlation = 0.0

            # Check if abnormally low
            is_abnormal = correlation < 0.3 and not pd.isna(correlation)

            correlation_result = {
                "region": {"state": state, "district": district},
                "signal_pair": pair_name,
                "signal_1": col1,
                "signal_2": col2,
                "correlation_coefficient": float(correlation) if not pd.isna(correlation) else 0.0,
                "is_abnormal": bool(is_abnormal),
                "sample_size": int(len(clean_df)),
            }

            correlations.append(correlation_result)

    logger.info(f"Computed {len(correlations)} signal correlations")
    abnormal_count = sum(1 for c in correlations if c["is_abnormal"])
    logger.info(f"Found {abnormal_count} abnormally low correlations (<0.3)")

    return correlations


def detect_lag_correlations(canonical_df: pd.DataFrame, max_lag: int = 14) -> List[Dict]:
    """Detect temporal lag relationships between signal pairs.

    For each signal pair, shift one signal by N days (N=1 to max_lag), compute
    correlation at each lag, find lag with maximum correlation. If max_correlation >0.5
    AND lag >0, flag as temporal relationship.

    Args:
        canonical_df: Canonical dataset with all regions
        max_lag: Maximum lag in days to test (default 14)

    Returns:
        List of lag correlation dicts with region, signal_pair, optimal_lag,
        correlation_at_lag
    """
    logger.info(f"Detecting lag correlations up to {max_lag} days")

    # Define signal pairs
    signal_pairs = [
        ("age_5_17", "demo_age_5_17", "enrol_5_17_vs_demo_5_17"),
        ("age_5_17", "bio_age_5_17", "enrol_5_17_vs_bio_5_17"),
        ("age_18_greater", "demo_age_17_", "enrol_18+_vs_demo_17+"),
        ("age_18_greater", "bio_age_17_", "enrol_18+_vs_bio_17+"),
    ]

    lag_correlations = []

    # Get unique regions
    if "state" not in canonical_df.columns or "district" not in canonical_df.columns:
        logger.warning("Missing state or district columns")
        return lag_correlations

    regions = canonical_df[["state", "district"]].drop_duplicates()

    for _, region_row in regions.iterrows():
        state = region_row["state"]
        district = region_row["district"]

        # Filter to region and sort by date
        region_df = (
            canonical_df[(canonical_df["state"] == state) & (canonical_df["district"] == district)]
            .copy()
            .sort_values("date")
        )

        # Need sufficient data
        if len(region_df) < max_lag + 10:
            continue

        # Analyze each signal pair
        for col1, col2, pair_name in signal_pairs:
            # Check if columns exist
            if col1 not in region_df.columns or col2 not in region_df.columns:
                continue

            # Test different lags
            lag_results = {}

            for lag in range(1, max_lag + 1):
                # Shift col2 by lag days
                shifted_df = region_df.copy()
                shifted_df[f"{col2}_lag{lag}"] = shifted_df[col2].shift(lag)

                # Drop NaN values
                clean_df = shifted_df[[col1, f"{col2}_lag{lag}"]].dropna()

                # Need at least 10 points
                if len(clean_df) < 10:
                    continue

                # Compute correlation
                try:
                    correlation = clean_df[col1].corr(clean_df[f"{col2}_lag{lag}"])
                    if not pd.isna(correlation):
                        lag_results[lag] = correlation
                except (ValueError, ZeroDivisionError):
                    continue

            # Find optimal lag (maximum correlation)
            if lag_results:
                optimal_lag = max(lag_results, key=lag_results.get)
                max_correlation = lag_results[optimal_lag]

                # Flag if strong temporal relationship
                if max_correlation > 0.5 and optimal_lag > 0:
                    lag_correlation = {
                        "region": {"state": state, "district": district},
                        "signal_pair": pair_name,
                        "signal_1": col1,
                        "signal_2": col2,
                        "optimal_lag": int(optimal_lag),
                        "correlation_at_lag": float(max_correlation),
                        "interpretation": f"{col2} follows {col1} by {optimal_lag} days",
                    }

                    lag_correlations.append(lag_correlation)

    logger.info(f"Detected {len(lag_correlations)} temporal lag relationships")

    return lag_correlations


def detect_signal_divergence(anomalies: List[Dict], canonical_df: pd.DataFrame, window_days: int = 3) -> List[Dict]:
    """Detect divergence patterns where signals behave inconsistently.

    For each anomaly, check if related signals also have anomalies on same date.
    Classify divergence patterns:
    - enrol_without_updates: Enrolment spike WITHOUT demo/bio spikes
    - migration_churn: Demo surge WITHOUT enrol spike
    - bio_failure_loop: Bio surge WITHOUT demo spike

    Args:
        anomalies: List of anomaly dicts from detect_all_anomalies()
        canonical_df: Canonical dataset
        window_days: Days window to check for related anomalies (default ±3)

    Returns:
        List of divergence dicts with pattern_type, affected signals
    """
    logger.info("Detecting signal divergence patterns")

    divergences = []

    # Group anomalies by region and date for quick lookup
    anomaly_lookup = {}
    for anomaly in anomalies:
        region_key = (anomaly["region"]["state"], anomaly["region"]["district"])
        date_str = anomaly["date"]
        signal = anomaly["signal"]

        if region_key not in anomaly_lookup:
            anomaly_lookup[region_key] = {}
        if date_str not in anomaly_lookup[region_key]:
            anomaly_lookup[region_key][date_str] = {}

        anomaly_lookup[region_key][date_str][signal] = anomaly

    # Define signal groups
    enrol_signals = ["age_0_5", "age_5_17", "age_18_greater"]
    demo_signals = ["demo_age_5_17", "demo_age_17_"]
    bio_signals = ["bio_age_5_17", "bio_age_17_"]

    # Check each anomaly for divergence
    for anomaly in anomalies:
        # Only check spike anomalies
        if anomaly["anomaly_type"] != "spike":
            continue

        region_key = (anomaly["region"]["state"], anomaly["region"]["district"])
        date_str = anomaly["date"]
        signal = anomaly["signal"]

        # Parse date for window checking
        try:
            anomaly_date = pd.to_datetime(date_str)
        except:
            continue

        # Check what signal group this anomaly belongs to
        is_enrol_spike = signal in enrol_signals
        is_demo_spike = signal in demo_signals
        is_bio_spike = signal in bio_signals

        # Pattern 1: Enrolment spike WITHOUT demo/bio spikes
        if is_enrol_spike:
            has_demo_spike = False
            has_bio_spike = False

            # Check window around anomaly date
            for day_offset in range(-window_days, window_days + 1):
                check_date = anomaly_date + timedelta(days=day_offset)
                check_date_str = check_date.isoformat()

                if region_key in anomaly_lookup and check_date_str in anomaly_lookup[region_key]:
                    region_date_anomalies = anomaly_lookup[region_key][check_date_str]

                    # Check for demo spikes
                    for demo_signal in demo_signals:
                        if demo_signal in region_date_anomalies:
                            if region_date_anomalies[demo_signal]["anomaly_type"] == "spike":
                                has_demo_spike = True

                    # Check for bio spikes
                    for bio_signal in bio_signals:
                        if bio_signal in region_date_anomalies:
                            if region_date_anomalies[bio_signal]["anomaly_type"] == "spike":
                                has_bio_spike = True

            # If enrolment spike without lifecycle updates
            if not has_demo_spike and not has_bio_spike:
                divergence = {
                    "divergence_id": anomaly["anomaly_id"],
                    "region": anomaly["region"],
                    "date": date_str,
                    "pattern_type": "enrol_without_updates",
                    "primary_signal": signal,
                    "missing_signals": demo_signals + bio_signals,
                    "magnitude": anomaly["magnitude"],
                    "severity": anomaly["severity"],
                    "interpretation": f"Enrolment spike ({signal}) without corresponding demographic or biometric updates",
                }
                divergences.append(divergence)

        # Pattern 2: Demo surge WITHOUT enrol spike
        elif is_demo_spike:
            has_enrol_spike = False

            # Check window
            for day_offset in range(-window_days, window_days + 1):
                check_date = anomaly_date + timedelta(days=day_offset)
                check_date_str = check_date.isoformat()

                if region_key in anomaly_lookup and check_date_str in anomaly_lookup[region_key]:
                    region_date_anomalies = anomaly_lookup[region_key][check_date_str]

                    for enrol_signal in enrol_signals:
                        if enrol_signal in region_date_anomalies:
                            if region_date_anomalies[enrol_signal]["anomaly_type"] == "spike":
                                has_enrol_spike = True

            if not has_enrol_spike:
                divergence = {
                    "divergence_id": anomaly["anomaly_id"],
                    "region": anomaly["region"],
                    "date": date_str,
                    "pattern_type": "migration_churn",
                    "primary_signal": signal,
                    "missing_signals": enrol_signals,
                    "magnitude": anomaly["magnitude"],
                    "severity": anomaly["severity"],
                    "interpretation": f"Demographic update surge ({signal}) without enrolment increase - likely migration or address churn",
                }
                divergences.append(divergence)

        # Pattern 3: Bio surge WITHOUT demo spike
        elif is_bio_spike:
            has_demo_spike = False

            # Check window
            for day_offset in range(-window_days, window_days + 1):
                check_date = anomaly_date + timedelta(days=day_offset)
                check_date_str = check_date.isoformat()

                if region_key in anomaly_lookup and check_date_str in anomaly_lookup[region_key]:
                    region_date_anomalies = anomaly_lookup[region_key][check_date_str]

                    for demo_signal in demo_signals:
                        if demo_signal in region_date_anomalies:
                            if region_date_anomalies[demo_signal]["anomaly_type"] == "spike":
                                has_demo_spike = True

            if not has_demo_spike:
                divergence = {
                    "divergence_id": anomaly["anomaly_id"],
                    "region": anomaly["region"],
                    "date": date_str,
                    "pattern_type": "bio_failure_loop",
                    "primary_signal": signal,
                    "missing_signals": demo_signals,
                    "magnitude": anomaly["magnitude"],
                    "severity": anomaly["severity"],
                    "interpretation": f"Biometric update surge ({signal}) without demographic changes - likely authentication failure loop",
                }
                divergences.append(divergence)

    logger.info(f"Detected {len(divergences)} signal divergence patterns")

    # Log pattern distribution
    pattern_counts = {}
    for div in divergences:
        pattern = div["pattern_type"]
        pattern_counts[pattern] = pattern_counts.get(pattern, 0) + 1

    logger.info(f"Divergence patterns: {pattern_counts}")

    return divergences


def detect_multi_stream_silence(anomalies: List[Dict]) -> List[Dict]:
    """Detect multi-stream silence (center outage pattern).

    For each region/date, check if ALL three signal groups (enrolment, demographic,
    biometric) have silence anomalies simultaneously. Flag as center_outage.

    Args:
        anomalies: List of anomaly dicts from detect_all_anomalies()

    Returns:
        List of multi-stream anomaly dicts with pattern_type="center_outage"
    """
    logger.info("Detecting multi-stream silence patterns")

    multi_stream_silences = []

    # Define signal groups
    enrol_signals = ["age_0_5", "age_5_17", "age_18_greater"]
    demo_signals = ["demo_age_5_17", "demo_age_17_"]
    bio_signals = ["bio_age_5_17", "bio_age_17_"]

    # Group silence anomalies by region and date
    silence_by_region_date = {}

    for anomaly in anomalies:
        if anomaly["anomaly_type"] != "silence":
            continue

        region_key = (anomaly["region"]["state"], anomaly["region"]["district"])
        date_str = anomaly["date"]
        signal = anomaly["signal"]

        if region_key not in silence_by_region_date:
            silence_by_region_date[region_key] = {}
        if date_str not in silence_by_region_date[region_key]:
            silence_by_region_date[region_key][date_str] = {
                "enrol": set(),
                "demo": set(),
                "bio": set(),
                "anomalies": [],
            }

        # Classify signal
        if signal in enrol_signals:
            silence_by_region_date[region_key][date_str]["enrol"].add(signal)
        elif signal in demo_signals:
            silence_by_region_date[region_key][date_str]["demo"].add(signal)
        elif signal in bio_signals:
            silence_by_region_date[region_key][date_str]["bio"].add(signal)

        silence_by_region_date[region_key][date_str]["anomalies"].append(anomaly)

    # Check for complete multi-stream silence
    for region_key, dates in silence_by_region_date.items():
        for date_str, silence_info in dates.items():
            # Check if all three groups have silence
            has_enrol_silence = len(silence_info["enrol"]) > 0
            has_demo_silence = len(silence_info["demo"]) > 0
            has_bio_silence = len(silence_info["bio"]) > 0

            if has_enrol_silence and has_demo_silence and has_bio_silence:
                # Aggregate anomalies
                all_signals = list(silence_info["enrol"]) + list(silence_info["demo"]) + list(silence_info["bio"])

                # Compute average severity
                avg_severity = sum(a["severity"] for a in silence_info["anomalies"]) / len(silence_info["anomalies"])

                multi_stream = {
                    "multi_stream_id": silence_info["anomalies"][0]["anomaly_id"],  # Use first anomaly ID
                    "region": {"state": region_key[0], "district": region_key[1]},
                    "date": date_str,
                    "pattern_type": "center_outage",
                    "affected_signals": all_signals,
                    "signal_groups": {
                        "enrolment": list(silence_info["enrol"]),
                        "demographic": list(silence_info["demo"]),
                        "biometric": list(silence_info["bio"]),
                    },
                    "severity": float(avg_severity),
                    "anomaly_count": len(silence_info["anomalies"]),
                    "interpretation": f"Complete signal silence across all streams - likely center outage or network failure",
                }

                multi_stream_silences.append(multi_stream)

    logger.info(f"Detected {len(multi_stream_silences)} multi-stream silence patterns")

    return multi_stream_silences


def analyze_correlations(canonical_df: pd.DataFrame, anomalies: List[Dict]) -> Dict:
    """Comprehensive correlation analysis orchestrator.

    Calls all correlation analysis functions, aggregates results, and saves report.

    Args:
        canonical_df: Canonical dataset
        anomalies: List of detected anomalies

    Returns:
        Correlation analysis report dict
    """
    logger.info("Running comprehensive correlation analysis")

    # Run all correlation analyses
    signal_correlations = compute_signal_correlation(canonical_df)
    lag_correlations = detect_lag_correlations(canonical_df)
    divergences = detect_signal_divergence(anomalies, canonical_df)
    multi_stream_patterns = detect_multi_stream_silence(anomalies)

    # Aggregate results
    report = {
        "analysis_timestamp": datetime.now().isoformat(),
        "summary": {
            "total_regions_analyzed": (
                len(canonical_df[["state", "district"]].drop_duplicates()) if "state" in canonical_df.columns else 0
            ),
            "signal_correlations_computed": len(signal_correlations),
            "abnormal_correlations": sum(1 for c in signal_correlations if c["is_abnormal"]),
            "lag_relationships_found": len(lag_correlations),
            "divergence_patterns": len(divergences),
            "multi_stream_patterns": len(multi_stream_patterns),
        },
        "signal_correlations": signal_correlations,
        "lag_correlations": lag_correlations,
        "divergence_patterns": divergences,
        "multi_stream_patterns": multi_stream_patterns,
    }

    # Save to JSON
    intelligence_dir = Path(INTELLIGENCE_DIR)
    intelligence_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = intelligence_dir / f"correlation_analysis_{timestamp}.json"

    with open(output_path, "w") as f:
        json.dump(report, f, indent=2)

    logger.info(f"Saved correlation analysis to {output_path}")
    logger.info(f"Analysis summary: {report['summary']}")

    return report
