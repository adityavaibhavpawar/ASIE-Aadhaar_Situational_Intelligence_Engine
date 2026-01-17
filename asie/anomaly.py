"""Anomaly Detection Module

This module detects abnormal patterns in UIDAI activity data: spikes, drops, silence,
trend reversals, volatility explosions, and structural breaks.
"""

import json
import logging
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Any
import pandas as pd
import numpy as np

from asie.config import ANOMALIES_DIR, log_processing_metadata

logger = logging.getLogger(__name__)


def detect_spike_anomalies(
    canonical_df: pd.DataFrame, baseline_models: Dict[Tuple[str, str], Dict], z_threshold: float = 3.0
) -> List[Dict]:
    """Detect spike anomalies using Z-score analysis.

    For each row in canonical DataFrame, load baseline model for region,
    compute z_score = (observed - baseline_rolling_mean) / baseline_rolling_std
    for each signal. Flag as spike if z_score > 3.0.

    Args:
        canonical_df: Canonical dataset with all regions
        baseline_models: Dict of baseline models keyed by (state, district)
        z_threshold: Z-score threshold for spike detection (default 3.0)

    Returns:
        List of anomaly dicts with anomaly_id, region, date, signal, anomaly_type,
        magnitude, severity, baseline_value, observed_value, detection_method
    """
    logger.info("Detecting spike anomalies")
    anomalies = []

    # Identify signal columns
    exclude_cols = ["date", "state", "district", "pincode"]
    signal_cols = [col for col in canonical_df.columns if col not in exclude_cols]

    # Process each row
    for idx, row in canonical_df.iterrows():
        state = row.get("state")
        district = row.get("district")
        date = row.get("date")

        region_key = (state, district)

        # Skip if no baseline model for this region
        if region_key not in baseline_models:
            continue

        baseline_model = baseline_models[region_key]

        # Check each signal
        for signal in signal_cols:
            observed = row.get(signal)

            # Skip if observed value is NaN
            if pd.isna(observed):
                continue

            # Get baseline statistics for this signal
            if signal not in baseline_model.get("signals", {}):
                continue

            signal_baseline = baseline_model["signals"][signal]

            # Get rolling mean and std at this index
            rolling_mean_list = signal_baseline.get("rolling_mean", [])
            rolling_std_list = signal_baseline.get("rolling_std", [])

            # Use the last available baseline values (most recent)
            if not rolling_mean_list or not rolling_std_list:
                continue

            baseline_mean = rolling_mean_list[-1] if rolling_mean_list else 0
            baseline_std = rolling_std_list[-1] if rolling_std_list else 1

            # Avoid division by zero
            if baseline_std == 0:
                baseline_std = 1

            # Compute Z-score
            z_score = (observed - baseline_mean) / baseline_std

            # Flag as spike if z_score > threshold
            if z_score > z_threshold:
                # Compute severity (capped at 1.0)
                severity = min(z_score / 10.0, 1.0)

                anomaly = {
                    "anomaly_id": str(uuid.uuid4()),
                    "region": {"state": state, "district": district},
                    "date": date.isoformat() if hasattr(date, "isoformat") else str(date),
                    "signal": signal,
                    "anomaly_type": "spike",
                    "magnitude": float(z_score),
                    "severity": float(severity),
                    "baseline_value": float(baseline_mean),
                    "observed_value": float(observed),
                    "detection_method": "z_score",
                }

                anomalies.append(anomaly)

    logger.info(f"Detected {len(anomalies)} spike anomalies")
    return anomalies


def detect_advanced_signal_anomalies(
    signal_data: pd.Series,
    context_data: pd.DataFrame,
    stream_name: str,
    signal: str,
    state: str,
    district: str,
    pincode: str = None,
    baseline_stats: Dict = None
) -> List[Dict]:
    """Enhanced ML-based signal analysis for automatic spike detection and intelligence report generation.
    
    Ported from dashboard.py to backend for centralized logic.
    """
    reports = []
    
    if len(signal_data) == 0:
        return reports
    
    # Enhanced ML-based anomaly detection
    max_val = signal_data.max()
    
    # Use pre-computed baselines if available (Faster & More Accurate)
    if baseline_stats:
        mean_val = baseline_stats.get('mean', signal_data.mean())
        std_val = baseline_stats.get('std', signal_data.std())
        baseline_mean = mean_val
        baseline_std = std_val if std_val > 0 else 1
        
        # Recent activity is still the max of the current signal window
        recent_max = max_val
        
    else:
        # Fallback to legacy on-the-fly calculation
        mean_val = signal_data.mean()
        std_val = signal_data.std() if signal_data.std() > 0 else 1
        
        # Advanced baseline calculation with rolling statistics
        if len(signal_data) > 5:
            # Use first 70% of data as baseline period for better spike detection
            baseline_size = max(3, int(len(signal_data) * 0.7))
            baseline_period = signal_data.head(baseline_size)
            baseline_mean = baseline_period.mean()
            baseline_std = baseline_period.std() if baseline_period.std() > 0 else 1
            
            # Recent activity analysis
            recent_size = min(3, len(signal_data) - baseline_size)
            if recent_size > 0:
                recent_period = signal_data.tail(recent_size)
                recent_max = recent_period.max()
            else:
                recent_max = max_val
        else:
            baseline_mean = mean_val
            baseline_std = std_val
            recent_max = max_val
    
    # Multiple ML-based spike detection criteria
    
    # 1. Statistical Z-score analysis
    z_score_max = abs(max_val - baseline_mean) / baseline_std if baseline_std > 0 else 0
    z_score_recent = abs(recent_max - baseline_mean) / baseline_std if baseline_std > 0 else 0
    z_score = max(z_score_max, z_score_recent)
    
    # 2. Multiplicative factor analysis
    multiplication_factor = max_val / baseline_mean if baseline_mean > 0 else 1
    
    # 3. Absolute threshold analysis
    absolute_threshold_met = max_val > 50  # High absolute values
    
    # 4. Percentile-based outlier detection
    if len(signal_data) > 4:
        q75, q25 = np.percentile(signal_data, [75, 25])
        iqr = q75 - q25
        outlier_threshold = q75 + (1.5 * iqr)
        percentile_outlier = max_val > outlier_threshold
    else:
        percentile_outlier = False
    
    # 5. Stream-specific enhanced criteria
    stream_specific_spike = False
    
    if stream_name == "demographic":
        # Demographic updates: More sensitive detection
        demographic_criteria = (
            max_val > (baseline_mean * 2.5) or  # 2.5x baseline factor
            max_val > 25 or                      # Absolute threshold
            z_score > 1.2 or                     # Lower Z-score threshold
            (multiplication_factor > 3 and max_val > 10)  # Conservative high-factor detection
        )
        stream_specific_spike = demographic_criteria
        
    elif stream_name == "enrolment":
        # Enrolment spikes: Higher thresholds
        enrolment_criteria = (
            max_val > (baseline_mean * 4) or     # 4x baseline factor
            max_val > 100 or                     # High absolute threshold
            z_score > 2.0                        # Higher Z-score
        )
        stream_specific_spike = enrolment_criteria
        
    elif stream_name == "biometric":
        # Biometric updates: Moderate sensitivity
        biometric_criteria = (
            max_val > (baseline_mean * 3) or     # 3x baseline factor
            max_val > 75 or                      # Moderate absolute threshold
            z_score > 1.5                        # Moderate Z-score
        )
        stream_specific_spike = biometric_criteria
    
    # 6. PIN code-specific enhanced detection
    pincode_enhanced_detection = False
    pincode_str = str(pincode) if pincode is not None else ""
    if pincode_str not in ['N/A', 'nan', 'None', 'All', '']:
        # For PIN code level analysis, use more sensitive detection
        pincode_criteria = (
            max_val > (baseline_mean * 2) or     # Lower multiplication factor for PIN code
            max_val > 15 or                      # Lower absolute threshold
            z_score > 1.0 or                     # Much lower Z-score threshold
            percentile_outlier                   # Percentile-based detection
        )
        pincode_enhanced_detection = pincode_criteria
    
    # Comprehensive spike detection decision
    is_spike_detected = (
        z_score > 1.5 or                         # Statistical significance
        multiplication_factor > 3 or            # High multiplicative factor
        absolute_threshold_met or               # High absolute value
        percentile_outlier or                   # Percentile-based outlier
        stream_specific_spike or                # Stream-specific criteria
        pincode_enhanced_detection              # PIN code enhanced detection
    )
    
    # Generate intelligence report if spike is detected
    if is_spike_detected:
        # Find the actual date when the spike occurred
        if 'date' in context_data.columns and len(context_data) > 0:
            # Find the date corresponding to the maximum value (spike date)
            max_idx = signal_data.idxmax() if not signal_data.empty and max_val > 0 else signal_data.index[-1]
            
            try:
                spike_date = context_data.loc[max_idx, 'date'] if max_idx in context_data.index else context_data['date'].iloc[-1]
                # Convert to string format if it's not already
                if hasattr(spike_date, 'strftime'):
                    spike_date_str = spike_date.strftime("%Y-%m-%d")
                else:
                    spike_date_str = str(spike_date)[:10]  # Take first 10 chars (YYYY-MM-DD)
            except:
                spike_date_str = datetime.now().strftime("%Y-%m-%d")
        else:
            spike_date_str = datetime.now().strftime("%Y-%m-%d")
        
        # Determine severity based on multiple factors
        severity_score = min(z_score / 10.0, 1.0)  # Numeric score 0.0-1.0
        
        if z_score > 3 or multiplication_factor > 5 or max_val > 100:
            severity = "🔴 Critical"
            priority = "CRITICAL"
        elif z_score > 2 or multiplication_factor > 3.5 or max_val > 50:
            severity = "🟠 High"
            priority = "HIGH"
        elif z_score > 1.5 or multiplication_factor > 2.5 or max_val > 25:
            severity = "🟡 Medium"
            priority = "MEDIUM"
        else:
            severity = "🟢 Low"
            priority = "LOW"
        
        # Generate comprehensive intelligence summary
        location_context = f"{state} › {district}"
        if pincode_str not in ['N/A', 'nan', 'None', 'All', '']:
            location_context += f" › PIN {pincode}"
        
        intelligence_summary = f"Anomalous {signal.replace('_', ' ').title()} activity detected in {location_context}. "
        intelligence_summary += f"Peak value: {int(max_val)} ({multiplication_factor:.1f}x baseline of {baseline_mean:.1f}). "
        intelligence_summary += f"Statistical significance: {z_score:.2f}σ. "
        
        if stream_name == "demographic":
            intelligence_summary += "Indicates potential mass demographic update events or data processing anomalies."
            likely_cause = "Mass demographic update events or processing anomalies"
            impact_assessment = "Potential skewed demographic analysis and resource misallocation"
            recommended_action = "Verify source of mass updates and validate data integrity with regional coordinators."
        elif stream_name == "enrolment":
            intelligence_summary += "Suggests enrollment surge possibly due to outreach campaigns or processing backlogs."
            likely_cause = "Enrollment outreach campaigns or processing backlogs"
            impact_assessment = "Temporary spikes in enrollment processing load"
            recommended_action = "Monitor processing capacity and validate new enrolments for duplicate attempts."
        elif stream_name == "biometric":
            intelligence_summary += "Points to biometric update activities, potentially linked to authentication issues or system migrations."
            likely_cause = "Biometric update activities or system migrations"
            impact_assessment = "Increased authentication failure risks or latency"
            recommended_action = "Check authentication server logs and investigate device error rates in the region."
        else:
            likely_cause = "Significant statistical deviation detected in data stream"
            impact_assessment = "Unknown operational impact requiring manual review"
            recommended_action = "Conduct manual review of data stream and contact local field operations."
        
        # Create structured intelligence report
        report = {
            'intelligence_id': str(uuid.uuid4()),  # Unique intelligence report identifier
            'stream': stream_name,
            'data_stream': stream_name,  # Dashboard compatibility alias
            'likely_cause': likely_cause,  # Dashboard compatibility
            'impact_assessment': impact_assessment, # Dashboard compatibility
            'recommended_action': recommended_action, # Dashboard compatibility
            'signal': signal,
            'signal_affected': signal, # Dashboard compatibility
            'state': state,
            'district': district,
            'region': {'state': state, 'district': district},  # Dashboard compatibility
            'pincode': str(pincode) if pincode_str not in ['N/A', 'nan', 'None'] else '',
            'spike_value': int(max_val),
            'observed_value': int(max_val), # Dashboard compatibility
            'baseline_value': round(baseline_mean, 1),
            'multiplication_factor': round(multiplication_factor, 2),
            'z_score': round(z_score, 2),
            'severity': severity_score, # Dashboard requires numeric severity 0.0-1.0
            'severity_label': severity, # String label (Critical, High, etc.)
            'severity_score': severity_score, # Numeric score for aggregation
            'priority': priority,
            'priority_level': priority.lower(),  # Dashboard compatibility
            'date': spike_date_str,
            'intelligence_summary': intelligence_summary,
            'plain_language_summary': intelligence_summary,  # Dashboard compatibility
            'detection_method': 'ML-Enhanced Multi-Criteria Analysis',
            'anomaly_type': 'spike', # Required for signature pattern recognition
            'magnitude': round(multiplication_factor, 2), # Required for signature pattern recognition
            'confidence_score': min(100, int((z_score * 20) + (multiplication_factor * 10))),
            'confidence': min(1.0, ((z_score * 20) + (multiplication_factor * 10)) / 100.0),  # Dashboard compatibility: 0.0-1.0 float
            'pattern_type': 'spike_anomaly'  # Dashboard compatibility
        }
        
        reports.append(report)
        
        # Log the detection for debugging
        logger.info(f"SPIKE DETECTED: {stream_name} {signal} in {location_context} - Value: {max_val}, Factor: {multiplication_factor:.2f}x, Z-score: {z_score:.2f}")
    
    return reports


def detect_drop_anomalies(
    canonical_df: pd.DataFrame, baseline_models: Dict[Tuple[str, str], Dict], z_threshold: float = -3.0
) -> List[Dict]:
    """Detect drop anomalies using Z-score analysis.

    Similar logic to detect_spike_anomalies but flag if z_score < -3.0.

    Args:
        canonical_df: Canonical dataset with all regions
        baseline_models: Dict of baseline models keyed by (state, district)
        z_threshold: Z-score threshold for drop detection (default -3.0)

    Returns:
        List of anomaly dicts with anomaly_type="drop"
    """
    logger.info("Detecting drop anomalies")
    anomalies = []

    # Identify signal columns
    exclude_cols = ["date", "state", "district", "pincode"]
    signal_cols = [col for col in canonical_df.columns if col not in exclude_cols]

    # Process each row
    for idx, row in canonical_df.iterrows():
        state = row.get("state")
        district = row.get("district")
        date = row.get("date")

        region_key = (state, district)

        # Skip if no baseline model
        if region_key not in baseline_models:
            continue

        baseline_model = baseline_models[region_key]

        # Check each signal
        for signal in signal_cols:
            observed = row.get(signal)

            # Skip if observed value is NaN
            if pd.isna(observed):
                continue

            # Get baseline statistics
            if signal not in baseline_model.get("signals", {}):
                continue

            signal_baseline = baseline_model["signals"][signal]

            # Get rolling mean and std
            rolling_mean_list = signal_baseline.get("rolling_mean", [])
            rolling_std_list = signal_baseline.get("rolling_std", [])

            if not rolling_mean_list or not rolling_std_list:
                continue

            baseline_mean = rolling_mean_list[-1]
            baseline_std = rolling_std_list[-1] if rolling_std_list[-1] > 0 else 1

            # Compute Z-score
            z_score = (observed - baseline_mean) / baseline_std

            # Flag as drop if z_score < threshold
            if z_score < z_threshold:
                # Compute severity using absolute value
                severity = min(abs(z_score) / 10.0, 1.0)

                anomaly = {
                    "anomaly_id": str(uuid.uuid4()),
                    "region": {"state": state, "district": district},
                    "date": date.isoformat() if hasattr(date, "isoformat") else str(date),
                    "signal": signal,
                    "anomaly_type": "drop",
                    "magnitude": float(z_score),
                    "severity": float(severity),
                    "baseline_value": float(baseline_mean),
                    "observed_value": float(observed),
                    "detection_method": "z_score",
                }

                anomalies.append(anomaly)

    logger.info(f"Detected {len(anomalies)} drop anomalies")
    return anomalies


def detect_silence_anomalies(
    canonical_df: pd.DataFrame, baseline_models: Dict[Tuple[str, str], Dict], silence_threshold_days: int = 7
) -> List[Dict]:
    """Detect silence anomalies (sustained absence of activity).

    For each (state, district, signal) combination, identify consecutive sequences
    where value is NaN or 0. If sequence length ≥7 days AND baseline suggests
    non-zero activity, flag as silence anomaly.

    Args:
        canonical_df: Canonical dataset with all regions
        baseline_models: Dict of baseline models keyed by (state, district)
        silence_threshold_days: Minimum consecutive silent days (default 7)

    Returns:
        List of anomaly dicts with anomaly_type="silence"
    """
    logger.info("Detecting silence anomalies")
    anomalies = []

    # Identify signal columns
    exclude_cols = ["date", "state", "district", "pincode"]
    signal_cols = [col for col in canonical_df.columns if col not in exclude_cols]

    # Get unique regions
    regions = canonical_df[["state", "district"]].drop_duplicates()

    for _, region_row in regions.iterrows():
        state = region_row["state"]
        district = region_row["district"]
        region_key = (state, district)

        # Skip if no baseline model
        if region_key not in baseline_models:
            continue

        baseline_model = baseline_models[region_key]

        # Filter to region
        region_df = (
            canonical_df[(canonical_df["state"] == state) & (canonical_df["district"] == district)]
            .copy()
            .sort_values("date")
        )

        # Check each signal
        for signal in signal_cols:
            # Check if baseline suggests non-zero activity
            if signal not in baseline_model.get("signals", {}):
                continue

            signal_baseline = baseline_model["signals"][signal]
            rolling_mean_list = signal_baseline.get("rolling_mean", [])

            if not rolling_mean_list:
                continue

            # Get historical mean
            historical_mean = np.mean([m for m in rolling_mean_list if m > 0]) if rolling_mean_list else 0

            # Skip if baseline suggests zero activity
            if historical_mean == 0:
                continue

            # Identify silent periods (NaN or 0)
            silent_mask = region_df[signal].isna() | (region_df[signal] == 0)

            # Find consecutive sequences
            silent_groups = (silent_mask != silent_mask.shift()).cumsum()

            for group_id, group_df in region_df[silent_mask].groupby(silent_groups):
                sequence_length = len(group_df)

                # Flag if sequence ≥ threshold
                if sequence_length >= silence_threshold_days:
                    last_seen_date = group_df["date"].iloc[0]
                    silence_start = group_df["date"].iloc[0]
                    silence_end = group_df["date"].iloc[-1]

                    # Compute severity (capped at 1.0)
                    severity = min(sequence_length / 30.0, 1.0)

                    anomaly = {
                        "anomaly_id": str(uuid.uuid4()),
                        "region": {"state": state, "district": district},
                        "date": (
                            silence_start.isoformat() if hasattr(silence_start, "isoformat") else str(silence_start)
                        ),
                        "signal": signal,
                        "anomaly_type": "silence",
                        "magnitude": float(sequence_length),  # days of silence
                        "severity": float(severity),
                        "baseline_value": float(historical_mean),
                        "observed_value": 0.0,
                        "detection_method": "consecutive_absence",
                        "last_seen_date": (
                            last_seen_date.isoformat() if hasattr(last_seen_date, "isoformat") else str(last_seen_date)
                        ),
                        "silence_duration_days": int(sequence_length),
                    }

                    anomalies.append(anomaly)

    logger.info(f"Detected {len(anomalies)} silence anomalies")
    return anomalies


def detect_trend_reversal(
    canonical_df: pd.DataFrame,
    baseline_models: Dict[Tuple[str, str], Dict],
    recent_window: int = 7,
    historical_window: int = 30,
    magnitude_threshold: float = 0.2,
) -> List[Dict]:
    """Detect trend reversal anomalies.

    Compute recent trend (last 7 days) using np.polyfit(dates, values, deg=1)[0] (slope).
    Compute historical trend (last 30 days) similarly. If signs differ (positive→negative
    or vice versa) AND magnitude change >20%, flag as reversal anomaly.

    Args:
        canonical_df: Canonical dataset with all regions
        baseline_models: Dict of baseline models keyed by (state, district)
        recent_window: Recent trend window in days (default 7)
        historical_window: Historical trend window in days (default 30)
        magnitude_threshold: Minimum magnitude change (default 0.2 = 20%)

    Returns:
        List of anomaly dicts with anomaly_type="reversal"
    """
    logger.info("Detecting trend reversal anomalies")
    anomalies = []

    # Identify signal columns
    exclude_cols = ["date", "state", "district", "pincode"]
    signal_cols = [col for col in canonical_df.columns if col not in exclude_cols]

    # Get unique regions
    regions = canonical_df[["state", "district"]].drop_duplicates()

    for _, region_row in regions.iterrows():
        state = region_row["state"]
        district = region_row["district"]
        region_key = (state, district)

        # Skip if no baseline model
        if region_key not in baseline_models:
            continue

        # Filter to region
        region_df = (
            canonical_df[(canonical_df["state"] == state) & (canonical_df["district"] == district)]
            .copy()
            .sort_values("date")
        )

        # Need at least 30 days
        if len(region_df) < historical_window:
            continue

        # Check each signal
        for signal in signal_cols:
            # Get recent and historical data
            recent_data = region_df.tail(recent_window)
            historical_data = region_df.tail(historical_window)

            # Drop NaN values
            recent_clean = recent_data[["date", signal]].dropna()
            historical_clean = historical_data[["date", signal]].dropna()

            # Need at least 3 points for polyfit
            if len(recent_clean) < 3 or len(historical_clean) < 3:
                continue

            # Convert dates to numeric (days since first date)
            recent_dates_numeric = (recent_clean["date"] - recent_clean["date"].min()).dt.days.values
            historical_dates_numeric = (historical_clean["date"] - historical_clean["date"].min()).dt.days.values

            recent_values = recent_clean[signal].values
            historical_values = historical_clean[signal].values

            # Fit linear trends
            try:
                recent_slope = np.polyfit(recent_dates_numeric, recent_values, deg=1)[0]
                historical_slope = np.polyfit(historical_dates_numeric, historical_values, deg=1)[0]
            except (np.linalg.LinAlgError, ValueError):
                continue

            # Check if signs differ
            if np.sign(recent_slope) != np.sign(historical_slope):
                # Compute magnitude change
                if historical_slope != 0:
                    magnitude_change = abs((recent_slope - historical_slope) / historical_slope)
                else:
                    magnitude_change = abs(recent_slope)

                # Flag if magnitude change > threshold
                if magnitude_change > magnitude_threshold:
                    # Compute severity proportional to magnitude
                    severity = min(magnitude_change, 1.0)

                    anomaly = {
                        "anomaly_id": str(uuid.uuid4()),
                        "region": {"state": state, "district": district},
                        "date": (
                            recent_clean["date"].iloc[-1].isoformat()
                            if hasattr(recent_clean["date"].iloc[-1], "isoformat")
                            else str(recent_clean["date"].iloc[-1])
                        ),
                        "signal": signal,
                        "anomaly_type": "reversal",
                        "magnitude": float(magnitude_change),
                        "severity": float(severity),
                        "baseline_value": float(historical_slope),
                        "observed_value": float(recent_slope),
                        "detection_method": "trend_analysis",
                        "recent_slope": float(recent_slope),
                        "historical_slope": float(historical_slope),
                    }

                    anomalies.append(anomaly)

    logger.info(f"Detected {len(anomalies)} trend reversal anomalies")
    return anomalies


def detect_volatility_anomalies(
    canonical_df: pd.DataFrame,
    baseline_models: Dict[Tuple[str, str], Dict],
    recent_window: int = 7,
    volatility_multiplier: float = 2.0,
) -> List[Dict]:
    """Detect volatility anomalies (sudden increase in variance).

    Compute recent_std (last 7 days) using df.rolling(7).std(). Load baseline
    historical_std. If recent_std > 2 * historical_std, flag as volatility anomaly.

    Args:
        canonical_df: Canonical dataset with all regions
        baseline_models: Dict of baseline models keyed by (state, district)
        recent_window: Recent volatility window in days (default 7)
        volatility_multiplier: Multiplier for baseline std (default 2.0)

    Returns:
        List of anomaly dicts with anomaly_type="volatility"
    """
    logger.info("Detecting volatility anomalies")
    anomalies = []

    # Identify signal columns
    exclude_cols = ["date", "state", "district", "pincode"]
    signal_cols = [col for col in canonical_df.columns if col not in exclude_cols]

    # Get unique regions
    regions = canonical_df[["state", "district"]].drop_duplicates()

    for _, region_row in regions.iterrows():
        state = region_row["state"]
        district = region_row["district"]
        region_key = (state, district)

        # Skip if no baseline model
        if region_key not in baseline_models:
            continue

        baseline_model = baseline_models[region_key]

        # Filter to region
        region_df = (
            canonical_df[(canonical_df["state"] == state) & (canonical_df["district"] == district)]
            .copy()
            .sort_values("date")
        )

        # Need at least recent_window days
        if len(region_df) < recent_window:
            continue

        # Check each signal
        for signal in signal_cols:
            # Get baseline historical_std
            if signal not in baseline_model.get("signals", {}):
                continue

            signal_baseline = baseline_model["signals"][signal]
            historical_std = signal_baseline.get("historical_std", 0)

            # Skip if zero variance in baseline
            if historical_std == 0:
                continue

            # Compute recent std
            recent_data = region_df.tail(recent_window)
            recent_std = recent_data[signal].std()

            # Skip if NaN
            if pd.isna(recent_std):
                continue

            # Flag if recent_std > volatility_multiplier * historical_std
            if recent_std > volatility_multiplier * historical_std:
                # Compute severity
                severity = min((recent_std / historical_std) / 5.0, 1.0)

                anomaly = {
                    "anomaly_id": str(uuid.uuid4()),
                    "region": {"state": state, "district": district},
                    "date": (
                        recent_data["date"].iloc[-1].isoformat()
                        if hasattr(recent_data["date"].iloc[-1], "isoformat")
                        else str(recent_data["date"].iloc[-1])
                    ),
                    "signal": signal,
                    "anomaly_type": "volatility",
                    "magnitude": float(recent_std / historical_std),
                    "severity": float(severity),
                    "baseline_value": float(historical_std),
                    "observed_value": float(recent_std),
                    "detection_method": "rolling_std",
                }

                anomalies.append(anomaly)

    logger.info(f"Detected {len(anomalies)} volatility anomalies")
    return anomalies


def detect_structural_break(
    canonical_df: pd.DataFrame, baseline_models: Dict[Tuple[str, str], Dict], iqr_multiplier: float = 2.0
) -> List[Dict]:
    """Detect structural break anomalies (lifecycle violations).

    Compute observed ratios (demo/enrol, bio/enrol) for each row. Load baseline
    ratio median and IQR. If observed < median - 2*IQR OR observed > median + 2*IQR,
    flag as structural break.

    Args:
        canonical_df: Canonical dataset with all regions
        baseline_models: Dict of baseline models keyed by (state, district)
        iqr_multiplier: Multiplier for IQR threshold (default 2.0)

    Returns:
        List of anomaly dicts with anomaly_type="structural_break"
    """
    logger.info("Detecting structural break anomalies")
    anomalies = []

    # Define ratio pairs
    ratio_definitions = [
        ("demo_to_enrol_5_17", "demo_age_5_17", "age_5_17"),
        ("demo_to_enrol_17", "demo_age_17_", "age_18_greater"),
        ("bio_to_enrol_5_17", "bio_age_5_17", "age_5_17"),
        ("bio_to_enrol_17", "bio_age_17_", "age_18_greater"),
    ]

    # Process each row
    for idx, row in canonical_df.iterrows():
        state = row.get("state")
        district = row.get("district")
        date = row.get("date")

        region_key = (state, district)

        # Skip if no baseline model
        if region_key not in baseline_models:
            continue

        baseline_model = baseline_models[region_key]

        # Check each ratio
        for ratio_name, numerator_col, denominator_col in ratio_definitions:
            # Check if columns exist
            if numerator_col not in row or denominator_col not in row:
                continue

            numerator = row.get(numerator_col)
            denominator = row.get(denominator_col)

            # Skip if NaN or zero denominator
            if pd.isna(numerator) or pd.isna(denominator) or denominator == 0:
                continue

            # Compute observed ratio
            observed_ratio = numerator / denominator

            # Get baseline ratio statistics
            if ratio_name not in baseline_model.get("ratios", {}):
                continue

            ratio_baseline = baseline_model["ratios"][ratio_name]
            baseline_median = ratio_baseline.get("median", 0)
            baseline_iqr = ratio_baseline.get("iqr", 0)

            # Compute thresholds
            lower_bound = baseline_median - iqr_multiplier * baseline_iqr
            upper_bound = baseline_median + iqr_multiplier * baseline_iqr

            # Flag if outside bounds
            if observed_ratio < lower_bound or observed_ratio > upper_bound:
                # Compute deviation magnitude
                if observed_ratio < lower_bound:
                    deviation = (baseline_median - observed_ratio) / baseline_iqr if baseline_iqr > 0 else 0
                else:
                    deviation = (observed_ratio - baseline_median) / baseline_iqr if baseline_iqr > 0 else 0

                # Compute severity
                severity = min(deviation / 5.0, 1.0)

                anomaly = {
                    "anomaly_id": str(uuid.uuid4()),
                    "region": {"state": state, "district": district},
                    "date": date.isoformat() if hasattr(date, "isoformat") else str(date),
                    "signal": ratio_name,
                    "anomaly_type": "structural_break",
                    "magnitude": float(deviation),
                    "severity": float(severity),
                    "baseline_value": float(baseline_median),
                    "observed_value": float(observed_ratio),
                    "detection_method": "ratio_iqr",
                    "ratio_details": {
                        "numerator": numerator_col,
                        "denominator": denominator_col,
                        "lower_bound": float(lower_bound),
                        "upper_bound": float(upper_bound),
                    },
                }

                anomalies.append(anomaly)

    logger.info(f"Detected {len(anomalies)} structural break anomalies")
    return anomalies


def detect_all_anomalies(
    canonical_df: pd.DataFrame, baseline_models: Dict[Tuple[str, str], Dict], severity_threshold: float = 0.3
) -> List[Dict]:
    """Detect all anomaly types and aggregate results.

    Call all detect_*_anomalies() functions, aggregate results into single list,
    filter by minimum severity threshold (0.3), deduplicate (if same region/date
    has multiple anomalies, keep highest severity), sort by severity descending,
    save to outputs/anomalies/anomalies_{timestamp}.json.

    Args:
        canonical_df: Canonical dataset with all regions
        baseline_models: Dict of baseline models keyed by (state, district)
        severity_threshold: Minimum severity to include (default 0.3)

    Returns:
        List of anomaly dicts sorted by severity descending
    """
    logger.info("Running all anomaly detection methods")

    # Detect all anomaly types
    spike_anomalies = detect_spike_anomalies(canonical_df, baseline_models)
    drop_anomalies = detect_drop_anomalies(canonical_df, baseline_models)
    silence_anomalies = detect_silence_anomalies(canonical_df, baseline_models)
    reversal_anomalies = detect_trend_reversal(canonical_df, baseline_models)
    volatility_anomalies = detect_volatility_anomalies(canonical_df, baseline_models)
    structural_anomalies = detect_structural_break(canonical_df, baseline_models)

    # Aggregate all anomalies
    all_anomalies = (
        spike_anomalies
        + drop_anomalies
        + silence_anomalies
        + reversal_anomalies
        + volatility_anomalies
        + structural_anomalies
    )

    logger.info(f"Total anomalies before filtering: {len(all_anomalies)}")

    # Filter by severity threshold
    filtered_anomalies = [a for a in all_anomalies if a["severity"] >= severity_threshold]

    logger.info(f"Anomalies after severity filtering (>={severity_threshold}): {len(filtered_anomalies)}")

    # Deduplicate: if same region/date has multiple anomalies, keep highest severity
    dedup_key_func = lambda a: (a["region"]["state"], a["region"]["district"], a["date"], a["signal"])

    # Group by dedup key
    dedup_groups = {}
    for anomaly in filtered_anomalies:
        key = dedup_key_func(anomaly)
        if key not in dedup_groups:
            dedup_groups[key] = []
        dedup_groups[key].append(anomaly)

    # Keep highest severity from each group
    deduplicated_anomalies = []
    for key, group in dedup_groups.items():
        highest_severity = max(group, key=lambda a: a["severity"])
        deduplicated_anomalies.append(highest_severity)

    logger.info(f"Anomalies after deduplication: {len(deduplicated_anomalies)}")

    # Sort by severity descending
    sorted_anomalies = sorted(deduplicated_anomalies, key=lambda a: a["severity"], reverse=True)

    # Save to JSON
    anomalies_dir = Path(ANOMALIES_DIR)
    anomalies_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = anomalies_dir / f"anomalies_{timestamp}.json"

    with open(output_path, "w") as f:
        json.dump(sorted_anomalies, f, indent=2)

    logger.info(f"Saved {len(sorted_anomalies)} anomalies to {output_path}")

    # Log processing metadata
    anomaly_type_distribution = {}
    for anomaly in sorted_anomalies:
        atype = anomaly["anomaly_type"]
        anomaly_type_distribution[atype] = anomaly_type_distribution.get(atype, 0) + 1

    severity_distribution = {
        "low (<0.5)": len([a for a in sorted_anomalies if a["severity"] < 0.5]),
        "medium (0.5-0.7)": len([a for a in sorted_anomalies if 0.5 <= a["severity"] < 0.7]),
        "high (>=0.7)": len([a for a in sorted_anomalies if a["severity"] >= 0.7]),
    }

    log_processing_metadata(
        "anomaly_detection",
        total_anomalies_count=len(sorted_anomalies),
        anomaly_type_distribution=anomaly_type_distribution,
        severity_distribution=severity_distribution,
        thresholds_used={
            "z_score_threshold": 3.0,
            "silence_days": 7,
            "volatility_multiplier": 2.0,
            "severity_threshold": severity_threshold,
        },
    )

    return sorted_anomalies
