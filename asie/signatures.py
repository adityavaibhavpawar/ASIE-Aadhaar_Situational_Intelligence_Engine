"""
Semantic Pattern Interpretation Module

Converts statistical anomalies into plain-language intelligence reports with context,
likely causes, and actionable recommendations. Maps anomaly combinations to known
operational patterns (lifecycle breaks, biometric failures, migration churn, outages,
peer deviations).

Constitution Alignment:
- Principle I (Explainability): Every anomaly gets human-readable interpretation
- Principle VII (Intelligence-First): Focus on actionable intelligence, not raw statistics

Functions:
- detect_lifecycle_break(): Identifies suspicious creation patterns (enrolment spikes
  without corresponding demographic/biometric updates)
- detect_bio_failure_loop(): Detects biometric authentication retry loops
- detect_migration_churn(): Identifies migration waves (demographic updates without
  new enrolments)
- detect_center_outage(): Detects complete operational cessation (all signals silent)
- detect_peer_deviation(): Identifies underperforming regions vs state average
- interpret_anomalies(): Orchestrator that applies all pattern detectors and generates
  intelligence reports
"""

import logging
import uuid
from typing import List, Dict, Any
from datetime import datetime, timedelta
import pandas as pd
import numpy as np

from asie.config import OUTPUTS_DIR

logger = logging.getLogger(__name__)


def detect_lifecycle_break(anomalies: List[Dict[str, Any]], canonical_df: pd.DataFrame) -> List[Dict[str, Any]]:
    """
    Detect suspicious creation patterns: high enrolment without lifecycle updates.

    Lifecycle breaks occur when:
    - Enrolment signals spike (age_0_5, age_5_17, age_18_greater)
    - BUT corresponding demographic/biometric signals do NOT spike on same date
    - Suggests bulk invalid registrations or data entry errors

    Args:
        anomalies: List of anomaly dicts from detect_all_anomalies()
        canonical_df: Canonical dataset with all signals

    Returns:
        List of intelligence report dicts with pattern_type="lifecycle_break"
    """
    logger.info("Detecting lifecycle break patterns...")

    intelligence_reports = []

    # Filter to spike anomalies on enrolment signals
    enrol_signals = ["age_0_5", "age_5_17", "age_18_greater"]
    enrol_spikes = [a for a in anomalies if a.get("anomaly_type") == "spike" and a.get("signal") in enrol_signals]

    for enrol_anomaly in enrol_spikes:
        region_state = enrol_anomaly["region"]["state"]
        region_district = enrol_anomaly["region"]["district"]
        anomaly_date = enrol_anomaly["date"]
        signal = enrol_anomaly["signal"]
        magnitude = enrol_anomaly["magnitude"]
        severity = enrol_anomaly["severity"]

        # Check if corresponding demo/bio signals also spiked on same date
        # Demo signals: demo_age_5_17, demo_age_17_
        # Bio signals: bio_age_5_17, bio_age_17_
        demo_bio_signals = ["demo_age_5_17", "demo_age_17_", "bio_age_5_17", "bio_age_17_"]

        # Look for demo/bio spikes on same date/region
        has_demo_bio_spike = False
        for other_anomaly in anomalies:
            if (
                other_anomaly.get("anomaly_type") == "spike"
                and other_anomaly.get("region", {}).get("state") == region_state
                and other_anomaly.get("region", {}).get("district") == region_district
                and other_anomaly.get("date") == anomaly_date
                and other_anomaly.get("signal") in demo_bio_signals
            ):
                # Check if z_score is significant (>= 1.0 means it spiked)
                if other_anomaly.get("magnitude", 0) >= 1.0:
                    has_demo_bio_spike = True
                    break

        # If no demo/bio spike, classify as lifecycle break
        if not has_demo_bio_spike:
            intelligence_id = str(uuid.uuid4())

            # Generate plain language summary
            plain_language_summary = (
                f"Suspicious creation pattern detected: high enrolment "
                f"({magnitude:.1f}x normal) without lifecycle updates in "
                f"{region_district}, {region_state}. Possible bulk invalid enrolments."
            )

            likely_cause = (
                f"Possible bulk invalid enrolments or data entry error at enrollment "
                f"center in {region_district} district"
            )

            impact_assessment = (
                f"Integrity risk: {int(enrol_anomaly.get('observed_value', 0))} "
                f"enrolments may be invalid (expected {int(enrol_anomaly.get('baseline_value', 0))})"
            )

            recommended_action = (
                f"Audit enrolment center in {region_district}. Verify operator credentials. "
                f"Review enrolment records from {anomaly_date} and subsequent 3 days."
            )

            # Confidence: 0.85 for clear lifecycle break pattern
            confidence = 0.85

            report = {
                "intelligence_id": intelligence_id,
                "anomaly_id": enrol_anomaly.get("anomaly_id"),
                "region": {"state": region_state, "district": region_district},
                "date": anomaly_date,
                "signal": signal,
                "pattern_type": "lifecycle_break",
                "plain_language_summary": plain_language_summary,
                "likely_cause": likely_cause,
                "impact_assessment": impact_assessment,
                "recommended_action": recommended_action,
                "confidence": confidence,
                "severity": severity,
                "magnitude": magnitude,
            }

            intelligence_reports.append(report)
            logger.info(f"Lifecycle break detected: {intelligence_id} in {region_district} on {anomaly_date}")

    logger.info(f"Detected {len(intelligence_reports)} lifecycle break patterns")
    return intelligence_reports


def detect_bio_failure_loop(anomalies: List[Dict[str, Any]], canonical_df: pd.DataFrame) -> List[Dict[str, Any]]:
    """
    Detect biometric authentication failure loops.

    Bio failure loops occur when:
    - Biometric signals spike (bio_age_5_17, bio_age_17_)
    - BUT demographic signals do NOT spike
    - Suggests residents retrying biometric authentication due to sensor degradation

    Args:
        anomalies: List of anomaly dicts from detect_all_anomalies()
        canonical_df: Canonical dataset with all signals

    Returns:
        List of intelligence report dicts with pattern_type="bio_failure_loop"
    """
    logger.info("Detecting biometric failure loop patterns...")

    intelligence_reports = []

    # Filter to spike anomalies on biometric signals
    bio_signals = ["bio_age_5_17", "bio_age_17_"]
    bio_spikes = [a for a in anomalies if a.get("anomaly_type") == "spike" and a.get("signal") in bio_signals]

    for bio_anomaly in bio_spikes:
        region_state = bio_anomaly["region"]["state"]
        region_district = bio_anomaly["region"]["district"]
        anomaly_date = bio_anomaly["date"]
        signal = bio_anomaly["signal"]
        magnitude = bio_anomaly["magnitude"]
        severity = bio_anomaly["severity"]

        # Check if corresponding demo signals also spiked on same date
        demo_signals = ["demo_age_5_17", "demo_age_17_"]

        # Look for demo spikes on same date/region
        has_demo_spike = False
        for other_anomaly in anomalies:
            if (
                other_anomaly.get("anomaly_type") == "spike"
                and other_anomaly.get("region", {}).get("state") == region_state
                and other_anomaly.get("region", {}).get("district") == region_district
                and other_anomaly.get("date") == anomaly_date
                and other_anomaly.get("signal") in demo_signals
            ):
                # Check if magnitude is significant (>= 1.0)
                if other_anomaly.get("magnitude", 0) >= 1.0:
                    has_demo_spike = True
                    break

        # If no demo spike, classify as bio failure loop
        if not has_demo_spike:
            intelligence_id = str(uuid.uuid4())

            # Generate plain language summary
            plain_language_summary = (
                f"Biometric authentication failure loop detected: residents retrying "
                f"biometric updates ({magnitude:.1f}x normal) without demographic changes "
                f"in {region_district}, {region_state}. Likely sensor degradation."
            )

            likely_cause = (
                f"Fingerprint sensor degradation or iris scanner malfunction at "
                f"enrollment center in {region_district}"
            )

            impact_assessment = (
                f"Service quality risk: {int(bio_anomaly.get('observed_value', 0))} "
                f"biometric retries (expected {int(bio_anomaly.get('baseline_value', 0))}). "
                f"Residents experiencing authentication failures."
            )

            recommended_action = (
                f"Inspect biometric hardware at center in {region_district}. "
                f"Run diagnostic tests on fingerprint sensors. "
                f"Check matching algorithm version."
            )

            # Confidence: 0.80 for bio failure loop pattern
            confidence = 0.80

            report = {
                "intelligence_id": intelligence_id,
                "anomaly_id": bio_anomaly.get("anomaly_id"),
                "region": {"state": region_state, "district": region_district},
                "date": anomaly_date,
                "signal": signal,
                "pattern_type": "bio_failure_loop",
                "plain_language_summary": plain_language_summary,
                "likely_cause": likely_cause,
                "impact_assessment": impact_assessment,
                "recommended_action": recommended_action,
                "confidence": confidence,
                "severity": severity,
                "magnitude": magnitude,
            }

            intelligence_reports.append(report)
            logger.info(f"Bio failure loop detected: {intelligence_id} in {region_district} on {anomaly_date}")

    logger.info(f"Detected {len(intelligence_reports)} bio failure loop patterns")
    return intelligence_reports


def detect_migration_churn(anomalies: List[Dict[str, Any]], canonical_df: pd.DataFrame) -> List[Dict[str, Any]]:
    """
    Detect migration churn patterns: address updates without new enrolments.

    Migration churn occurs when:
    - Demographic signals spike (demo_age_5_17, demo_age_17_)
    - BUT enrolment signals do NOT spike
    - Suggests migration wave or planned relocation

    Args:
        anomalies: List of anomaly dicts from detect_all_anomalies()
        canonical_df: Canonical dataset with all signals

    Returns:
        List of intelligence report dicts with pattern_type="migration_churn"
    """
    logger.info("Detecting migration churn patterns...")

    intelligence_reports = []

    # Filter to spike anomalies on demographic signals
    demo_signals = ["demo_age_5_17", "demo_age_17_"]
    demo_spikes = [a for a in anomalies if a.get("anomaly_type") == "spike" and a.get("signal") in demo_signals]

    for demo_anomaly in demo_spikes:
        region_state = demo_anomaly["region"]["state"]
        region_district = demo_anomaly["region"]["district"]
        anomaly_date = demo_anomaly["date"]
        signal = demo_anomaly["signal"]
        magnitude = demo_anomaly["magnitude"]
        severity = demo_anomaly["severity"]

        # Check if corresponding enrolment signals also spiked on same date
        enrol_signals = ["age_0_5", "age_5_17", "age_18_greater"]

        # Look for enrolment spikes on same date/region
        has_enrol_spike = False
        for other_anomaly in anomalies:
            if (
                other_anomaly.get("anomaly_type") == "spike"
                and other_anomaly.get("region", {}).get("state") == region_state
                and other_anomaly.get("region", {}).get("district") == region_district
                and other_anomaly.get("date") == anomaly_date
                and other_anomaly.get("signal") in enrol_signals
            ):
                # Check if magnitude is significant (>= 1.0)
                if other_anomaly.get("magnitude", 0) >= 1.0:
                    has_enrol_spike = True
                    break

        # If no enrolment spike, classify as migration churn
        if not has_enrol_spike:
            intelligence_id = str(uuid.uuid4())

            # Generate plain language summary
            plain_language_summary = (
                f"Address churn surge: demographic updates ({magnitude:.1f}x normal) "
                f"without new enrolments in {region_district}, {region_state}. "
                f"Likely migration wave."
            )

            likely_cause = f"Migration wave or planned relocation in {region_district} district"

            impact_assessment = (
                f"Capacity risk: {int(demo_anomaly.get('observed_value', 0))} "
                f"demographic updates (expected {int(demo_anomaly.get('baseline_value', 0))}). "
                f"May require additional center capacity."
            )

            recommended_action = (
                f"Monitor for capacity issues in {region_district}. "
                f"Verify address update procedures. "
                f"Cross-check with local migration reports."
            )

            # Confidence: 0.75 for migration churn pattern
            confidence = 0.75

            report = {
                "intelligence_id": intelligence_id,
                "anomaly_id": demo_anomaly.get("anomaly_id"),
                "region": {"state": region_state, "district": region_district},
                "date": anomaly_date,
                "signal": signal,
                "pattern_type": "migration_churn",
                "plain_language_summary": plain_language_summary,
                "likely_cause": likely_cause,
                "impact_assessment": impact_assessment,
                "recommended_action": recommended_action,
                "confidence": confidence,
                "severity": severity,
                "magnitude": magnitude,
            }

            intelligence_reports.append(report)
            logger.info(f"Migration churn detected: {intelligence_id} in {region_district} on {anomaly_date}")

    logger.info(f"Detected {len(intelligence_reports)} migration churn patterns")
    return intelligence_reports


def detect_center_outage(anomalies: List[Dict[str, Any]], canonical_df: pd.DataFrame) -> List[Dict[str, Any]]:
    """
    Detect center outages: complete activity cessation across all signal groups.

    Center outages occur when:
    - ALL three signal groups have silence anomalies simultaneously:
      * Enrolment group: age_0_5, age_5_17, age_18_greater
      * Demographic group: demo_age_5_17, demo_age_17_
      * Biometric group: bio_age_5_17, bio_age_17_
    - Suggests enrollment center offline or network connectivity failure

    Args:
        anomalies: List of anomaly dicts from detect_all_anomalies()
        canonical_df: Canonical dataset with all signals

    Returns:
        List of intelligence report dicts with pattern_type="center_outage"
    """
    logger.info("Detecting center outage patterns...")

    intelligence_reports = []

    # Filter to silence anomalies
    silence_anomalies = [a for a in anomalies if a.get("anomaly_type") == "silence"]

    # Group by region and date
    from collections import defaultdict

    region_date_signals = defaultdict(lambda: defaultdict(list))

    for anomaly in silence_anomalies:
        region_key = (anomaly["region"]["state"], anomaly["region"]["district"])
        date_key = anomaly["date"]
        signal = anomaly["signal"]
        region_date_signals[region_key][date_key].append(anomaly)

    # Check each region/date for complete outage
    enrol_signals = {"age_0_5", "age_5_17", "age_18_greater"}
    demo_signals = {"demo_age_5_17", "demo_age_17_"}
    bio_signals = {"bio_age_5_17", "bio_age_17_"}

    for region_key, date_dict in region_date_signals.items():
        region_state, region_district = region_key

        for date_key, anomalies_on_date in date_dict.items():
            # Check if all three signal groups are present
            signals_present = {a["signal"] for a in anomalies_on_date}

            has_enrol_silence = bool(enrol_signals & signals_present)
            has_demo_silence = bool(demo_signals & signals_present)
            has_bio_silence = bool(bio_signals & signals_present)

            # If all three groups have silence, it's a center outage
            if has_enrol_silence and has_demo_silence and has_bio_silence:
                intelligence_id = str(uuid.uuid4())

                # Calculate aggregate severity and duration
                max_severity = max(a.get("severity", 0) for a in anomalies_on_date)
                max_days_silent = max(a.get("days_silent", 0) for a in anomalies_on_date)

                # Generate plain language summary
                plain_language_summary = (
                    f"Complete signal silence detected since {date_key} in "
                    f"{region_district}, {region_state} ({max_days_silent} days). "
                    f"Likely center outage or network failure."
                )

                likely_cause = f"Enrollment center offline or network connectivity failure in " f"{region_district}"

                impact_assessment = (
                    f"Service disruption: All UIDAI services unavailable for "
                    f"{max_days_silent} days. Residents unable to access enrolment, "
                    f"updates, or authentication."
                )

                recommended_action = (
                    f"URGENT: Verify center operational status in {region_district}. "
                    f"Check network connectivity. Contact regional coordinator immediately."
                )

                # Confidence: 0.90 for center outage (very clear pattern)
                confidence = 0.90

                report = {
                    "intelligence_id": intelligence_id,
                    "anomaly_id": anomalies_on_date[0].get("anomaly_id"),  # Reference first anomaly
                    "region": {"state": region_state, "district": region_district},
                    "date": date_key,
                    "signal": "all_signals",  # Multi-stream pattern
                    "pattern_type": "center_outage",
                    "plain_language_summary": plain_language_summary,
                    "likely_cause": likely_cause,
                    "impact_assessment": impact_assessment,
                    "recommended_action": recommended_action,
                    "confidence": confidence,
                    "severity": max_severity,
                    "days_silent": max_days_silent,
                    "affected_signals_count": len(anomalies_on_date),
                }

                intelligence_reports.append(report)
                logger.info(f"Center outage detected: {intelligence_id} in {region_district} on {date_key}")

    logger.info(f"Detected {len(intelligence_reports)} center outage patterns")
    return intelligence_reports


def detect_peer_deviation(anomalies: List[Dict[str, Any]], canonical_df: pd.DataFrame) -> List[Dict[str, Any]]:
    """
    Detect peer deviation: region underperforms compared to state average.

    Peer deviation occurs when:
    - A district's signal values are consistently <0.5 * state_mean for ≥3 consecutive days
    - Suggests operational issues or staffing shortages

    Args:
        anomalies: List of anomaly dicts from detect_all_anomalies()
        canonical_df: Canonical dataset with all signals

    Returns:
        List of intelligence report dicts with pattern_type="peer_deviation"
    """
    logger.info("Detecting peer deviation patterns...")

    intelligence_reports = []

    # Ensure date column is datetime
    if not pd.api.types.is_datetime64_any_dtype(canonical_df["date"]):
        canonical_df = canonical_df.copy()
        canonical_df["date"] = pd.to_datetime(canonical_df["date"])

    # Signals to check for peer deviation
    signals_to_check = ["age_5_17", "age_18_greater", "demo_age_5_17", "bio_age_5_17"]

    # For each state, compute state-wide mean for each signal and date
    for state in canonical_df["state"].unique():
        state_df = canonical_df[canonical_df["state"] == state].copy()

        for signal in signals_to_check:
            if signal not in state_df.columns:
                continue

            # Compute state-wide mean per date
            state_means = state_df.groupby("date")[signal].mean().reset_index()
            state_means.rename(columns={signal: "state_mean"}, inplace=True)

            # For each district in the state
            for district in state_df["district"].unique():
                district_df = state_df[state_df["district"] == district].copy()

                # Merge with state means
                district_df = district_df.merge(state_means, on="date", how="left")

                # Check if district value < 0.5 * state_mean
                district_df["is_underperforming"] = district_df[signal] < (0.5 * district_df["state_mean"])

                # Find consecutive underperforming days
                district_df = district_df.sort_values("date")
                district_df["underperform_group"] = (
                    district_df["is_underperforming"] != district_df["is_underperforming"].shift()
                ).cumsum()

                # Filter to underperforming groups
                underperform_groups = district_df[district_df["is_underperforming"]].groupby("underperform_group")

                for group_id, group_df in underperform_groups:
                    consecutive_days = len(group_df)

                    # Flag if ≥3 consecutive days
                    if consecutive_days >= 3:
                        start_date = group_df["date"].min().strftime("%Y-%m-%d")
                        end_date = group_df["date"].max().strftime("%Y-%m-%d")

                        # Calculate percentage of expected
                        avg_district_value = group_df[signal].mean()
                        avg_state_mean = group_df["state_mean"].mean()

                        if avg_state_mean > 0:
                            percentage_of_expected = (avg_district_value / avg_state_mean) * 100
                        else:
                            percentage_of_expected = 0

                        intelligence_id = str(uuid.uuid4())

                        # Generate plain language summary
                        plain_language_summary = (
                            f"{district} underperforms compared to {state} average: "
                            f"{signal} rate {percentage_of_expected:.0f}% of expected "
                            f"over {consecutive_days} days ({start_date} to {end_date}). "
                            f"Possible operational issue."
                        )

                        likely_cause = f"Operational issue or staffing shortage in {district} district"

                        impact_assessment = (
                            f"Performance gap: {district} averaging {avg_district_value:.0f} "
                            f"{signal} vs state average {avg_state_mean:.0f} "
                            f"({percentage_of_expected:.0f}% of expected)"
                        )

                        recommended_action = (
                            f"Compare staffing levels with peer districts in {state}. "
                            f"Review operational metrics for {district}. "
                            f"Investigate resource allocation."
                        )

                        # Confidence: 0.70 for peer deviation
                        confidence = 0.70

                        # Severity based on how far below expected
                        severity = min(1.0, (1.0 - percentage_of_expected / 100) * 2)

                        report = {
                            "intelligence_id": intelligence_id,
                            "anomaly_id": None,  # Not tied to specific anomaly
                            "region": {"state": state, "district": district},
                            "date": start_date,
                            "signal": signal,
                            "pattern_type": "peer_deviation",
                            "plain_language_summary": plain_language_summary,
                            "likely_cause": likely_cause,
                            "impact_assessment": impact_assessment,
                            "recommended_action": recommended_action,
                            "confidence": confidence,
                            "severity": severity,
                            "consecutive_days": consecutive_days,
                            "percentage_of_expected": percentage_of_expected,
                        }

                        intelligence_reports.append(report)
                        logger.info(f"Peer deviation detected: {intelligence_id} in {district} on {start_date}")

    logger.info(f"Detected {len(intelligence_reports)} peer deviation patterns")
    return intelligence_reports


def interpret_anomalies(anomalies: List[Dict[str, Any]], canonical_df: pd.DataFrame) -> List[Dict[str, Any]]:
    """
    Orchestrator: Apply all pattern detection functions and generate intelligence reports.

    Calls all detect_*() functions to classify anomalies into semantic patterns,
    generates plain-language intelligence reports with context, causes, and actions.

    Args:
        anomalies: List of anomaly dicts from detect_all_anomalies()
        canonical_df: Canonical dataset with all signals

    Returns:
        List of intelligence report dicts, saved to outputs/intelligence/
    """
    logger.info("Starting anomaly interpretation...")

    all_reports = []

    # Run all pattern detectors
    lifecycle_reports = detect_lifecycle_break(anomalies, canonical_df)
    all_reports.extend(lifecycle_reports)

    bio_failure_reports = detect_bio_failure_loop(anomalies, canonical_df)
    all_reports.extend(bio_failure_reports)

    migration_reports = detect_migration_churn(anomalies, canonical_df)
    all_reports.extend(migration_reports)

    outage_reports = detect_center_outage(anomalies, canonical_df)
    all_reports.extend(outage_reports)

    peer_deviation_reports = detect_peer_deviation(anomalies, canonical_df)
    all_reports.extend(peer_deviation_reports)

    # Sort by severity (descending) for prioritization
    all_reports.sort(key=lambda r: r.get("severity", 0), reverse=True)

    # Save to JSON
    intelligence_dir = OUTPUTS_DIR / "intelligence"
    intelligence_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = intelligence_dir / f"intelligence_report_{timestamp}.json"

    import json

    with open(output_file, "w") as f:
        json.dump(
            {
                "generated_at": datetime.now().isoformat(),
                "total_reports": len(all_reports),
                "pattern_distribution": {
                    "lifecycle_break": len(lifecycle_reports),
                    "bio_failure_loop": len(bio_failure_reports),
                    "migration_churn": len(migration_reports),
                    "center_outage": len(outage_reports),
                    "peer_deviation": len(peer_deviation_reports),
                },
                "intelligence_reports": all_reports,
            },
            f,
            indent=2,
        )

    logger.info(f"Generated {len(all_reports)} intelligence reports, saved to {output_file}")

    return all_reports
