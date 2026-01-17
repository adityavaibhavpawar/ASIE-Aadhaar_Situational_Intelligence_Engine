"""
Risk Prioritization and Action Recommendation Module

Assigns priority levels (critical/high/medium/low) to intelligence reports based on
pattern type and severity, and generates region-specific action recommendations.

Constitution Alignment:
- Principle VII (Intelligence-First): Focus on actionable intelligence with clear priorities

Functions:
- assign_priority_level(): Assigns priority based on pattern type and severity
- generate_action_recommendations(): Formats region-specific recommended actions
- generate_intelligence_reports(): Orchestrator that creates final intelligence reports
  with priorities and actions
"""

import logging
import json
from typing import List, Dict, Any
from datetime import datetime
from pathlib import Path

from asie.config import OUTPUTS_DIR
from asie.signatures import interpret_anomalies

logger = logging.getLogger(__name__)


def assign_priority_level(intelligence_report: Dict[str, Any]) -> Dict[str, Any]:
    """
    Assign priority level based on pattern type and severity.

    Priority Rules:
    - CRITICAL: Lifecycle break with severity >0.7, OR all signals silent >14 days
    - HIGH: Bio failure loop with severity >0.6, OR peer deviation >50%
    - MEDIUM: Migration churn, volatility, single-signal spikes <0.6 severity
    - LOW: Minor deviations, short-duration silence (<7 days)

    Args:
        intelligence_report: Intelligence report dict from interpret_anomalies()

    Returns:
        Updated intelligence report dict with priority_level field
    """
    pattern_type = intelligence_report.get("pattern_type")
    severity = intelligence_report.get("severity", 0)

    # Initialize priority
    priority_level = "low"

    # Critical conditions
    if pattern_type == "lifecycle_break" and severity > 0.7:
        priority_level = "critical"
    elif pattern_type == "center_outage":
        days_silent = intelligence_report.get("days_silent", 0)
        if days_silent > 14:
            priority_level = "critical"
        elif days_silent > 7:
            priority_level = "high"
        else:
            priority_level = "medium"

    # High priority conditions
    elif pattern_type == "bio_failure_loop" and severity > 0.6:
        priority_level = "high"
    elif pattern_type == "peer_deviation":
        percentage = intelligence_report.get("percentage_of_expected", 100)
        if percentage < 50:
            priority_level = "high"
        else:
            priority_level = "medium"

    # Medium priority conditions
    elif pattern_type in ["migration_churn", "lifecycle_break", "bio_failure_loop"]:
        if severity > 0.4:
            priority_level = "medium"
        else:
            priority_level = "low"

    # Update report
    intelligence_report["priority_level"] = priority_level

    return intelligence_report


def generate_action_recommendations(intelligence_report: Dict[str, Any]) -> Dict[str, Any]:
    """
    Generate region-specific action recommendations based on pattern type.

    Uses mapping table from plan.md to format recommended_action strings with
    region-specific details (center ID inferred from district, date ranges for audit).

    Args:
        intelligence_report: Intelligence report dict with priority_level assigned

    Returns:
        Updated intelligence report dict with enhanced recommended_action field
    """
    pattern_type = intelligence_report.get("pattern_type")
    region_state = intelligence_report["region"]["state"]
    region_district = intelligence_report["region"]["district"]
    date = intelligence_report.get("date")
    priority = intelligence_report.get("priority_level", "medium")

    # Pattern-specific action recommendations
    if pattern_type == "lifecycle_break":
        recommended_action = (
            f"[{priority.upper()}] Audit enrolment center in {region_district}, {region_state}. "
            f"Actions required: "
            f"(1) Verify operator credentials for all staff working on {date}. "
            f"(2) Review enrolment records from {date} and subsequent 3 days for anomalies. "
            f"(3) Cross-check against demographic/biometric update logs. "
            f"(4) If bulk invalid enrolments confirmed, initiate reversal procedure."
        )

    elif pattern_type == "bio_failure_loop":
        recommended_action = (
            f"[{priority.upper()}] Inspect biometric hardware at center in {region_district}, {region_state}. "
            f"Actions required: "
            f"(1) Run diagnostic tests on fingerprint sensors and iris scanners. "
            f"(2) Check biometric matching algorithm version (should be v2.5+). "
            f"(3) Review sensor calibration logs for drift. "
            f"(4) If hardware degradation confirmed, schedule replacement."
        )

    elif pattern_type == "migration_churn":
        recommended_action = (
            f"[{priority.upper()}] Monitor capacity in {region_district}, {region_state}. "
            f"Actions required: "
            f"(1) Verify address update procedures are being followed correctly. "
            f"(2) Cross-check with local migration reports from district administration. "
            f"(3) Assess if additional center capacity needed for demographic updates. "
            f"(4) Alert regional coordinator if surge continues beyond 7 days."
        )

    elif pattern_type == "center_outage":
        recommended_action = (
            f"[{priority.upper()}] URGENT: Verify center operational status in {region_district}, {region_state}. "
            f"Actions required: "
            f"(1) Contact center manager immediately to confirm operational status. "
            f"(2) Check network connectivity (VPN, leased line status). "
            f"(3) Verify power supply and backup systems. "
            f"(4) If center offline, dispatch field technician for on-site assessment. "
            f"(5) Notify regional coordinator and escalate to state nodal officer if outage >24 hours."
        )

    elif pattern_type == "peer_deviation":
        recommended_action = (
            f"[{priority.upper()}] Investigate performance gap in {region_district}, {region_state}. "
            f"Actions required: "
            f"(1) Compare staffing levels with peer districts in {region_state}. "
            f"(2) Review operational metrics (avg daily throughput, center open hours). "
            f"(3) Check for recurring equipment issues or supply shortages. "
            f"(4) Schedule performance review with district coordinator."
        )

    else:
        # Fallback for unknown pattern types
        recommended_action = intelligence_report.get("recommended_action", "No specific action recommended.")

    # Update report
    intelligence_report["recommended_action"] = recommended_action

    return intelligence_report


def generate_intelligence_reports(
    anomalies: List[Dict[str, Any]], canonical_df, log_metadata: bool = True
) -> List[Dict[str, Any]]:
    """
    Orchestrator: Generate final intelligence reports with priorities and actions.

    Workflow:
    1. Call interpret_anomalies() to get base intelligence reports
    2. Assign priority levels to each report
    3. Generate enhanced action recommendations
    4. Sort by priority (critical > high > medium > low)
    5. Save to outputs/intelligence/
    6. Log metadata for audit trail

    Args:
        anomalies: List of anomaly dicts from detect_all_anomalies()
        canonical_df: Canonical dataset with all signals
        log_metadata: If True, log processing metadata for audit trail

    Returns:
        List of final intelligence reports sorted by priority
    """
    logger.info("Generating intelligence reports with priorities and actions...")

    # Step 1: Get base intelligence reports
    intelligence_reports = interpret_anomalies(anomalies, canonical_df)

    # Step 2 & 3: Assign priorities and generate actions
    for report in intelligence_reports:
        report = assign_priority_level(report)
        report = generate_action_recommendations(report)

    # Step 4: Sort by priority
    priority_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
    intelligence_reports.sort(
        key=lambda r: (priority_order.get(r.get("priority_level", "low"), 4), -r.get("severity", 0))
    )

    # Step 5: Save to JSON
    intelligence_dir = OUTPUTS_DIR / "intelligence"
    intelligence_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = intelligence_dir / f"final_intelligence_report_{timestamp}.json"

    # Calculate distribution stats
    pattern_distribution = {}
    priority_distribution = {}
    confidences = []

    for report in intelligence_reports:
        # Pattern distribution
        pattern = report.get("pattern_type", "unknown")
        pattern_distribution[pattern] = pattern_distribution.get(pattern, 0) + 1

        # Priority distribution
        priority = report.get("priority_level", "unknown")
        priority_distribution[priority] = priority_distribution.get(priority, 0) + 1

        # Confidence stats
        confidence = report.get("confidence")
        if confidence is not None:
            confidences.append(confidence)

    confidence_stats = {
        "mean": sum(confidences) / len(confidences) if confidences else 0,
        "min": min(confidences) if confidences else 0,
        "max": max(confidences) if confidences else 0,
    }

    output_data = {
        "generated_at": datetime.now().isoformat(),
        "total_reports": len(intelligence_reports),
        "pattern_distribution": pattern_distribution,
        "priority_distribution": priority_distribution,
        "confidence_stats": confidence_stats,
        "intelligence_reports": intelligence_reports,
    }

    with open(output_file, "w") as f:
        json.dump(output_data, f, indent=2)

    logger.info(f"Generated {len(intelligence_reports)} final intelligence reports, saved to {output_file}")

    # Step 6: Log metadata for audit trail
    if log_metadata:
        from asie.config import log_processing_metadata

        log_processing_metadata(
            stage="intelligence_generation",
            total_reports_count=len(intelligence_reports),
            pattern_type_distribution=pattern_distribution,
            priority_distribution=priority_distribution,
            confidence_stats=confidence_stats,
            output_file=str(output_file),
        )

    return intelligence_reports
