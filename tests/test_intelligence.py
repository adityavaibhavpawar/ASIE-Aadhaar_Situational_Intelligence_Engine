"""
Tests for Intelligence Interpretation and Risk Prioritization

Tests signatures.py and risk.py modules for pattern detection, intelligence
generation, priority assignment, and action recommendations.
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json

from asie.signatures import (
    detect_lifecycle_break,
    detect_bio_failure_loop,
    detect_migration_churn,
    detect_center_outage,
    detect_peer_deviation,
    interpret_anomalies,
)
from asie.risk import assign_priority_level, generate_action_recommendations, generate_intelligence_reports


class TestDetectLifecycleBreak:
    """Test lifecycle break pattern detection"""

    def test_detect_lifecycle_break_enrol_spike_without_updates(self):
        """Test detection of enrolment spike without demo/bio updates"""
        # Create anomalies list with enrolment spike only
        anomalies = [
            {
                "anomaly_id": "a1b2c3d4",
                "region": {"state": "Karnataka", "district": "Bangalore Urban"},
                "date": "2024-06-15",
                "signal": "age_5_17",
                "anomaly_type": "spike",
                "magnitude": 4.5,
                "severity": 0.8,
                "observed_value": 360,
                "baseline_value": 80,
            }
        ]

        # Create minimal canonical df
        canonical_df = pd.DataFrame(
            {
                "date": ["2024-06-15"],
                "state": ["Karnataka"],
                "district": ["Bangalore Urban"],
                "age_5_17": [360],
                "demo_age_5_17": [20],  # No spike
                "bio_age_5_17": [15],  # No spike
            }
        )

        reports = detect_lifecycle_break(anomalies, canonical_df)

        assert len(reports) == 1
        assert reports[0]["pattern_type"] == "lifecycle_break"
        assert reports[0]["region"]["district"] == "Bangalore Urban"
        assert reports[0]["date"] == "2024-06-15"
        assert "enrolment" in reports[0]["plain_language_summary"].lower()
        assert "without lifecycle updates" in reports[0]["plain_language_summary"].lower()
        assert "audit" in reports[0]["recommended_action"].lower()
        assert reports[0]["confidence"] == 0.85

    def test_no_lifecycle_break_when_updates_present(self):
        """Test no lifecycle break when demo/bio updates present"""
        # Create anomalies with both enrolment and demo spikes
        anomalies = [
            {
                "anomaly_id": "a1",
                "region": {"state": "Karnataka", "district": "Bangalore Urban"},
                "date": "2024-06-15",
                "signal": "age_5_17",
                "anomaly_type": "spike",
                "magnitude": 4.5,
                "severity": 0.8,
                "observed_value": 360,
                "baseline_value": 80,
            },
            {
                "anomaly_id": "a2",
                "region": {"state": "Karnataka", "district": "Bangalore Urban"},
                "date": "2024-06-15",
                "signal": "demo_age_5_17",
                "anomaly_type": "spike",
                "magnitude": 3.0,  # Significant spike
                "severity": 0.6,
            },
        ]

        canonical_df = pd.DataFrame(
            {
                "date": ["2024-06-15"],
                "state": ["Karnataka"],
                "district": ["Bangalore Urban"],
                "age_5_17": [360],
                "demo_age_5_17": [200],
                "bio_age_5_17": [15],
            }
        )

        reports = detect_lifecycle_break(anomalies, canonical_df)

        assert len(reports) == 0  # No lifecycle break


class TestDetectBioFailureLoop:
    """Test biometric failure loop pattern detection"""

    def test_detect_bio_failure_loop(self):
        """Test detection of bio spike without demo spike"""
        anomalies = [
            {
                "anomaly_id": "b1",
                "region": {"state": "Tamil Nadu", "district": "Chennai"},
                "date": "2024-07-10",
                "signal": "bio_age_5_17",
                "anomaly_type": "spike",
                "magnitude": 3.8,
                "severity": 0.7,
                "observed_value": 250,
                "baseline_value": 65,
            }
        ]

        canonical_df = pd.DataFrame(
            {
                "date": ["2024-07-10"],
                "state": ["Tamil Nadu"],
                "district": ["Chennai"],
                "bio_age_5_17": [250],
                "demo_age_5_17": [30],  # No spike
            }
        )

        reports = detect_bio_failure_loop(anomalies, canonical_df)

        assert len(reports) == 1
        assert reports[0]["pattern_type"] == "bio_failure_loop"
        assert "biometric" in reports[0]["plain_language_summary"].lower()
        assert "sensor" in reports[0]["likely_cause"].lower()
        assert "inspect" in reports[0]["recommended_action"].lower()
        assert reports[0]["confidence"] == 0.80


class TestDetectMigrationChurn:
    """Test migration churn pattern detection"""

    def test_detect_migration_churn(self):
        """Test detection of demo spike without enrolment spike"""
        anomalies = [
            {
                "anomaly_id": "c1",
                "region": {"state": "Maharashtra", "district": "Mumbai Suburban"},
                "date": "2024-08-20",
                "signal": "demo_age_5_17",
                "anomaly_type": "spike",
                "magnitude": 3.2,
                "severity": 0.65,
                "observed_value": 320,
                "baseline_value": 100,
            }
        ]

        canonical_df = pd.DataFrame(
            {
                "date": ["2024-08-20"],
                "state": ["Maharashtra"],
                "district": ["Mumbai Suburban"],
                "demo_age_5_17": [320],
                "age_5_17": [50],  # No spike
                "age_18_greater": [40],  # No spike
            }
        )

        reports = detect_migration_churn(anomalies, canonical_df)

        assert len(reports) == 1
        assert reports[0]["pattern_type"] == "migration_churn"
        assert (
            "address churn" in reports[0]["plain_language_summary"].lower()
            or "demographic" in reports[0]["plain_language_summary"].lower()
        )
        assert "migration" in reports[0]["likely_cause"].lower()
        assert "monitor" in reports[0]["recommended_action"].lower()
        assert reports[0]["confidence"] == 0.75


class TestDetectCenterOutage:
    """Test center outage pattern detection"""

    def test_detect_center_outage_all_signals_silent(self):
        """Test detection when all signal groups have silence"""
        anomalies = [
            # Enrolment silence
            {
                "anomaly_id": "d1",
                "region": {"state": "Gujarat", "district": "Ahmedabad"},
                "date": "2024-09-01",
                "signal": "age_5_17",
                "anomaly_type": "silence",
                "severity": 0.8,
                "days_silent": 10,
            },
            {
                "anomaly_id": "d2",
                "region": {"state": "Gujarat", "district": "Ahmedabad"},
                "date": "2024-09-01",
                "signal": "age_18_greater",
                "anomaly_type": "silence",
                "severity": 0.8,
                "days_silent": 10,
            },
            # Demo silence
            {
                "anomaly_id": "d3",
                "region": {"state": "Gujarat", "district": "Ahmedabad"},
                "date": "2024-09-01",
                "signal": "demo_age_5_17",
                "anomaly_type": "silence",
                "severity": 0.75,
                "days_silent": 10,
            },
            # Bio silence
            {
                "anomaly_id": "d4",
                "region": {"state": "Gujarat", "district": "Ahmedabad"},
                "date": "2024-09-01",
                "signal": "bio_age_5_17",
                "anomaly_type": "silence",
                "severity": 0.7,
                "days_silent": 10,
            },
        ]

        canonical_df = pd.DataFrame()  # Not used for center outage detection

        reports = detect_center_outage(anomalies, canonical_df)

        assert len(reports) == 1
        assert reports[0]["pattern_type"] == "center_outage"
        assert reports[0]["region"]["district"] == "Ahmedabad"
        assert "silence" in reports[0]["plain_language_summary"].lower()
        assert "center offline" in reports[0]["likely_cause"].lower() or "network" in reports[0]["likely_cause"].lower()
        assert "urgent" in reports[0]["recommended_action"].lower()
        assert reports[0]["confidence"] == 0.90
        assert reports[0]["days_silent"] == 10

    def test_no_center_outage_with_partial_silence(self):
        """Test no outage when only some signal groups silent"""
        anomalies = [
            # Only enrolment silence, no demo/bio silence
            {
                "anomaly_id": "e1",
                "region": {"state": "Gujarat", "district": "Ahmedabad"},
                "date": "2024-09-01",
                "signal": "age_5_17",
                "anomaly_type": "silence",
                "severity": 0.8,
                "days_silent": 10,
            }
        ]

        canonical_df = pd.DataFrame()

        reports = detect_center_outage(anomalies, canonical_df)

        assert len(reports) == 0  # No center outage


class TestDetectPeerDeviation:
    """Test peer deviation pattern detection"""

    def test_detect_peer_deviation_underperformance(self):
        """Test detection of district underperforming vs state average"""
        # Create canonical df with multiple districts
        dates = pd.date_range("2024-10-01", periods=5, freq="D")

        canonical_df = pd.DataFrame(
            {
                "date": list(dates) * 3,
                "state": ["Rajasthan"] * 15,
                "district": ["Jaipur"] * 5 + ["Jodhpur"] * 5 + ["Udaipur"] * 5,
                "age_5_17": [50, 52, 51, 53, 50]
                + [200, 205, 198, 202, 200]
                + [20, 22, 21, 19, 20],  # Udaipur underperforms
            }
        )

        anomalies = []  # Peer deviation doesn't require anomalies

        reports = detect_peer_deviation(anomalies, canonical_df)

        # Should detect Udaipur underperformance
        udaipur_reports = [r for r in reports if r["region"]["district"] == "Udaipur"]
        assert len(udaipur_reports) >= 1

        report = udaipur_reports[0]
        assert report["pattern_type"] == "peer_deviation"
        assert "underperform" in report["plain_language_summary"].lower()
        assert report["percentage_of_expected"] < 50
        assert (
            "staffing" in report["recommended_action"].lower() or "operational" in report["recommended_action"].lower()
        )
        assert report["confidence"] == 0.70


class TestInterpretAnomalies:
    """Test interpret_anomalies orchestrator"""

    def test_interpret_anomalies_comprehensive(self):
        """Test orchestrator with multiple pattern types"""
        anomalies = [
            # Lifecycle break
            {
                "anomaly_id": "f1",
                "region": {"state": "Karnataka", "district": "Mysuru"},
                "date": "2024-11-01",
                "signal": "age_5_17",
                "anomaly_type": "spike",
                "magnitude": 5.0,
                "severity": 0.85,
                "observed_value": 400,
                "baseline_value": 80,
            },
            # Bio failure loop
            {
                "anomaly_id": "f2",
                "region": {"state": "Karnataka", "district": "Belgaum"},
                "date": "2024-11-02",
                "signal": "bio_age_5_17",
                "anomaly_type": "spike",
                "magnitude": 3.5,
                "severity": 0.7,
                "observed_value": 280,
                "baseline_value": 80,
            },
        ]

        canonical_df = pd.DataFrame(
            {
                "date": ["2024-11-01", "2024-11-02"],
                "state": ["Karnataka", "Karnataka"],
                "district": ["Mysuru", "Belgaum"],
                "age_5_17": [400, 50],
                "demo_age_5_17": [30, 40],
                "bio_age_5_17": [25, 280],
            }
        )

        reports = interpret_anomalies(anomalies, canonical_df)

        # Should detect both patterns
        assert len(reports) >= 2

        pattern_types = [r["pattern_type"] for r in reports]
        assert "lifecycle_break" in pattern_types
        assert "bio_failure_loop" in pattern_types

        # Reports should be sorted by severity
        severities = [r["severity"] for r in reports]
        assert severities == sorted(severities, reverse=True)


class TestAssignPriorityLevel:
    """Test priority level assignment"""

    def test_assign_critical_priority_lifecycle_break(self):
        """Test critical priority for severe lifecycle break"""
        report = {"pattern_type": "lifecycle_break", "severity": 0.85}

        updated_report = assign_priority_level(report)

        assert updated_report["priority_level"] == "critical"

    def test_assign_high_priority_bio_failure(self):
        """Test high priority for severe bio failure loop"""
        report = {"pattern_type": "bio_failure_loop", "severity": 0.75}

        updated_report = assign_priority_level(report)

        assert updated_report["priority_level"] == "high"

    def test_assign_critical_priority_prolonged_outage(self):
        """Test critical priority for prolonged center outage"""
        report = {"pattern_type": "center_outage", "severity": 0.8, "days_silent": 20}

        updated_report = assign_priority_level(report)

        assert updated_report["priority_level"] == "critical"

    def test_assign_medium_priority_migration_churn(self):
        """Test medium priority for migration churn"""
        report = {"pattern_type": "migration_churn", "severity": 0.5}

        updated_report = assign_priority_level(report)

        assert updated_report["priority_level"] == "medium"


class TestGenerateActionRecommendations:
    """Test action recommendation generation"""

    def test_generate_lifecycle_break_action(self):
        """Test lifecycle break action recommendation"""
        report = {
            "pattern_type": "lifecycle_break",
            "region": {"state": "Karnataka", "district": "Bangalore Urban"},
            "date": "2024-06-15",
            "priority_level": "critical",
        }

        updated_report = generate_action_recommendations(report)

        action = updated_report["recommended_action"]
        assert "audit" in action.lower()
        assert "bangalore urban" in action.lower()
        assert "critical" in action.lower()
        assert "operator credentials" in action.lower()

    def test_generate_center_outage_action(self):
        """Test center outage action recommendation"""
        report = {
            "pattern_type": "center_outage",
            "region": {"state": "Gujarat", "district": "Ahmedabad"},
            "date": "2024-09-01",
            "priority_level": "critical",
        }

        updated_report = generate_action_recommendations(report)

        action = updated_report["recommended_action"]
        assert "urgent" in action.lower()
        assert "verify center" in action.lower()
        assert "network connectivity" in action.lower()
        assert "ahmedabad" in action.lower()


class TestGenerateIntelligenceReports:
    """Test complete intelligence report generation"""

    def test_generate_intelligence_reports_integration(self):
        """Integration test: Full pipeline from anomalies to final reports"""
        # Create known anomaly: enrolment spike without updates
        anomalies = [
            {
                "anomaly_id": "g1",
                "region": {"state": "Karnataka", "district": "Bangalore Urban"},
                "date": "2024-06-15",
                "signal": "age_5_17",
                "anomaly_type": "spike",
                "magnitude": 3.75,
                "severity": 0.8,
                "observed_value": 300,
                "baseline_value": 80,
            }
        ]

        canonical_df = pd.DataFrame(
            {
                "date": ["2024-06-15"],
                "state": ["Karnataka"],
                "district": ["Bangalore Urban"],
                "age_5_17": [300],
                "demo_age_5_17": [20],
                "bio_age_5_17": [15],
            }
        )

        reports = generate_intelligence_reports(anomalies, canonical_df, log_metadata=False)

        # Verify at least 1 report generated
        assert len(reports) >= 1

        # Find lifecycle break report
        lifecycle_reports = [r for r in reports if r["pattern_type"] == "lifecycle_break"]
        assert len(lifecycle_reports) >= 1

        report = lifecycle_reports[0]

        # Verify pattern type
        assert report["pattern_type"] == "lifecycle_break"

        # Verify priority assigned
        assert report["priority_level"] in ["critical", "high"]

        # Verify plain language summary
        assert "enrolment" in report["plain_language_summary"].lower()
        assert (
            "without lifecycle updates" in report["plain_language_summary"].lower()
            or "without" in report["plain_language_summary"].lower()
        )

        # Verify recommended action contains "Audit"
        assert "audit" in report["recommended_action"].lower()

        # Verify region matches
        assert report["region"]["district"] == "Bangalore Urban"
        assert report["region"]["state"] == "Karnataka"

        # Verify confidence present
        assert "confidence" in report
        assert 0.5 <= report["confidence"] <= 1.0


class TestIntelligenceEdgeCases:
    """Test edge cases in intelligence generation"""

    def test_empty_anomalies_returns_empty(self):
        """Test empty anomalies list returns empty reports"""
        anomalies = []
        canonical_df = pd.DataFrame(
            {"date": ["2024-01-01"], "state": ["Karnataka"], "district": ["Bangalore Urban"], "age_5_17": [50]}
        )

        reports = interpret_anomalies(anomalies, canonical_df)

        assert len(reports) == 0

    def test_non_spike_anomalies_ignored_by_lifecycle_detector(self):
        """Test lifecycle detector ignores non-spike anomalies"""
        anomalies = [
            {
                "anomaly_id": "h1",
                "region": {"state": "Karnataka", "district": "Mysuru"},
                "date": "2024-11-01",
                "signal": "age_5_17",
                "anomaly_type": "drop",  # Not a spike
                "magnitude": -3.0,
                "severity": 0.6,
            }
        ]

        canonical_df = pd.DataFrame(
            {"date": ["2024-11-01"], "state": ["Karnataka"], "district": ["Mysuru"], "age_5_17": [10]}
        )

        reports = detect_lifecycle_break(anomalies, canonical_df)

        assert len(reports) == 0
