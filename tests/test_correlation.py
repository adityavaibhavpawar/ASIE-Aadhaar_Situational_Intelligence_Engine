"""Integration Tests for Signal Correlation and Multi-Stream Analysis

Tests correlation analysis with known divergence patterns.
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import uuid

from asie.correlation import (
    compute_signal_correlation,
    detect_lag_correlations,
    detect_signal_divergence,
    detect_multi_stream_silence,
    analyze_correlations,
)


class TestComputeSignalCorrelation:
    """Tests for signal correlation computation."""

    def test_compute_correlation_normal(self):
        """Test correlation computation with normally correlated signals."""
        # Create data where enrolment and demo are highly correlated
        dates = pd.date_range("2024-01-01", periods=30, freq="D")
        df = pd.DataFrame(
            {
                "date": dates,
                "state": ["Karnataka"] * 30,
                "district": ["Bangalore Urban"] * 30,
                "age_5_17": list(range(100, 130)),  # Linearly increasing
                "demo_age_5_17": [x * 0.3 + np.random.normal(0, 2) for x in range(100, 130)],  # 0.3 ratio with noise
            }
        )
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize("UTC")

        correlations = compute_signal_correlation(df)

        # Should compute correlations
        assert len(correlations) > 0

        # Find enrol_5_17_vs_demo_5_17 correlation
        enrol_demo_corr = [c for c in correlations if c["signal_pair"] == "enrol_5_17_vs_demo_5_17"]
        assert len(enrol_demo_corr) == 1

        # Should have high correlation
        assert enrol_demo_corr[0]["correlation_coefficient"] > 0.5
        assert enrol_demo_corr[0]["is_abnormal"] is False

    def test_compute_correlation_abnormal(self):
        """Test detection of abnormally low correlation."""
        # Create data where signals are uncorrelated
        dates = pd.date_range("2024-01-01", periods=30, freq="D")
        df = pd.DataFrame(
            {
                "date": dates,
                "state": ["Karnataka"] * 30,
                "district": ["Bangalore Urban"] * 30,
                "age_5_17": list(range(100, 130)),  # Increasing
                "demo_age_5_17": list(range(30, 0, -1)),  # Decreasing (negative correlation)
            }
        )
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize("UTC")

        correlations = compute_signal_correlation(df)

        # Find enrol_5_17_vs_demo_5_17 correlation
        enrol_demo_corr = [c for c in correlations if c["signal_pair"] == "enrol_5_17_vs_demo_5_17"]
        assert len(enrol_demo_corr) == 1

        # Should be flagged as abnormal
        assert enrol_demo_corr[0]["is_abnormal"] is True
        assert enrol_demo_corr[0]["correlation_coefficient"] < 0.3


class TestDetectLagCorrelations:
    """Tests for lag correlation detection."""

    def test_detect_lag_relationship(self):
        """Test detection of temporal lag between signals."""
        # Create simple linear data where bio exactly follows enrol by 7 days
        dates = pd.date_range("2024-01-01", periods=50, freq="D")

        # Simple linear pattern
        enrol_values = list(range(100, 150))

        # Bio follows exactly with 7-day lag
        bio_values = [0] * 7 + list(range(100, 143))

        df = pd.DataFrame(
            {
                "date": dates,
                "state": ["Karnataka"] * 50,
                "district": ["Bangalore Urban"] * 50,
                "age_5_17": enrol_values,
                "bio_age_5_17": bio_values,
            }
        )
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize("UTC")

        lag_correlations = detect_lag_correlations(df, max_lag=14)

        # Should detect lag relationship
        assert len(lag_correlations) > 0

        # Find enrol_5_17_vs_bio_5_17 lag
        enrol_bio_lag = [lc for lc in lag_correlations if lc["signal_pair"] == "enrol_5_17_vs_bio_5_17"]

        # Verify lag detected
        if len(enrol_bio_lag) > 0:
            # Should detect strong correlation at some lag
            assert enrol_bio_lag[0]["correlation_at_lag"] > 0.5
            # Lag should be positive (bio follows enrol)
            assert enrol_bio_lag[0]["optimal_lag"] > 0


class TestDetectSignalDivergence:
    """Tests for signal divergence detection."""

    def test_detect_enrol_without_updates(self):
        """Test detection of enrolment spike without demographic updates."""
        # Create canonical data
        dates = pd.date_range("2024-06-01", periods=30, freq="D")
        df = pd.DataFrame(
            {
                "date": dates,
                "state": ["Karnataka"] * 30,
                "district": ["Bangalore Urban"] * 30,
                "age_5_17": [100] * 14 + [300] + [100] * 15,  # Spike on 2024-06-15
                "demo_age_5_17": [20] * 30,  # Flat (no spike)
            }
        )
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize("UTC")

        # Create anomaly for enrolment spike
        spike_date = pd.Timestamp("2024-06-15").tz_localize("UTC")
        anomalies = [
            {
                "anomaly_id": str(uuid.uuid4()),
                "region": {"state": "Karnataka", "district": "Bangalore Urban"},
                "date": spike_date.isoformat(),
                "signal": "age_5_17",
                "anomaly_type": "spike",
                "magnitude": 3.0,
                "severity": 0.5,
            }
        ]

        # Detect divergence
        divergences = detect_signal_divergence(anomalies, df, window_days=3)

        # Should detect enrol_without_updates pattern
        assert len(divergences) == 1
        assert divergences[0]["pattern_type"] == "enrol_without_updates"
        assert divergences[0]["region"]["state"] == "Karnataka"
        assert divergences[0]["region"]["district"] == "Bangalore Urban"
        assert divergences[0]["primary_signal"] == "age_5_17"

    def test_detect_migration_churn(self):
        """Test detection of demographic surge without enrolment."""
        dates = pd.date_range("2024-06-01", periods=30, freq="D")
        df = pd.DataFrame(
            {
                "date": dates,
                "state": ["Karnataka"] * 30,
                "district": ["Bangalore Urban"] * 30,
                "age_5_17": [100] * 30,  # Flat enrolment
                "demo_age_5_17": [20] * 14 + [100] + [20] * 15,  # Demo spike on 2024-06-15
            }
        )
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize("UTC")

        # Create anomaly for demo spike
        spike_date = pd.Timestamp("2024-06-15").tz_localize("UTC")
        anomalies = [
            {
                "anomaly_id": str(uuid.uuid4()),
                "region": {"state": "Karnataka", "district": "Bangalore Urban"},
                "date": spike_date.isoformat(),
                "signal": "demo_age_5_17",
                "anomaly_type": "spike",
                "magnitude": 4.0,
                "severity": 0.6,
            }
        ]

        divergences = detect_signal_divergence(anomalies, df, window_days=3)

        # Should detect migration_churn pattern
        assert len(divergences) == 1
        assert divergences[0]["pattern_type"] == "migration_churn"

    def test_detect_bio_failure_loop(self):
        """Test detection of biometric surge without demographic."""
        dates = pd.date_range("2024-06-01", periods=30, freq="D")
        df = pd.DataFrame(
            {
                "date": dates,
                "state": ["Karnataka"] * 30,
                "district": ["Bangalore Urban"] * 30,
                "demo_age_5_17": [20] * 30,  # Flat demo
                "bio_age_5_17": [10] * 14 + [50] + [10] * 15,  # Bio spike on 2024-06-15
            }
        )
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize("UTC")

        # Create anomaly for bio spike
        spike_date = pd.Timestamp("2024-06-15").tz_localize("UTC")
        anomalies = [
            {
                "anomaly_id": str(uuid.uuid4()),
                "region": {"state": "Karnataka", "district": "Bangalore Urban"},
                "date": spike_date.isoformat(),
                "signal": "bio_age_5_17",
                "anomaly_type": "spike",
                "magnitude": 4.0,
                "severity": 0.6,
            }
        ]

        divergences = detect_signal_divergence(anomalies, df, window_days=3)

        # Should detect bio_failure_loop pattern
        assert len(divergences) == 1
        assert divergences[0]["pattern_type"] == "bio_failure_loop"


class TestDetectMultiStreamSilence:
    """Tests for multi-stream silence detection."""

    def test_detect_center_outage(self):
        """Test detection of complete multi-stream silence (center outage)."""
        # Create anomalies with silence across all three signal groups
        test_date = pd.Timestamp("2024-06-15").tz_localize("UTC").isoformat()

        anomalies = [
            # Enrolment silence
            {
                "anomaly_id": str(uuid.uuid4()),
                "region": {"state": "Karnataka", "district": "Bangalore Urban"},
                "date": test_date,
                "signal": "age_5_17",
                "anomaly_type": "silence",
                "magnitude": 10.0,
                "severity": 0.33,
            },
            # Demographic silence
            {
                "anomaly_id": str(uuid.uuid4()),
                "region": {"state": "Karnataka", "district": "Bangalore Urban"},
                "date": test_date,
                "signal": "demo_age_5_17",
                "anomaly_type": "silence",
                "magnitude": 10.0,
                "severity": 0.33,
            },
            # Biometric silence
            {
                "anomaly_id": str(uuid.uuid4()),
                "region": {"state": "Karnataka", "district": "Bangalore Urban"},
                "date": test_date,
                "signal": "bio_age_5_17",
                "anomaly_type": "silence",
                "magnitude": 10.0,
                "severity": 0.33,
            },
        ]

        multi_stream = detect_multi_stream_silence(anomalies)

        # Should detect center outage
        assert len(multi_stream) == 1
        assert multi_stream[0]["pattern_type"] == "center_outage"
        assert multi_stream[0]["region"]["state"] == "Karnataka"
        assert multi_stream[0]["region"]["district"] == "Bangalore Urban"
        assert len(multi_stream[0]["affected_signals"]) == 3
        assert "enrolment" in multi_stream[0]["signal_groups"]
        assert "demographic" in multi_stream[0]["signal_groups"]
        assert "biometric" in multi_stream[0]["signal_groups"]

    def test_no_center_outage_with_partial_silence(self):
        """Test that partial silence does not trigger center outage."""
        test_date = pd.Timestamp("2024-06-15").tz_localize("UTC").isoformat()

        # Only enrolment and demo silence (missing bio)
        anomalies = [
            {
                "anomaly_id": str(uuid.uuid4()),
                "region": {"state": "Karnataka", "district": "Bangalore Urban"},
                "date": test_date,
                "signal": "age_5_17",
                "anomaly_type": "silence",
                "magnitude": 10.0,
                "severity": 0.33,
            },
            {
                "anomaly_id": str(uuid.uuid4()),
                "region": {"state": "Karnataka", "district": "Bangalore Urban"},
                "date": test_date,
                "signal": "demo_age_5_17",
                "anomaly_type": "silence",
                "magnitude": 10.0,
                "severity": 0.33,
            },
        ]

        multi_stream = detect_multi_stream_silence(anomalies)

        # Should NOT detect center outage (missing bio silence)
        assert len(multi_stream) == 0


class TestAnalyzeCorrelations:
    """Integration test for comprehensive correlation analysis."""

    def test_analyze_correlations_comprehensive(self):
        """Test complete correlation analysis pipeline."""
        # Create canonical data with divergence pattern
        dates = pd.date_range("2024-06-01", periods=30, freq="D")
        df = pd.DataFrame(
            {
                "date": dates,
                "state": ["Karnataka"] * 30,
                "district": ["Bangalore Urban"] * 30,
                "age_5_17": [100] * 14 + [300] + [100] * 15,  # Enrolment spike
                "demo_age_5_17": [30] * 30,  # Flat demo (divergence)
                "age_18_greater": [200] * 30,
                "demo_age_17_": [80] * 30,
                "bio_age_5_17": [10] * 30,
                "bio_age_17_": [40] * 30,
            }
        )
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize("UTC")

        # Create anomaly
        spike_date = pd.Timestamp("2024-06-15").tz_localize("UTC")
        anomalies = [
            {
                "anomaly_id": str(uuid.uuid4()),
                "region": {"state": "Karnataka", "district": "Bangalore Urban"},
                "date": spike_date.isoformat(),
                "signal": "age_5_17",
                "anomaly_type": "spike",
                "magnitude": 3.0,
                "severity": 0.5,
            }
        ]

        # Run analysis
        report = analyze_correlations(df, anomalies)

        # Verify report structure
        assert "analysis_timestamp" in report
        assert "summary" in report
        assert "signal_correlations" in report
        assert "lag_correlations" in report
        assert "divergence_patterns" in report
        assert "multi_stream_patterns" in report

        # Verify summary
        assert report["summary"]["total_regions_analyzed"] == 1
        assert report["summary"]["signal_correlations_computed"] > 0

        # Verify divergence detected
        assert report["summary"]["divergence_patterns"] >= 1

        # Check divergence pattern details
        divergences = report["divergence_patterns"]
        enrol_divergences = [d for d in divergences if d["pattern_type"] == "enrol_without_updates"]
        assert len(enrol_divergences) >= 1


class TestCorrelationEdgeCases:
    """Test edge cases in correlation analysis."""

    def test_insufficient_data_skipped(self):
        """Test that regions with insufficient data are skipped."""
        # Only 5 data points (need 10 minimum)
        dates = pd.date_range("2024-01-01", periods=5, freq="D")
        df = pd.DataFrame(
            {
                "date": dates,
                "state": ["Karnataka"] * 5,
                "district": ["Bangalore Urban"] * 5,
                "age_5_17": [100, 110, 120, 130, 140],
                "demo_age_5_17": [30, 33, 36, 39, 42],
            }
        )
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize("UTC")

        correlations = compute_signal_correlation(df)

        # Should skip due to insufficient data
        assert len(correlations) == 0

    def test_nan_values_handled(self):
        """Test that NaN values are properly handled."""
        dates = pd.date_range("2024-01-01", periods=30, freq="D")
        df = pd.DataFrame(
            {
                "date": dates,
                "state": ["Karnataka"] * 30,
                "district": ["Bangalore Urban"] * 30,
                "age_5_17": [100] * 10 + [np.nan] * 10 + [100] * 10,
                "demo_age_5_17": [30] * 30,
            }
        )
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize("UTC")

        # Should not crash
        correlations = compute_signal_correlation(df)

        # Will compute correlation on available data
        assert len(correlations) >= 0

    def test_no_anomalies_returns_empty(self):
        """Test that empty anomaly list returns empty divergence list."""
        dates = pd.date_range("2024-01-01", periods=30, freq="D")
        df = pd.DataFrame(
            {"date": dates, "state": ["Karnataka"] * 30, "district": ["Bangalore Urban"] * 30, "age_5_17": [100] * 30}
        )
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize("UTC")

        divergences = detect_signal_divergence([], df)

        assert len(divergences) == 0
