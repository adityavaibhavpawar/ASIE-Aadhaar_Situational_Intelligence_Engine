"""Integration Tests for Anomaly Detection

Tests anomaly detection with synthetic data containing known anomalies.
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from asie.anomaly import (
    detect_spike_anomalies,
    detect_drop_anomalies,
    detect_silence_anomalies,
    detect_trend_reversal,
    detect_volatility_anomalies,
    detect_structural_break,
    detect_all_anomalies,
)


class TestDetectSpikeAnomalies:
    """Tests for spike anomaly detection."""

    def test_detect_spike_basic(self):
        """Test basic spike detection with 5x baseline."""
        # Create baseline model
        baseline_models = {
            ("Karnataka", "Bangalore Urban"): {
                "region": {"state": "Karnataka", "district": "Bangalore Urban"},
                "signals": {
                    "age_5_17": {"rolling_mean": [100] * 30, "rolling_std": [10] * 30}  # Baseline = 100  # Std = 10
                },
            }
        }

        # Create canonical data with spike (5x baseline = 500)
        dates = pd.date_range("2024-01-01", periods=30, freq="D")
        df = pd.DataFrame(
            {
                "date": dates,
                "state": ["Karnataka"] * 30,
                "district": ["Bangalore Urban"] * 30,
                "age_5_17": [100] * 29 + [500],  # Spike on last day
            }
        )
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize("UTC")

        # Detect spikes
        anomalies = detect_spike_anomalies(df, baseline_models, z_threshold=3.0)

        # Should detect 1 spike
        assert len(anomalies) == 1
        assert anomalies[0]["anomaly_type"] == "spike"
        assert anomalies[0]["signal"] == "age_5_17"
        assert anomalies[0]["observed_value"] == 500
        assert anomalies[0]["magnitude"] > 3.0  # Should be ~40 (500-100)/10


class TestDetectDropAnomalies:
    """Tests for drop anomaly detection."""

    def test_detect_drop_basic(self):
        """Test basic drop detection with -4x baseline."""
        # Create baseline model
        baseline_models = {
            ("Karnataka", "Bangalore Urban"): {
                "region": {"state": "Karnataka", "district": "Bangalore Urban"},
                "signals": {"age_5_17": {"rolling_mean": [100] * 30, "rolling_std": [10] * 30}},
            }
        }

        # Create canonical data with drop
        dates = pd.date_range("2024-01-01", periods=30, freq="D")
        df = pd.DataFrame(
            {
                "date": dates,
                "state": ["Karnataka"] * 30,
                "district": ["Bangalore Urban"] * 30,
                "age_5_17": [100] * 29 + [20],  # Drop on last day (z = (20-100)/10 = -8)
            }
        )
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize("UTC")

        # Detect drops
        anomalies = detect_drop_anomalies(df, baseline_models, z_threshold=-3.0)

        # Should detect 1 drop
        assert len(anomalies) == 1
        assert anomalies[0]["anomaly_type"] == "drop"
        assert anomalies[0]["signal"] == "age_5_17"
        assert anomalies[0]["magnitude"] < -3.0


class TestDetectSilenceAnomalies:
    """Tests for silence anomaly detection."""

    def test_detect_silence_basic(self):
        """Test silence detection with 10 consecutive NaN days."""
        # Create baseline model
        baseline_models = {
            ("Karnataka", "Bangalore Urban"): {
                "region": {"state": "Karnataka", "district": "Bangalore Urban"},
                "signals": {"age_5_17": {"rolling_mean": [100] * 30}},  # Non-zero baseline
            }
        }

        # Create canonical data with 10-day silence
        dates = pd.date_range("2024-01-01", periods=30, freq="D")
        values = [100] * 20 + [np.nan] * 10  # 10 days of silence
        df = pd.DataFrame(
            {"date": dates, "state": ["Karnataka"] * 30, "district": ["Bangalore Urban"] * 30, "age_5_17": values}
        )
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize("UTC")

        # Detect silence
        anomalies = detect_silence_anomalies(df, baseline_models, silence_threshold_days=7)

        # Should detect 1 silence anomaly
        assert len(anomalies) == 1
        assert anomalies[0]["anomaly_type"] == "silence"
        assert anomalies[0]["silence_duration_days"] == 10
        assert anomalies[0]["severity"] == pytest.approx(10 / 30, abs=0.01)  # 10/30 = 0.33


class TestDetectTrendReversal:
    """Tests for trend reversal detection."""

    def test_detect_reversal_basic(self):
        """Test trend reversal detection."""
        # Create baseline model
        baseline_models = {
            ("Karnataka", "Bangalore Urban"): {
                "region": {"state": "Karnataka", "district": "Bangalore Urban"},
                "signals": {"age_5_17": {}},
            }
        }

        # Create data with trend reversal
        dates = pd.date_range("2024-01-01", periods=40, freq="D")
        # First 30 days: upward trend
        # Last 10 days: downward trend
        values = list(range(100, 130)) + list(range(130, 120, -1))
        df = pd.DataFrame(
            {"date": dates, "state": ["Karnataka"] * 40, "district": ["Bangalore Urban"] * 40, "age_5_17": values}
        )
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize("UTC")

        # Detect reversal
        anomalies = detect_trend_reversal(df, baseline_models, recent_window=7, historical_window=30)

        # Should detect reversal
        assert len(anomalies) >= 1
        assert anomalies[0]["anomaly_type"] == "reversal"


class TestDetectVolatilityAnomalies:
    """Tests for volatility anomaly detection."""

    def test_detect_volatility_basic(self):
        """Test volatility anomaly detection."""
        # Create baseline model with low historical std
        baseline_models = {
            ("Karnataka", "Bangalore Urban"): {
                "region": {"state": "Karnataka", "district": "Bangalore Urban"},
                "signals": {"age_5_17": {"historical_std": 5.0}},  # Low baseline volatility
            }
        }

        # Create data with stable period then volatile period
        dates = pd.date_range("2024-01-01", periods=30, freq="D")
        # First 23 days: stable (std ~5)
        # Last 7 days: highly volatile (std >10)
        values = [100] * 23 + [80, 120, 70, 130, 60, 140, 50]
        df = pd.DataFrame(
            {"date": dates, "state": ["Karnataka"] * 30, "district": ["Bangalore Urban"] * 30, "age_5_17": values}
        )
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize("UTC")

        # Detect volatility
        anomalies = detect_volatility_anomalies(df, baseline_models, recent_window=7, volatility_multiplier=2.0)

        # Should detect volatility anomaly
        assert len(anomalies) == 1
        assert anomalies[0]["anomaly_type"] == "volatility"
        assert anomalies[0]["observed_value"] > 2 * anomalies[0]["baseline_value"]


class TestDetectStructuralBreak:
    """Tests for structural break detection."""

    def test_detect_structural_break_basic(self):
        """Test structural break detection with abnormal ratio."""
        # Create baseline model with normal ratio (median=0.3, iqr=0.05)
        baseline_models = {
            ("Karnataka", "Bangalore Urban"): {
                "region": {"state": "Karnataka", "district": "Bangalore Urban"},
                "ratios": {"demo_to_enrol_5_17": {"median": 0.3, "iqr": 0.05, "q1": 0.275, "q3": 0.325}},
            }
        }

        # Create data with abnormal ratio
        dates = pd.date_range("2024-01-01", periods=10, freq="D")
        df = pd.DataFrame(
            {
                "date": dates,
                "state": ["Karnataka"] * 10,
                "district": ["Bangalore Urban"] * 10,
                "age_5_17": [100] * 10,
                "demo_age_5_17": [30] * 9 + [5],  # Last day: ratio = 0.05 (way below median - 2*iqr = 0.2)
            }
        )
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize("UTC")

        # Detect structural break
        anomalies = detect_structural_break(df, baseline_models, iqr_multiplier=2.0)

        # Should detect structural break
        assert len(anomalies) == 1
        assert anomalies[0]["anomaly_type"] == "structural_break"
        assert anomalies[0]["signal"] == "demo_to_enrol_5_17"


class TestDetectAllAnomalies:
    """Integration test for all anomaly detection."""

    def test_detect_all_with_multiple_anomaly_types(self):
        """Test comprehensive anomaly detection with spike, drop, and silence."""
        # Create baseline models
        baseline_models = {
            ("Karnataka", "Bangalore Urban"): {
                "region": {"state": "Karnataka", "district": "Bangalore Urban"},
                "signals": {
                    "age_5_17": {"rolling_mean": [100] * 50, "rolling_std": [10] * 50, "historical_std": 10.0},
                    "age_18_greater": {"rolling_mean": [200] * 50, "rolling_std": [15] * 50, "historical_std": 15.0},
                    "demo_age_5_17": {"rolling_mean": [30] * 50, "rolling_std": [5] * 50, "historical_std": 5.0},
                },
                "ratios": {"demo_to_enrol_5_17": {"median": 0.3, "iqr": 0.05, "q1": 0.275, "q3": 0.325}},
            }
        }

        # Create canonical data with injected anomalies
        dates = pd.date_range("2024-01-01", periods=50, freq="D")

        # Build data with specific anomalies
        age_5_17_values = [100] * 50
        age_5_17_values[10] = 500  # SPIKE on day 10 (5x baseline, z = 40)

        age_18_greater_values = [200] * 50
        age_18_greater_values[20] = 80  # DROP on day 20 (-4x baseline, z = -8)

        demo_age_5_17_values = [30] * 30 + [np.nan] * 10 + [30] * 10  # SILENCE for 10 days (days 30-39)

        df = pd.DataFrame(
            {
                "date": dates,
                "state": ["Karnataka"] * 50,
                "district": ["Bangalore Urban"] * 50,
                "age_5_17": age_5_17_values,
                "age_18_greater": age_18_greater_values,
                "demo_age_5_17": demo_age_5_17_values,
            }
        )
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize("UTC")

        # Detect all anomalies
        anomalies = detect_all_anomalies(df, baseline_models, severity_threshold=0.3)

        # Should detect at least 3 anomalies (spike, drop, silence)
        assert len(anomalies) >= 3

        # Check anomaly types present
        anomaly_types = [a["anomaly_type"] for a in anomalies]
        assert "spike" in anomaly_types
        assert "drop" in anomaly_types
        assert "silence" in anomaly_types

        # Verify spike severity
        spike_anomalies = [a for a in anomalies if a["anomaly_type"] == "spike"]
        assert len(spike_anomalies) >= 1
        assert spike_anomalies[0]["severity"] > 0.4

        # Verify silence severity
        silence_anomalies = [a for a in anomalies if a["anomaly_type"] == "silence"]
        assert len(silence_anomalies) >= 1
        assert silence_anomalies[0]["severity"] == pytest.approx(10 / 30, abs=0.01)

        # Verify anomalies sorted by severity
        severities = [a["severity"] for a in anomalies]
        assert severities == sorted(severities, reverse=True)

    def test_deduplication_keeps_highest_severity(self):
        """Test that deduplication keeps highest severity anomaly."""
        # Create baseline with multiple signals
        baseline_models = {
            ("Karnataka", "Bangalore Urban"): {
                "region": {"state": "Karnataka", "district": "Bangalore Urban"},
                "signals": {"age_5_17": {"rolling_mean": [100] * 10, "rolling_std": [10] * 10}},
            }
        }

        # Create data where same region/date/signal has multiple anomaly conditions
        # This could happen if the value is both a spike and causes volatility
        dates = pd.date_range("2024-01-01", periods=10, freq="D")
        df = pd.DataFrame(
            {
                "date": dates,
                "state": ["Karnataka"] * 10,
                "district": ["Bangalore Urban"] * 10,
                "age_5_17": [100] * 9 + [500],  # Extreme spike on last day
            }
        )
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize("UTC")

        # Detect all (should deduplicate)
        anomalies = detect_all_anomalies(df, baseline_models, severity_threshold=0.0)

        # Check that for same region/date/signal, only one anomaly remains
        region_date_signal_keys = [
            (a["region"]["state"], a["region"]["district"], a["date"], a["signal"]) for a in anomalies
        ]
        assert len(region_date_signal_keys) == len(set(region_date_signal_keys))


class TestAnomalyDetectionEdgeCases:
    """Test edge cases in anomaly detection."""

    def test_no_baseline_model_skips_detection(self):
        """Test that regions without baseline models are skipped."""
        baseline_models = {
            ("Karnataka", "Bangalore Urban"): {
                "signals": {"age_5_17": {"rolling_mean": [100] * 10, "rolling_std": [10] * 10}}
            }
        }

        # Data for different region (no baseline)
        dates = pd.date_range("2024-01-01", periods=10, freq="D")
        df = pd.DataFrame(
            {
                "date": dates,
                "state": ["Tamil Nadu"] * 10,  # Different state
                "district": ["Chennai"] * 10,
                "age_5_17": [500] * 10,  # Would be spike if baseline existed
            }
        )
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize("UTC")

        anomalies = detect_spike_anomalies(df, baseline_models)

        # Should detect nothing (no baseline)
        assert len(anomalies) == 0

    def test_nan_values_skipped(self):
        """Test that NaN observed values are skipped."""
        baseline_models = {
            ("Karnataka", "Bangalore Urban"): {
                "signals": {"age_5_17": {"rolling_mean": [100] * 10, "rolling_std": [10] * 10}}
            }
        }

        dates = pd.date_range("2024-01-01", periods=10, freq="D")
        df = pd.DataFrame(
            {
                "date": dates,
                "state": ["Karnataka"] * 10,
                "district": ["Bangalore Urban"] * 10,
                "age_5_17": [np.nan] * 10,  # All NaN
            }
        )
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize("UTC")

        anomalies = detect_spike_anomalies(df, baseline_models)

        # Should detect nothing (all NaN)
        assert len(anomalies) == 0

    def test_zero_baseline_std_handled(self):
        """Test that zero baseline std doesn't cause division errors."""
        baseline_models = {
            ("Karnataka", "Bangalore Urban"): {
                "signals": {"age_5_17": {"rolling_mean": [100] * 10, "rolling_std": [0] * 10}}  # Zero std
            }
        }

        dates = pd.date_range("2024-01-01", periods=10, freq="D")
        df = pd.DataFrame(
            {"date": dates, "state": ["Karnataka"] * 10, "district": ["Bangalore Urban"] * 10, "age_5_17": [500] * 10}
        )
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize("UTC")

        # Should not crash
        anomalies = detect_spike_anomalies(df, baseline_models)

        # Will use std=1 as fallback, so will detect spikes
        assert len(anomalies) > 0
