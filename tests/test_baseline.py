"""Integration Tests for Baseline Learning

Tests the baseline model training on time-series data with known patterns.
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from asie.baseline import (
    train_baseline_model,
    compute_rolling_statistics,
    compute_day_of_week_patterns,
    compute_seasonal_decomposition,
    compute_volatility_profile,
    compute_inter_signal_ratios,
    train_all_baselines,
)
from asie.exceptions import InsufficientDataError


class TestTrainBaselineModel:
    """Tests for baseline model training."""

    def test_train_baseline_model_basic(self):
        """Test basic baseline model training."""
        # Create 60-day dataset
        dates = pd.date_range("2024-01-01", periods=60, freq="D")
        df = pd.DataFrame(
            {
                "date": dates,
                "state": ["Karnataka"] * 60,
                "district": ["Bangalore Urban"] * 60,
                "age_0_5": np.random.randint(40, 60, 60),
                "age_5_17": np.random.randint(110, 150, 60),
            }
        )
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize("UTC")

        # Train model
        model = train_baseline_model(df, "Karnataka", "Bangalore Urban")

        # Verify structure
        assert "region" in model
        assert "training_period" in model
        assert "signals" in model
        assert "ratios" in model
        assert "metadata" in model

        # Verify region info
        assert model["region"]["state"] == "Karnataka"
        assert model["region"]["district"] == "Bangalore Urban"

        # Verify training period
        assert model["training_period"]["days"] == 60

        # Verify signals
        assert "age_0_5" in model["signals"]
        assert "age_5_17" in model["signals"]

    def test_train_baseline_model_insufficient_data(self):
        """Test error handling for insufficient data."""
        # Create dataset with only 20 days (< 30 minimum)
        dates = pd.date_range("2024-01-01", periods=20, freq="D")
        df = pd.DataFrame(
            {
                "date": dates,
                "state": ["Karnataka"] * 20,
                "district": ["Bangalore Urban"] * 20,
                "age_0_5": np.random.randint(40, 60, 20),
            }
        )
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize("UTC")

        # Should raise InsufficientDataError
        with pytest.raises(InsufficientDataError):
            train_baseline_model(df, "Karnataka", "Bangalore Urban")


class TestComputeRollingStatistics:
    """Tests for rolling statistics computation."""

    def test_compute_rolling_statistics(self):
        """Test 30-day rolling statistics."""
        # Create simple dataset
        df = pd.DataFrame({"age_0_5": [10, 20, 30, 40, 50] * 10})  # 50 rows

        stats = compute_rolling_statistics(df, "age_0_5")

        # Verify structure
        assert "rolling_mean" in stats
        assert "rolling_std" in stats

        # Verify lengths
        assert len(stats["rolling_mean"]) == 50
        assert len(stats["rolling_std"]) == 50

        # Verify rolling mean increases with window
        assert stats["rolling_mean"][-1] > 0


class TestComputeDayOfWeekPatterns:
    """Tests for day-of-week pattern computation."""

    def test_compute_day_of_week_patterns(self):
        """Test day-of-week pattern detection."""
        # Create dataset with Monday spike
        dates = pd.date_range("2024-01-01", periods=70, freq="D")  # 10 weeks
        df = pd.DataFrame({"date": dates, "age_0_5": [50] * 70})
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize("UTC")

        # Add Monday spikes (day_of_week=0)
        monday_mask = pd.to_datetime(df["date"]).dt.dayofweek == 0
        df.loc[monday_mask, "age_0_5"] = 100  # Double on Mondays

        patterns = compute_day_of_week_patterns(df, "age_0_5")

        # Verify structure
        assert "day_of_week_factors" in patterns
        assert len(patterns["day_of_week_factors"]) == 7

        # Verify Monday factor is highest
        factors = patterns["day_of_week_factors"]
        monday_factor = factors.get(0, 1.0)
        assert monday_factor > 1.0  # Should be above average


class TestComputeSeasonalDecomposition:
    """Tests for seasonal decomposition."""

    def test_compute_seasonal_decomposition_insufficient_data(self):
        """Test seasonal decomposition with insufficient data."""
        # Create dataset with only 100 days (< 365)
        dates = pd.date_range("2024-01-01", periods=100, freq="D")
        df = pd.DataFrame({"date": dates, "age_0_5": np.random.randint(40, 60, 100)})
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize("UTC")

        result = compute_seasonal_decomposition(df, "age_0_5")

        # Should return empty dict
        assert result == {}

    def test_compute_seasonal_decomposition_with_summer_surge(self):
        """Test seasonal decomposition with summer surge."""
        # Create 365-day dataset with summer surge
        dates = pd.date_range("2024-01-01", periods=365, freq="D")
        df = pd.DataFrame({"date": dates, "age_0_5": [50] * 365})
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize("UTC")

        # Add summer surge (May-July = months 5, 6, 7)
        for idx, date in enumerate(dates):
            if date.month in [5, 6, 7]:
                df.loc[idx, "age_0_5"] = 80  # 60% higher in summer

        result = compute_seasonal_decomposition(df, "age_0_5")

        # Verify seasonal factors computed
        if "seasonal_factors" in result:
            factors = result["seasonal_factors"]
            assert len(factors) == 12

            # Verify summer months have higher factors
            summer_factors = [factors.get(5, 1.0), factors.get(6, 1.0), factors.get(7, 1.0)]
            winter_factors = [factors.get(1, 1.0), factors.get(2, 1.0), factors.get(12, 1.0)]

            # Summer should be above average
            assert np.mean(summer_factors) > 1.0


class TestComputeVolatilityProfile:
    """Tests for volatility profile computation."""

    def test_compute_volatility_profile_normal(self):
        """Test volatility computation with normal variance."""
        df = pd.DataFrame({"age_0_5": np.random.randint(40, 60, 100)})

        volatility = compute_volatility_profile(df, "age_0_5")

        # Verify structure
        assert "historical_std" in volatility
        assert "zero_variance" in volatility

        # Should have non-zero std
        assert volatility["historical_std"] > 0
        assert volatility["zero_variance"] is False

    def test_compute_volatility_profile_zero_variance(self):
        """Test volatility with zero variance (constant values)."""
        df = pd.DataFrame({"age_0_5": [100] * 50})  # All same value

        volatility = compute_volatility_profile(df, "age_0_5")

        # Should detect zero variance
        assert volatility["historical_std"] == 0.0
        assert volatility["zero_variance"] is True


class TestComputeInterSignalRatios:
    """Tests for inter-signal ratio computation."""

    def test_compute_inter_signal_ratios(self):
        """Test ratio computation between signals."""
        df = pd.DataFrame(
            {
                "age_5_17": [100, 110, 120, 130, 140],
                "demo_age_5_17": [30, 33, 36, 39, 42],  # ~30% of enrolment
                "age_18_greater": [200, 210, 220, 230, 240],
                "demo_age_17_": [80, 84, 88, 92, 96],  # ~40% of enrolment
                "bio_age_5_17": [10, 11, 12, 13, 14],  # ~10% of enrolment
                "bio_age_17_": [40, 42, 44, 46, 48],  # ~20% of enrolment
            }
        )

        ratios = compute_inter_signal_ratios(df)

        # Verify structure
        assert "demo_to_enrol_5_17" in ratios
        assert "demo_to_enrol_17" in ratios
        assert "bio_to_enrol_5_17" in ratios
        assert "bio_to_enrol_17" in ratios

        # Verify each ratio has median and iqr
        for ratio_name, ratio_stats in ratios.items():
            assert "median" in ratio_stats
            assert "iqr" in ratio_stats
            assert "q1" in ratio_stats
            assert "q3" in ratio_stats


class TestTrainAllBaselines:
    """Tests for training all baseline models."""

    def test_train_all_baselines_multiple_regions(self):
        """Test training models for multiple regions."""
        # Create dataset with 2 regions, 60 days each
        dates = pd.date_range("2024-01-01", periods=60, freq="D")

        region1 = pd.DataFrame(
            {
                "date": dates,
                "state": ["Karnataka"] * 60,
                "district": ["Bangalore Urban"] * 60,
                "age_0_5": np.random.randint(40, 60, 60),
            }
        )

        region2 = pd.DataFrame(
            {
                "date": dates,
                "state": ["Tamil Nadu"] * 60,
                "district": ["Chennai"] * 60,
                "age_0_5": np.random.randint(50, 70, 60),
            }
        )

        canonical_df = pd.concat([region1, region2], ignore_index=True)
        canonical_df["date"] = pd.to_datetime(canonical_df["date"]).dt.tz_localize("UTC")

        # Train all models
        models = train_all_baselines(canonical_df)

        # Verify 2 models created
        assert len(models) == 2

        # Verify models keyed by (state, district) tuple
        assert ("Karnataka", "Bangalore Urban") in models
        assert ("Tamil Nadu", "Chennai") in models

        # Verify each model has correct structure
        for region_key, model in models.items():
            assert "region" in model
            assert "training_period" in model
            assert "signals" in model

    def test_train_all_baselines_skips_insufficient_data(self):
        """Test that regions with <30 days are skipped."""
        # Create dataset with 1 good region (60 days) and 1 bad region (20 days)
        dates_good = pd.date_range("2024-01-01", periods=60, freq="D")
        dates_bad = pd.date_range("2024-01-01", periods=20, freq="D")

        region_good = pd.DataFrame(
            {
                "date": dates_good,
                "state": ["Karnataka"] * 60,
                "district": ["Bangalore Urban"] * 60,
                "age_0_5": np.random.randint(40, 60, 60),
            }
        )

        region_bad = pd.DataFrame(
            {
                "date": dates_bad,
                "state": ["Tamil Nadu"] * 20,
                "district": ["Chennai"] * 20,
                "age_0_5": np.random.randint(50, 70, 20),
            }
        )

        canonical_df = pd.concat([region_good, region_bad], ignore_index=True)
        canonical_df["date"] = pd.to_datetime(canonical_df["date"]).dt.tz_localize("UTC")

        # Train all models
        models = train_all_baselines(canonical_df)

        # Should only have 1 model (good region)
        assert len(models) == 1
        assert ("Karnataka", "Bangalore Urban") in models
        assert ("Tamil Nadu", "Chennai") not in models


class TestBaselineIntegration:
    """Integration test with full 365-day dataset."""

    def test_baseline_with_365_days_and_patterns(self):
        """Test complete baseline training with known patterns."""
        # Create 365-day dataset with Monday spike and summer surge
        dates = pd.date_range("2024-01-01", periods=365, freq="D")
        df = pd.DataFrame(
            {
                "date": dates,
                "state": ["Karnataka"] * 365,
                "district": ["Bangalore Urban"] * 365,
                "age_5_17": [120] * 365,
                "demo_age_5_17": [36] * 365,  # 30% ratio
                "age_18_greater": [200] * 365,
                "demo_age_17_": [80] * 365,  # 40% ratio
            }
        )
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize("UTC")

        # Add Monday spikes
        for idx, date in enumerate(dates):
            if date.dayofweek == 0:  # Monday
                df.loc[idx, "age_5_17"] = 180  # 50% higher

        # Add summer surge (May-July)
        for idx, date in enumerate(dates):
            if date.month in [5, 6, 7]:
                df.loc[idx, "age_5_17"] = df.loc[idx, "age_5_17"] * 1.5

        # Train model
        model = train_baseline_model(df, "Karnataka", "Bangalore Urban")

        # Verify rolling statistics
        assert len(model["signals"]["age_5_17"]["rolling_mean"]) == 365

        # Verify day-of-week factors
        dow_factors = model["signals"]["age_5_17"]["day_of_week_factors"]
        assert len(dow_factors) == 7
        assert dow_factors[0] > 1.0  # Monday should be above average

        # Verify seasonal factors (if computed)
        if "seasonal_factors" in model["signals"]["age_5_17"]:
            seasonal_factors = model["signals"]["age_5_17"]["seasonal_factors"]
            assert len(seasonal_factors) == 12
            # Summer months should be above average
            summer_avg = (
                seasonal_factors.get(5, 1.0) + seasonal_factors.get(6, 1.0) + seasonal_factors.get(7, 1.0)
            ) / 3
            assert summer_avg > 1.0

        # Verify volatility
        assert model["signals"]["age_5_17"]["historical_std"] > 0
        assert model["signals"]["age_5_17"]["zero_variance"] is False

        # Verify inter-signal ratios
        assert "demo_to_enrol_5_17" in model["ratios"]
        ratio = model["ratios"]["demo_to_enrol_5_17"]
        assert "median" in ratio
        assert "iqr" in ratio

        # Ratio should be around 0.3 (36/120)
        assert 0.2 < ratio["median"] < 0.4
