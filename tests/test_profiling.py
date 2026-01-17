"""Integration Tests for Data Profiling

Tests the profiling pipeline on canonical datasets with known properties.
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import json

from asie.profiler import (
    profile_schema,
    profile_date_ranges,
    profile_cardinality,
    profile_distributions,
    profile_cross_dataset_alignment,
    generate_profiling_report,
)


class TestProfileSchema:
    """Tests for schema profiling."""

    def test_profile_schema_basic(self):
        """Test basic schema profiling."""
        df = pd.DataFrame(
            {
                "date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]).tz_localize("UTC"),
                "state": ["Karnataka", "Karnataka", "Tamil Nadu"],
                "district": ["Bangalore Urban", "Bangalore Urban", "Chennai"],
                "age_0_5": [45, 50, 55],
                "age_5_17": [120, 130, 140],
            }
        )

        profile = profile_schema(df)

        # Verify structure
        assert "columns" in profile
        assert "dtypes" in profile
        assert "mixed_types" in profile
        assert "null_percentages" in profile

        # Verify columns
        assert len(profile["columns"]) == 5
        assert "date" in profile["columns"]
        assert "state" in profile["columns"]

        # Verify no null values
        for col in profile["columns"]:
            assert profile["null_percentages"][col] == 0.0

    def test_profile_schema_with_nulls(self):
        """Test schema profiling with null values."""
        df = pd.DataFrame(
            {
                "date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]).tz_localize("UTC"),
                "state": ["Karnataka", None, "Tamil Nadu"],
                "age_0_5": [45, 50, None],
            }
        )

        profile = profile_schema(df)

        # Check null percentages
        assert profile["null_percentages"]["state"] > 0.0  # 1/3 = 33.3%
        assert profile["null_percentages"]["age_0_5"] > 0.0  # 1/3 = 33.3%
        assert profile["null_percentages"]["date"] == 0.0


class TestProfileDateRanges:
    """Tests for date range profiling."""

    def test_profile_date_ranges_basic(self):
        """Test basic date range profiling."""
        df = pd.DataFrame(
            {
                "date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-05"]).tz_localize("UTC"),
                "state": ["Karnataka", "Karnataka", "Karnataka"],
                "district": ["Bangalore Urban", "Bangalore Urban", "Bangalore Urban"],
            }
        )

        profile = profile_date_ranges(df)

        # Verify structure
        assert "overall" in profile
        assert "per_region" in profile
        assert "gaps" in profile

        # Verify overall range
        assert profile["overall"]["min"] == "2024-01-01T00:00:00+00:00"
        assert profile["overall"]["max"] == "2024-01-05T00:00:00+00:00"
        assert profile["overall"]["days"] == 5

        # Verify gaps (2024-01-03 and 2024-01-04 missing)
        assert len(profile["gaps"]) == 2

    def test_profile_date_ranges_per_region(self):
        """Test per-region date range profiling."""
        df = pd.DataFrame(
            {
                "date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"]).tz_localize("UTC"),
                "state": ["Karnataka", "Karnataka", "Tamil Nadu", "Tamil Nadu"],
                "district": ["Bangalore Urban", "Bangalore Urban", "Chennai", "Chennai"],
            }
        )

        profile = profile_date_ranges(df)

        # Verify per-region data
        assert len(profile["per_region"]) == 2

        # Find Karnataka region
        karnataka = next((r for r in profile["per_region"] if "Karnataka" in r["region"]), None)
        assert karnataka is not None
        assert karnataka["days"] == 2


class TestProfileCardinality:
    """Tests for cardinality profiling."""

    def test_profile_cardinality_basic(self):
        """Test basic cardinality profiling."""
        df = pd.DataFrame(
            {
                "date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]).tz_localize("UTC"),
                "state": ["Karnataka", "Karnataka", "Tamil Nadu"],
                "district": ["Bangalore Urban", "Mysore", "Chennai"],
            }
        )

        profile = profile_cardinality(df)

        # Verify counts
        assert profile["unique_states"] == 2
        assert profile["unique_districts"] == 3
        assert profile["duplicate_records"] == 0

    def test_profile_cardinality_with_duplicates(self):
        """Test cardinality profiling with duplicate records."""
        df = pd.DataFrame(
            {
                "date": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-02"]).tz_localize("UTC"),
                "state": ["Karnataka", "Karnataka", "Tamil Nadu"],
                "district": ["Bangalore Urban", "Bangalore Urban", "Chennai"],
            }
        )

        profile = profile_cardinality(df)

        # Verify duplicate detection
        assert profile["duplicate_records"] == 1


class TestProfileDistributions:
    """Tests for distribution profiling."""

    def test_profile_distributions_basic(self):
        """Test basic distribution profiling."""
        df = pd.DataFrame(
            {
                "date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]).tz_localize("UTC"),
                "state": ["Karnataka", "Karnataka", "Tamil Nadu"],
                "district": ["Bangalore Urban", "Mysore", "Chennai"],
                "age_0_5": [45, 50, 55],
                "age_5_17": [120, 130, 140],
            }
        )

        profile = profile_distributions(df, save_visualizations=False)

        # Verify structure
        assert "age_0_5" in profile
        assert "age_5_17" in profile

        # Verify statistics
        assert profile["age_0_5"]["mean"] == 50.0
        assert profile["age_0_5"]["min"] == 45.0
        assert profile["age_0_5"]["max"] == 55.0
        assert not profile["age_0_5"]["zero_variance"]

    def test_profile_distributions_zero_variance(self):
        """Test detection of zero-variance signals."""
        df = pd.DataFrame(
            {
                "date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]).tz_localize("UTC"),
                "state": ["Karnataka", "Karnataka", "Tamil Nadu"],
                "district": ["Bangalore Urban", "Mysore", "Chennai"],
                "age_0_5": [100, 100, 100],  # All same value
            }
        )

        profile = profile_distributions(df, save_visualizations=False)

        # Verify zero-variance detection
        assert profile["age_0_5"]["zero_variance"]
        assert profile["age_0_5"]["std"] == 0.0


class TestProfileCrossDatasetAlignment:
    """Tests for cross-dataset alignment profiling."""

    def test_profile_cross_dataset_alignment_basic(self):
        """Test basic cross-dataset alignment."""
        enrolment = pd.DataFrame(
            {"state": ["Karnataka", "Karnataka", "Tamil Nadu"], "district": ["Bangalore Urban", "Mysore", "Chennai"]}
        )

        demographic = pd.DataFrame({"state": ["Karnataka", "Tamil Nadu"], "district": ["Bangalore Urban", "Chennai"]})

        biometric = pd.DataFrame({"state": ["Karnataka", "Maharashtra"], "district": ["Bangalore Urban", "Mumbai"]})

        profile = profile_cross_dataset_alignment(enrolment, demographic, biometric)

        # Verify structure
        assert "missing_in_demographic" in profile
        assert "missing_in_biometric" in profile
        assert "missing_in_enrolment" in profile

        # Verify missing regions
        assert "Karnataka/Mysore" in profile["missing_in_demographic"]
        assert "Tamil Nadu/Chennai" in profile["missing_in_biometric"]
        assert "Maharashtra/Mumbai" in profile["missing_in_enrolment"]


class TestGenerateProfilingReport:
    """Tests for comprehensive profiling report generation."""

    def test_generate_profiling_report_basic(self):
        """Test basic profiling report generation."""
        canonical = pd.DataFrame(
            {
                "date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-05"]).tz_localize("UTC"),
                "state": ["Karnataka", "Karnataka", "Tamil Nadu"],
                "district": ["Bangalore Urban", "Mysore", "Chennai"],
                "age_0_5": [45, 50, 55],
                "age_5_17": [120, 130, 140],
            }
        )

        report = generate_profiling_report(canonical, save_to_file=False)

        # Verify report structure
        assert "profiling_timestamp" in report
        assert "dataset_type" in report
        assert "record_count" in report
        assert "schema" in report
        assert "date_range" in report
        assert "cardinality" in report
        assert "distributions" in report
        assert "warnings" in report

        # Verify record count
        assert report["record_count"] == 3

        # Verify schema section
        assert len(report["schema"]["columns"]) == 5

        # Verify date range section
        assert report["date_range"]["overall"]["days"] == 5
        assert len(report["date_range"]["gaps"]) == 2  # 2024-01-03 and 2024-01-04

    def test_generate_profiling_report_with_warnings(self):
        """Test profiling report with warnings."""
        # Create dataset with known issues
        canonical = pd.DataFrame(
            {
                "date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"]).tz_localize("UTC"),
                "state": ["Karnataka", "Karnataka", None, "Tamil Nadu"],  # High nulls
                "district": ["Bangalore Urban", "Mysore", "Bangalore Urban", "Chennai"],
                "age_0_5": [100, 100, 100, 100],  # Zero variance
                "age_5_17": [120, 130, 140, None],  # Some nulls
            }
        )

        report = generate_profiling_report(canonical, save_to_file=False)

        # Verify warnings generated
        assert len(report["warnings"]) > 0

        # Check for specific warnings
        warning_text = " ".join(report["warnings"])
        assert "Zero-variance" in warning_text or "age_0_5" in warning_text

    def test_generate_profiling_report_with_cross_dataset(self):
        """Test profiling report with cross-dataset alignment."""
        canonical = pd.DataFrame(
            {
                "date": pd.to_datetime(["2024-01-01", "2024-01-02"]).tz_localize("UTC"),
                "state": ["Karnataka", "Tamil Nadu"],
                "district": ["Bangalore Urban", "Chennai"],
                "age_0_5": [45, 55],
                "demo_age_5_17": [34, 38],
                "bio_age_5_17": [12, 15],
            }
        )

        enrolment = pd.DataFrame(
            {"state": ["Karnataka", "Karnataka", "Tamil Nadu"], "district": ["Bangalore Urban", "Mysore", "Chennai"]}
        )

        demographic = pd.DataFrame({"state": ["Karnataka", "Tamil Nadu"], "district": ["Bangalore Urban", "Chennai"]})

        biometric = pd.DataFrame({"state": ["Karnataka", "Tamil Nadu"], "district": ["Bangalore Urban", "Chennai"]})

        report = generate_profiling_report(
            canonical, enrolment_df=enrolment, demographic_df=demographic, biometric_df=biometric, save_to_file=False
        )

        # Verify cross-dataset alignment included
        assert "cross_dataset_alignment" in report

        # Verify missing regions detected
        assert "Karnataka/Mysore" in report["cross_dataset_alignment"]["missing_in_demographic"]


class TestProfilingIntegration:
    """Integration tests using fixture data."""

    def test_profiling_with_fixtures(self):
        """Test profiling pipeline with realistic fixture data."""
        # Create fixture-like data with known properties:
        # - 100 rows
        # - 2 states, 5 districts
        # - 1 missing date (gap)
        # - 1 zero-variance column

        dates = pd.date_range("2024-01-01", periods=20, freq="D")
        dates_list = [d for d in dates if d != pd.Timestamp("2024-01-15")]  # Remove one date for gap

        # Repeat 5 districts across dates (missing one date = 19 * 5 = 95 rows, add 5 more = 100)
        districts = ["Bangalore Urban", "Mysore", "Chennai", "Coimbatore", "Mumbai"]

        data = []
        for date in dates_list:
            for district in districts:
                state = (
                    "Karnataka"
                    if district in ["Bangalore Urban", "Mysore"]
                    else "Tamil Nadu" if district in ["Chennai", "Coimbatore"] else "Maharashtra"
                )
                data.append(
                    {
                        "date": date,
                        "state": state,
                        "district": district,
                        "age_0_5": np.random.randint(40, 60),
                        "age_5_17": np.random.randint(110, 150),
                        "zero_var_col": 100,  # Zero variance
                    }
                )

        canonical = pd.DataFrame(data)
        canonical["date"] = pd.to_datetime(canonical["date"]).dt.tz_localize("UTC")

        # Generate report
        report = generate_profiling_report(canonical, save_to_file=False)

        # Verify expected properties
        assert report["record_count"] == 95  # 19 dates * 5 districts
        assert report["cardinality"]["unique_states"] == 3  # Karnataka, Tamil Nadu, Maharashtra
        assert report["cardinality"]["unique_districts"] == 5

        # Verify temporal gap detected
        assert len(report["date_range"]["gaps"]) == 1

        # Verify zero-variance column detected
        assert report["distributions"]["zero_var_col"]["zero_variance"]

        # Verify warnings include zero-variance detection
        warning_text = " ".join(report["warnings"])
        assert "zero_var_col" in warning_text or "Zero-variance" in warning_text
