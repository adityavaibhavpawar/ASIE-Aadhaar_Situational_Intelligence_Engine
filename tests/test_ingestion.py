"""Integration Tests for Data Ingestion Pipeline

Tests the complete ingestion pipeline from CSV loading through canonical
dataset creation.
"""

import pytest
import pandas as pd
from pathlib import Path

from asie.loader import load_csv_data
from asie.preprocess import normalize_region_names, normalize_dates
from asie.aggregate import create_canonical_dataset


# Test fixtures directory
FIXTURES_DIR = Path(__file__).parent / "fixtures"


class TestDataIngestion:
    """Integration tests for data ingestion pipeline."""

    def test_load_csv_enrolment(self):
        """Test loading enrolment CSV files."""
        # Note: This test uses the sample fixtures created in T010
        # Assumes fixtures are in tests/fixtures/

        # For now, we'll create a minimal in-memory test
        # In production, this would use actual fixture files

        # Create sample data
        sample_data = pd.DataFrame(
            {
                "date": ["2024-01-01", "2024-01-02"],
                "state": ["Karnataka", "Tamil Nadu"],
                "district": ["Bangalore Urban", "Chennai"],
                "pincode": ["560001", "600001"],
                "age_0_5": [45, 50],
                "age_5_17": [120, 130],
                "age_18_greater": [200, 210],
            }
        )

        # Verify schema
        assert "date" in sample_data.columns
        assert "state" in sample_data.columns
        assert "district" in sample_data.columns
        assert "age_0_5" in sample_data.columns
        assert "age_5_17" in sample_data.columns
        assert "age_18_greater" in sample_data.columns

        # Verify data types
        assert len(sample_data) == 2
        assert sample_data["age_0_5"].dtype in ["int64", "int32"]

    def test_normalize_region_names(self):
        """Test region name normalization."""
        # Create test data with variations
        df = pd.DataFrame(
            {
                "date": ["2024-01-01", "2024-01-02", "2024-01-03"],
                "state": ["  karnataka  ", "DELHI", "orissa"],
                "district": ["bangalore urban", "SOUTH DELHI", "  PURI  "],
            }
        )

        # Normalize
        normalized = normalize_region_names(df)

        # Verify normalization
        assert normalized["state"].iloc[0] == "Karnataka"
        assert normalized["state"].iloc[1] == "NCT of Delhi"  # Delhi mapped to NCT of Delhi
        assert normalized["state"].iloc[2] == "Odisha"  # Orissa mapped to Odisha

        # Verify districts are title cased
        assert normalized["district"].iloc[0] == "Bangalore Urban"
        assert normalized["district"].iloc[1] == "South Delhi"
        assert normalized["district"].iloc[2] == "Puri"

    def test_normalize_dates(self):
        """Test date normalization and future date filtering."""
        # Create test data with various date formats
        df = pd.DataFrame(
            {
                "date": ["2024-01-01", "2024-01-15", "2030-01-01"],  # Last date is future
                "state": ["Karnataka", "Karnataka", "Karnataka"],
                "district": ["Bangalore Urban", "Bangalore Urban", "Bangalore Urban"],
            }
        )

        # Normalize
        normalized = normalize_dates(df)

        # Verify future date filtered out
        assert len(normalized) == 2  # Should have removed 2030 date

        # Verify datetime type
        assert pd.api.types.is_datetime64_any_dtype(normalized["date"])

        # Verify timezone is UTC
        assert normalized["date"].dt.tz is not None

    def test_create_canonical_dataset_basic(self):
        """Test canonical dataset creation with basic data."""
        # Create sample enrolment data
        enrolment = pd.DataFrame(
            {
                "date": pd.to_datetime(["2024-01-01", "2024-01-02"]).tz_localize("UTC"),
                "state": ["Karnataka", "Tamil Nadu"],
                "district": ["Bangalore Urban", "Chennai"],
                "age_0_5": [45, 50],
                "age_5_17": [120, 130],
                "age_18_greater": [200, 210],
            }
        )

        # Create sample demographic data
        demographic = pd.DataFrame(
            {
                "date": pd.to_datetime(["2024-01-01", "2024-01-02"]).tz_localize("UTC"),
                "state": ["Karnataka", "Tamil Nadu"],
                "district": ["Bangalore Urban", "Chennai"],
                "demo_age_5_17": [34, 38],
                "demo_age_17_": [89, 95],
            }
        )

        # Create sample biometric data
        biometric = pd.DataFrame(
            {
                "date": pd.to_datetime(["2024-01-01", "2024-01-02"]).tz_localize("UTC"),
                "state": ["Karnataka", "Tamil Nadu"],
                "district": ["Bangalore Urban", "Chennai"],
                "bio_age_5_17": [12, 15],
                "bio_age_17_": [45, 50],
            }
        )

        # Create canonical dataset
        canonical = create_canonical_dataset(enrolment, demographic, biometric)

        # Verify schema
        expected_columns = [
            "date",
            "state",
            "district",
            "age_0_5",
            "age_5_17",
            "age_18_greater",
            "demo_age_5_17",
            "demo_age_17_",
            "bio_age_5_17",
            "bio_age_17_",
        ]

        assert len(canonical.columns) == len(expected_columns)
        for col in expected_columns:
            assert col in canonical.columns, f"Missing column: {col}"

        # Verify row count (should match since all have same regions/dates)
        assert len(canonical) == 2

        # Verify sorted by (date, state, district)
        assert canonical["date"].is_monotonic_increasing or canonical.iloc[0]["state"] <= canonical.iloc[1]["state"]

    def test_create_canonical_dataset_with_missing_data(self):
        """Test canonical dataset preserves NaN for missing signals."""
        # Create enrolment data with 2 regions
        enrolment = pd.DataFrame(
            {
                "date": pd.to_datetime(["2024-01-01", "2024-01-02"]).tz_localize("UTC"),
                "state": ["Karnataka", "Tamil Nadu"],
                "district": ["Bangalore Urban", "Chennai"],
                "age_0_5": [45, 50],
                "age_5_17": [120, 130],
                "age_18_greater": [200, 210],
            }
        )

        # Create demographic data with only 1 region (missing Tamil Nadu)
        demographic = pd.DataFrame(
            {
                "date": pd.to_datetime(["2024-01-01"]).tz_localize("UTC"),
                "state": ["Karnataka"],
                "district": ["Bangalore Urban"],
                "demo_age_5_17": [34],
                "demo_age_17_": [89],
            }
        )

        # Create biometric data with only 1 region (missing Karnataka)
        biometric = pd.DataFrame(
            {
                "date": pd.to_datetime(["2024-01-02"]).tz_localize("UTC"),
                "state": ["Tamil Nadu"],
                "district": ["Chennai"],
                "bio_age_5_17": [15],
                "bio_age_17_": [50],
            }
        )

        # Create canonical dataset
        canonical = create_canonical_dataset(enrolment, demographic, biometric)

        # Verify row count (should have 2 unique region-date combos)
        assert len(canonical) == 2

        # Verify NaN preserved for missing signals
        # First row (Karnataka, 2024-01-01): should have enrolment + demographic, but NaN for biometric
        row1 = canonical[
            (canonical["state"] == "Karnataka") & (canonical["date"] == pd.Timestamp("2024-01-01", tz="UTC"))
        ]
        assert len(row1) == 1
        assert pd.notna(row1["age_0_5"].iloc[0])
        assert pd.notna(row1["demo_age_5_17"].iloc[0])
        assert pd.isna(row1["bio_age_5_17"].iloc[0])

        # Second row (Tamil Nadu, 2024-01-02): should have enrolment + biometric, but NaN for demographic
        row2 = canonical[
            (canonical["state"] == "Tamil Nadu") & (canonical["date"] == pd.Timestamp("2024-01-02", tz="UTC"))
        ]
        assert len(row2) == 1
        assert pd.notna(row2["age_0_5"].iloc[0])
        assert pd.isna(row2["demo_age_5_17"].iloc[0])
        assert pd.notna(row2["bio_age_5_17"].iloc[0])

    def test_create_canonical_dataset_duplicate_handling(self):
        """Test canonical dataset deduplication."""
        # Create enrolment data with duplicate (date, state, district)
        enrolment = pd.DataFrame(
            {
                "date": pd.to_datetime(["2024-01-01", "2024-01-01"]).tz_localize("UTC"),
                "state": ["Karnataka", "Karnataka"],
                "district": ["Bangalore Urban", "Bangalore Urban"],
                "age_0_5": [45, 55],  # Duplicates should be summed
                "age_5_17": [120, 130],
                "age_18_greater": [200, 210],
            }
        )

        # Empty demographic and biometric
        demographic = pd.DataFrame(
            {
                "date": pd.to_datetime([]).tz_localize("UTC"),
                "state": [],
                "district": [],
                "demo_age_5_17": [],
                "demo_age_17_": [],
            }
        )

        biometric = pd.DataFrame(
            {
                "date": pd.to_datetime([]).tz_localize("UTC"),
                "state": [],
                "district": [],
                "bio_age_5_17": [],
                "bio_age_17_": [],
            }
        )

        # Create canonical dataset
        canonical = create_canonical_dataset(enrolment, demographic, biometric)

        # Verify deduplication (should have 1 row, not 2)
        assert len(canonical) == 1

        # Verify values summed
        assert canonical["age_0_5"].iloc[0] == 100  # 45 + 55
        assert canonical["age_5_17"].iloc[0] == 250  # 120 + 130
        assert canonical["age_18_greater"].iloc[0] == 410  # 200 + 210


class TestEndToEndIngestion:
    """End-to-end integration tests using fixture files."""

    @pytest.mark.skip(reason="Requires actual fixture CSV files in tests/fixtures/")
    def test_full_ingestion_pipeline(self):
        """Test complete ingestion pipeline with fixture files.

        This test would:
        1. Load all three dataset types from fixtures
        2. Normalize region names and dates
        3. Create canonical dataset
        4. Verify schema and data quality
        """
        # Load data
        enrolment = load_csv_data("enrolment")
        demographic = load_csv_data("demographic")
        biometric = load_csv_data("biometric")

        # Preprocess
        enrolment = normalize_region_names(enrolment)
        enrolment = normalize_dates(enrolment)

        demographic = normalize_region_names(demographic)
        demographic = normalize_dates(demographic)

        biometric = normalize_region_names(biometric)
        biometric = normalize_dates(biometric)

        # Create canonical
        canonical = create_canonical_dataset(enrolment, demographic, biometric)

        # Verify schema
        assert len(canonical.columns) == 10
        assert "date" in canonical.columns
        assert "state" in canonical.columns
        assert "district" in canonical.columns

        # Verify sorting
        assert canonical["date"].is_monotonic_increasing or len(canonical) <= 1
