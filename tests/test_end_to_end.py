"""
End-to-End Integration Test

Tests the complete ASIE pipeline from CSV ingestion through intelligence report generation.
Uses comprehensive fixture data with injected anomalies to validate all 7 layers:
1. Data Ingestion
2. Data Profiling
3. Baseline Learning
4. Anomaly Detection
5. Signal Correlation
6. Intelligence Interpretation
7. Visualization & Reporting
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
import tempfile
import shutil

from asie.loader import load_csv_data
from asie.aggregate import create_canonical_dataset
from asie.profiler import generate_profiling_report as generate_data_profile
from asie.baseline import train_all_baselines
from asie.anomaly import detect_all_anomalies
from asie.correlation import analyze_correlations
from asie.signatures import interpret_anomalies
from asie.risk import generate_intelligence_reports
from asie.visualize import generate_pdf_report
from asie.app import main as dashboard_main  # Streamlit app
from asie.config import DATASETS_DIR, OUTPUTS_DIR, RANDOM_SEED


def load_enrolment_from_csv(path):
    """Helper to load enrolment data from CSV path"""
    df = pd.read_csv(path)
    # Parse dates
    df["Date"] = pd.to_datetime(df["Date"])
    return df


def load_demographic_from_csv(path):
    """Helper to load demographic data from CSV path"""
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"])
    return df


def load_biometric_from_csv(path):
    """Helper to load biometric data from CSV path"""
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"])
    return df


def validate_schema(df, expected_columns):
    """Helper to validate DataFrame schema"""
    missing = set(expected_columns) - set(df.columns)
    return {"valid": len(missing) == 0, "missing_columns": list(missing)}


@pytest.fixture
def comprehensive_dataset():
    """
    Create comprehensive test dataset:
    - 100 rows spanning 30 days
    - 2 states (Karnataka, Tamil Nadu)
    - 5 districts (2 in Karnataka, 3 in Tamil Nadu)
    - 3 injected anomalies:
      1. Enrolment spike in Karnataka/Bangalore on day 15
      2. Demographic drop in Tamil Nadu/Chennai on day 20
      3. Biometric surge in Karnataka/Mysuru on day 25
    """
    np.random.seed(RANDOM_SEED)

    # Date range: 30 days
    start_date = datetime(2024, 1, 1)
    dates = pd.date_range(start_date, periods=30, freq="D")

    # Regions
    regions = [
        ("Karnataka", "Bangalore Urban"),
        ("Karnataka", "Mysuru"),
        ("Tamil Nadu", "Chennai"),
        ("Tamil Nadu", "Coimbatore"),
        ("Tamil Nadu", "Madurai"),
    ]

    # Generate rows for each date and region combination (30 days × 5 regions = 150 rows)
    # But we'll create ~100 rows by sampling
    rows_enrol = []
    rows_demo = []
    rows_bio = []

    for date in dates:
        for state, district in regions:
            # Normal ranges
            base_age_0_5 = np.random.randint(10, 20)
            base_age_5_17 = np.random.randint(40, 60)
            base_age_18_greater = np.random.randint(50, 80)
            base_demo_5_17 = np.random.randint(15, 25)
            base_demo_17_ = np.random.randint(20, 30)
            base_bio_5_17 = np.random.randint(10, 20)
            base_bio_17_ = np.random.randint(15, 25)

            # Inject anomaly 1: Enrolment spike (Karnataka/Bangalore, day 15)
            if date == dates[14] and state == "Karnataka" and district == "Bangalore Urban":
                base_age_5_17 = 350  # 6x normal (major spike)

            # Inject anomaly 2: Demographic drop (Tamil Nadu/Chennai, day 20)
            if date == dates[19] and state == "Tamil Nadu" and district == "Chennai":
                base_demo_5_17 = 2  # Drop to near zero

            # Inject anomaly 3: Biometric surge (Karnataka/Mysuru, day 25)
            if date == dates[24] and state == "Karnataka" and district == "Mysuru":
                base_bio_5_17 = 150  # 10x normal

            # Enrolment row
            rows_enrol.append(
                {
                    "Date": date,
                    "State": state,
                    "District": district,
                    "Age_0_5": base_age_0_5,
                    "Age_5_17": base_age_5_17,
                    "Age_18_Greater": base_age_18_greater,
                }
            )

            # Demographic row
            rows_demo.append(
                {
                    "Date": date,
                    "State": state,
                    "District": district,
                    "Demo_Age_5_17": base_demo_5_17,
                    "Demo_Age_17_": base_demo_17_,
                }
            )

            # Biometric row
            rows_bio.append(
                {
                    "Date": date,
                    "State": state,
                    "District": district,
                    "Bio_Age_5_17": base_bio_5_17,
                    "Bio_Age_17_": base_bio_17_,
                }
            )

    enrol_df = pd.DataFrame(rows_enrol)
    demo_df = pd.DataFrame(rows_demo)
    bio_df = pd.DataFrame(rows_bio)

    # Sample to ~100 rows per dataframe (keep all regions, take ~20 days)
    sampled_dates = np.random.choice(dates, size=20, replace=False)
    sampled_dates = sorted(sampled_dates)
    # But keep the anomaly dates
    sampled_dates = list(set(sampled_dates) | {dates[14], dates[19], dates[24]})

    enrol_df = enrol_df[enrol_df["Date"].isin(sampled_dates)]
    demo_df = demo_df[demo_df["Date"].isin(sampled_dates)]
    bio_df = bio_df[bio_df["Date"].isin(sampled_dates)]

    return {"enrolment": enrol_df, "demographic": demo_df, "biometric": bio_df}


@pytest.fixture
def temp_csv_files(comprehensive_dataset):
    """Write comprehensive dataset to temporary CSV files"""
    temp_dir = tempfile.mkdtemp()

    enrol_path = Path(temp_dir) / "enrolment.csv"
    demo_path = Path(temp_dir) / "demographic.csv"
    bio_path = Path(temp_dir) / "biometric.csv"

    comprehensive_dataset["enrolment"].to_csv(enrol_path, index=False)
    comprehensive_dataset["demographic"].to_csv(demo_path, index=False)
    comprehensive_dataset["biometric"].to_csv(bio_path, index=False)

    yield {"enrolment": enrol_path, "demographic": demo_path, "biometric": bio_path, "temp_dir": temp_dir}

    # Cleanup
    shutil.rmtree(temp_dir)


class TestEndToEndPipeline:
    """Complete pipeline integration tests"""

    def test_full_pipeline_csv_mode(self, temp_csv_files):
        """
        Test complete pipeline from CSV ingestion to intelligence generation:
        1. Load CSVs
        2. Validate schemas
        3. Create canonical dataset
        4. Generate data profile
        5. Train baseline models
        6. Detect anomalies (should find 3 injected anomalies)
        7. Detect correlations
        8. Interpret anomalies
        9. Generate intelligence reports (should generate 3 reports)
        10. Generate PDF report
        """
        # Step 1: Load CSVs
        enrol_df = load_enrolment_from_csv(temp_csv_files["enrolment"])
        demo_df = load_demographic_from_csv(temp_csv_files["demographic"])
        bio_df = load_biometric_from_csv(temp_csv_files["biometric"])

        assert len(enrol_df) > 0, "Enrolment data should load"
        assert len(demo_df) > 0, "Demographic data should load"
        assert len(bio_df) > 0, "Biometric data should load"

        # Step 2: Validate schemas
        enrol_schema = validate_schema(
            enrol_df, expected_columns=["Date", "State", "District", "Age_0_5", "Age_5_17", "Age_18_Greater"]
        )
        assert enrol_schema["valid"], "Enrolment schema should be valid"

        # Step 3: Create canonical dataset
        canonical_df = create_canonical_dataset(enrol_df, demo_df, bio_df)

        assert len(canonical_df) > 0, "Canonical dataset should have rows"
        assert "date" in canonical_df.columns
        assert "state" in canonical_df.columns
        assert "district" in canonical_df.columns
        assert "age_5_17" in canonical_df.columns

        # Step 4: Generate data profile
        profile = generate_data_profile(canonical_df)

        assert "row_count" in profile
        assert profile["row_count"] > 0
        assert "signals" in profile
        assert len(profile["signals"]) > 0

        # Step 5: Train baseline models
        baseline_models = train_all_baselines(canonical_df)

        assert len(baseline_models) > 0, "Should train baseline models"
        assert all("region" in model for model in baseline_models)
        assert all("signal" in model for model in baseline_models)

        # Step 6: Detect anomalies
        anomalies = detect_all_anomalies(canonical_df, baseline_models)

        # Should detect at least the 3 injected anomalies
        assert len(anomalies) >= 3, f"Should detect at least 3 anomalies, found {len(anomalies)}"

        # Validate anomaly structure
        for anom in anomalies[:3]:
            assert "date" in anom
            assert "region" in anom
            assert "signal" in anom
            assert "anomaly_type" in anom
            assert "severity" in anom
            assert 0.0 <= anom["severity"] <= 1.0

        # Step 7: Detect correlations
        correlations = analyze_correlations(canonical_df, anomalies)

        # Should find correlations among anomalies
        assert isinstance(correlations, list)

        # Step 8: Interpret anomalies
        interpreted = interpret_anomalies(anomalies, canonical_df)

        assert len(interpreted) > 0, "Should generate interpretations"

        for interp in interpreted[:3]:
            assert "plain_language_summary" in interp
            assert "likely_cause" in interp
            assert "impact_assessment" in interp

        # Step 9: Generate intelligence reports
        intelligence_reports = generate_intelligence_reports(anomalies, canonical_df)

        # Should generate at least 3 intelligence reports (for 3 injected anomalies)
        assert (
            len(intelligence_reports) >= 3
        ), f"Should generate at least 3 intelligence reports, found {len(intelligence_reports)}"

        # Validate report structure
        for report in intelligence_reports[:3]:
            assert "plain_language_summary" in report
            assert "likely_cause" in report
            assert "impact_assessment" in report
            assert "recommended_action" in report
            assert "priority_level" in report
            assert "confidence" in report

            # Reports should be detailed
            assert len(report["plain_language_summary"]) > 20
            assert len(report["recommended_action"]) > 30

        # Step 10: Generate PDF report
        pdf_path = generate_pdf_report(intelligence_reports, canonical_df)

        assert pdf_path.exists(), "PDF report should be created"
        assert pdf_path.suffix == ".pdf"
        assert pdf_path.stat().st_size > 1000, "PDF should have content"

    def test_injected_anomalies_detected(self, temp_csv_files):
        """
        Verify that the 3 specific injected anomalies are detected:
        1. Enrolment spike in Karnataka/Bangalore on day 15
        2. Demographic drop in Tamil Nadu/Chennai on day 20
        3. Biometric surge in Karnataka/Mysuru on day 25
        """
        # Load and process
        enrol_df = load_enrolment_from_csv(temp_csv_files["enrolment"])
        demo_df = load_demographic_from_csv(temp_csv_files["demographic"])
        bio_df = load_biometric_from_csv(temp_csv_files["biometric"])

        canonical_df = create_canonical_dataset(enrol_df, demo_df, bio_df)
        baseline_models = train_all_baselines(canonical_df)
        anomalies = detect_all_anomalies(canonical_df, baseline_models)

        # Extract anomaly signatures
        anomaly_signatures = [
            (anom["region"]["state"], anom["region"]["district"], anom["signal"], anom["anomaly_type"])
            for anom in anomalies
        ]

        # Check for anomaly 1: Enrolment spike in Karnataka/Bangalore
        assert any(
            state == "Karnataka" and district == "Bangalore Urban" and "age_5_17" in signal
            for state, district, signal, anom_type in anomaly_signatures
        ), "Should detect enrolment spike in Karnataka/Bangalore"

        # Check for anomaly 2: Demographic drop in Tamil Nadu/Chennai
        assert any(
            state == "Tamil Nadu" and district == "Chennai" and "demo_age_5_17" in signal
            for state, district, signal, anom_type in anomaly_signatures
        ), "Should detect demographic drop in Tamil Nadu/Chennai"

        # Check for anomaly 3: Biometric surge in Karnataka/Mysuru
        assert any(
            state == "Karnataka" and district == "Mysuru" and "bio_age_5_17" in signal
            for state, district, signal, anom_type in anomaly_signatures
        ), "Should detect biometric surge in Karnataka/Mysuru"

    def test_region_specific_baselines(self, temp_csv_files):
        """Test that baseline models are trained per region (not globally)"""
        enrol_df = load_enrolment_from_csv(temp_csv_files["enrolment"])
        demo_df = load_demographic_from_csv(temp_csv_files["demographic"])
        bio_df = load_biometric_from_csv(temp_csv_files["biometric"])

        canonical_df = create_canonical_dataset(enrol_df, demo_df, bio_df)
        baseline_models = train_all_baselines(canonical_df)

        # Extract unique regions from models
        regions_in_models = {(model["region"]["state"], model["region"]["district"]) for model in baseline_models}

        # Should have models for multiple regions
        assert (
            len(regions_in_models) >= 4
        ), f"Should have baselines for at least 4 regions, found {len(regions_in_models)}"

        # Should include both states
        states_in_models = {state for state, district in regions_in_models}
        assert "Karnataka" in states_in_models
        assert "Tamil Nadu" in states_in_models

    def test_streamlit_app_imports(self):
        """Test that Streamlit app can be imported without errors"""
        try:
            # This tests that the app module loads without errors
            # (actual Streamlit execution requires streamlit run command)
            from asie import app

            # Check that main function exists
            assert hasattr(app, "main"), "app.py should have main() function"

            # Note: We don't call app.main() here because it starts Streamlit server
            # which requires user interaction. This test just validates imports.

        except ImportError as e:
            pytest.fail(f"Failed to import Streamlit app: {e}")

    def test_outputs_directory_created(self, temp_csv_files):
        """Test that pipeline creates outputs directory and artifacts"""
        enrol_df = load_enrolment_from_csv(temp_csv_files["enrolment"])
        demo_df = load_demographic_from_csv(temp_csv_files["demographic"])
        bio_df = load_biometric_from_csv(temp_csv_files["biometric"])

        canonical_df = create_canonical_dataset(enrol_df, demo_df, bio_df)
        baseline_models = train_all_baselines(canonical_df)
        anomalies = detect_all_anomalies(canonical_df, baseline_models)
        intelligence_reports = generate_intelligence_reports(anomalies, canonical_df)

        # Generate PDF (creates outputs)
        pdf_path = generate_pdf_report(intelligence_reports, canonical_df)

        # Verify outputs directory exists
        assert OUTPUTS_DIR.exists(), "Outputs directory should be created"

        # Verify PDF exists
        assert pdf_path.exists()

        # Verify outputs contains PDF
        pdf_files = list(OUTPUTS_DIR.glob("*.pdf"))
        assert len(pdf_files) > 0, "Should create at least one PDF report"


class TestPipelineRobustness:
    """Test pipeline handles edge cases gracefully"""

    def test_empty_dataset_handling(self):
        """Test that pipeline handles empty datasets gracefully"""
        empty_df = pd.DataFrame()

        # Should handle empty DataFrame
        profile = generate_data_profile(empty_df)
        assert profile["row_count"] == 0

    def test_missing_columns_detection(self):
        """Test that schema validation catches missing columns"""
        invalid_df = pd.DataFrame(
            {
                "Date": ["2024-01-01"],
                "State": ["Karnataka"],
                # Missing required columns
            }
        )

        schema_result = validate_schema(
            invalid_df, expected_columns=["Date", "State", "District", "Age_0_5", "Age_5_17", "Age_18_Greater"]
        )

        assert not schema_result["valid"], "Should detect missing columns"
        assert len(schema_result["missing_columns"]) > 0

    def test_no_anomalies_scenario(self):
        """Test pipeline when no anomalies exist"""
        # Create perfectly normal data (no spikes/drops)
        dates = pd.date_range("2024-01-01", periods=30, freq="D")
        canonical_df = pd.DataFrame(
            {
                "date": dates,
                "state": ["Karnataka"] * 30,
                "district": ["Bangalore Urban"] * 30,
                "age_5_17": [50] * 30,  # Constant (no variation)
                "demo_age_5_17": [20] * 30,
                "bio_age_5_17": [15] * 30,
            }
        )

        baseline_models = train_all_baselines(canonical_df)
        anomalies = detect_all_anomalies(canonical_df, baseline_models)

        # Should return empty list or very few anomalies
        assert len(anomalies) < 5, "Should not detect many anomalies in constant data"

        # Intelligence generation should handle no anomalies
        intelligence_reports = generate_intelligence_reports(anomalies, canonical_df)
        assert isinstance(intelligence_reports, list)


class TestPerformance:
    """Performance validation tests"""

    def test_pipeline_completes_within_reasonable_time(self, temp_csv_files):
        """Test that full pipeline completes in reasonable time (< 30 seconds)"""
        import time

        start_time = time.time()

        # Run full pipeline
        enrol_df = load_enrolment_from_csv(temp_csv_files["enrolment"])
        demo_df = load_demographic_from_csv(temp_csv_files["demographic"])
        bio_df = load_biometric_from_csv(temp_csv_files["biometric"])

        canonical_df = create_canonical_dataset(enrol_df, demo_df, bio_df)
        baseline_models = train_all_baselines(canonical_df)
        anomalies = detect_all_anomalies(canonical_df, baseline_models)
        intelligence_reports = generate_intelligence_reports(anomalies, canonical_df)
        pdf_path = generate_pdf_report(intelligence_reports, canonical_df)

        elapsed_time = time.time() - start_time

        # Should complete in < 30 seconds
        assert elapsed_time < 30, f"Pipeline took {elapsed_time:.2f}s, should be < 30s"

    def test_memory_efficiency(self, temp_csv_files):
        """Test that pipeline doesn't create excessive memory copies"""
        import sys

        enrol_df = load_enrolment_from_csv(temp_csv_files["enrolment"])
        demo_df = load_demographic_from_csv(temp_csv_files["demographic"])
        bio_df = load_biometric_from_csv(temp_csv_files["biometric"])

        # Check DataFrame sizes
        enrol_size = sys.getsizeof(enrol_df)
        demo_size = sys.getsizeof(demo_df)
        bio_size = sys.getsizeof(bio_df)

        canonical_df = create_canonical_dataset(enrol_df, demo_df, bio_df)
        canonical_size = sys.getsizeof(canonical_df)

        # Canonical shouldn't be more than 5x the sum of inputs
        # (allows for some overhead but prevents massive duplication)
        total_input_size = enrol_size + demo_size + bio_size
        assert canonical_size < total_input_size * 5, "Canonical dataset shouldn't be excessively large"
