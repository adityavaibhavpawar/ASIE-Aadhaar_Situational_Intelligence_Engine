"""
Tests for Visualization Module

Tests visualize.py functions for time-series plots, heatmaps, histograms, and PDF reports.
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
import json
from PIL import Image

from asie.visualize import plot_timeseries, generate_heatmap, plot_distribution_histogram, generate_pdf_report
from asie.config import OUTPUTS_DIR, BASELINES_DIR


class TestPlotTimeseries:
    """Test time-series plotting"""

    def test_plot_timeseries_with_spike_anomaly(self):
        """Test time-series plot with spike anomaly marked"""
        # Create canonical dataset
        dates = pd.date_range("2024-01-01", periods=30, freq="D")
        canonical_df = pd.DataFrame(
            {
                "date": dates,
                "state": ["Karnataka"] * 30,
                "district": ["Bangalore Urban"] * 30,
                "age_5_17": [50] * 10 + [250] + [50] * 19,  # Spike on day 11
            }
        )

        # Create anomaly
        anomalies = [
            {
                "anomaly_id": "test1",
                "region": {"state": "Karnataka", "district": "Bangalore Urban"},
                "date": "2024-01-11",
                "signal": "age_5_17",
                "anomaly_type": "spike",
                "severity": 0.8,
                "magnitude": 5.0,
            }
        ]

        # Create baseline model
        BASELINES_DIR.mkdir(parents=True, exist_ok=True)
        baseline_file = BASELINES_DIR / "baseline_Karnataka_Bangalore Urban_age_5_17.json"
        with open(baseline_file, "w") as f:
            json.dump({"rolling_mean": 50.0, "rolling_std": 10.0}, f)

        # Generate plot
        output_path = plot_timeseries(
            canonical_df=canonical_df,
            state="Karnataka",
            district="Bangalore Urban",
            signal="age_5_17",
            anomalies=anomalies,
        )

        # Verify output
        assert output_path.exists()
        assert output_path.suffix == ".png"
        assert "timeseries" in output_path.name

        # Verify image dimensions
        with Image.open(output_path) as img:
            width, height = img.size
            assert width > 0
            assert height > 0

        # Cleanup
        output_path.unlink()
        baseline_file.unlink()

    def test_plot_timeseries_no_baseline(self):
        """Test time-series plot without baseline model"""
        dates = pd.date_range("2024-02-01", periods=10, freq="D")
        canonical_df = pd.DataFrame(
            {
                "date": dates,
                "state": ["Tamil Nadu"] * 10,
                "district": ["Chennai"] * 10,
                "age_18_greater": np.random.randint(40, 60, 10),
            }
        )

        output_path = plot_timeseries(
            canonical_df=canonical_df, state="Tamil Nadu", district="Chennai", signal="age_18_greater"
        )

        assert output_path.exists()
        assert output_path.suffix == ".png"

        # Cleanup
        output_path.unlink()

    def test_plot_timeseries_invalid_region_raises_error(self):
        """Test error raised for invalid region"""
        canonical_df = pd.DataFrame(
            {"date": ["2024-01-01"], "state": ["Karnataka"], "district": ["Bangalore Urban"], "age_5_17": [50]}
        )

        with pytest.raises(ValueError, match="No data found"):
            plot_timeseries(canonical_df=canonical_df, state="NonExistent", district="Invalid", signal="age_5_17")


class TestGenerateHeatmap:
    """Test heatmap generation"""

    def test_generate_heatmap_multiple_districts(self):
        """Test heatmap with multiple districts and dates"""
        anomalies = [
            {
                "anomaly_id": "h1",
                "region": {"state": "Maharashtra", "district": "Mumbai"},
                "date": "2024-03-01",
                "severity": 0.8,
            },
            {
                "anomaly_id": "h2",
                "region": {"state": "Maharashtra", "district": "Pune"},
                "date": "2024-03-01",
                "severity": 0.6,
            },
            {
                "anomaly_id": "h3",
                "region": {"state": "Maharashtra", "district": "Mumbai"},
                "date": "2024-03-02",
                "severity": 0.9,
            },
        ]

        output_path = generate_heatmap(anomalies=anomalies, state="Maharashtra")

        assert output_path.exists()
        assert output_path.suffix == ".png"
        assert "heatmap" in output_path.name
        assert "Maharashtra" in output_path.name

        # Verify image
        with Image.open(output_path) as img:
            width, height = img.size
            assert width > 0
            assert height > 0

        # Cleanup
        output_path.unlink()

    def test_generate_heatmap_no_anomalies_raises_error(self):
        """Test error raised when no anomalies for state"""
        anomalies = [{"region": {"state": "Karnataka", "district": "Bangalore"}, "date": "2024-03-01", "severity": 0.5}]

        with pytest.raises(ValueError, match="No anomalies found"):
            generate_heatmap(anomalies=anomalies, state="Tamil Nadu")


class TestPlotDistributionHistogram:
    """Test distribution histogram"""

    def test_plot_distribution_histogram_with_outliers(self):
        """Test histogram with outliers marked"""
        # Create dataset with outliers
        dates = pd.date_range("2024-01-01", periods=100, freq="D")
        values = np.random.normal(50, 10, 90).tolist() + [
            150,
            160,
            170,
            180,
            190,
            200,
            210,
            220,
            230,
            240,
        ]  # 10 outliers

        canonical_df = pd.DataFrame(
            {"date": dates, "state": ["Gujarat"] * 100, "district": ["Ahmedabad"] * 100, "demo_age_5_17": values}
        )

        output_path = plot_distribution_histogram(
            canonical_df=canonical_df, signal="demo_age_5_17", current_period_days=30
        )

        assert output_path.exists()
        assert output_path.suffix == ".png"
        assert "histogram" in output_path.name

        # Verify image
        with Image.open(output_path) as img:
            assert img.size[0] > 0
            assert img.size[1] > 0

        # Cleanup
        output_path.unlink()

    def test_plot_distribution_histogram_no_data_raises_error(self):
        """Test error raised when signal has no data"""
        canonical_df = pd.DataFrame(
            {"date": ["2024-01-01"], "state": ["Karnataka"], "district": ["Bangalore"], "age_5_17": [np.nan]}
        )

        with pytest.raises(ValueError, match="No data found"):
            plot_distribution_histogram(canonical_df=canonical_df, signal="age_5_17")


class TestGeneratePdfReport:
    """Test PDF report generation"""

    def test_generate_pdf_report_with_intelligence(self):
        """Test PDF generation with intelligence reports"""
        # Intelligence reports
        intelligence_reports = [
            {
                "intelligence_id": "int1",
                "anomaly_id": "a1",
                "region": {"state": "Karnataka", "district": "Bangalore Urban"},
                "date": "2024-06-15",
                "signal": "age_5_17",
                "pattern_type": "lifecycle_break",
                "plain_language_summary": "High enrolment without lifecycle updates",
                "likely_cause": "Possible bulk invalid enrolments",
                "impact_assessment": "Integrity risk",
                "recommended_action": "Audit enrolment center",
                "priority_level": "critical",
                "confidence": 0.85,
                "severity": 0.8,
            }
        ]

        # Anomalies
        anomalies = [
            {
                "anomaly_id": "a1",
                "region": {"state": "Karnataka", "district": "Bangalore Urban"},
                "date": "2024-06-15",
                "signal": "age_5_17",
                "anomaly_type": "spike",
                "severity": 0.8,
            }
        ]

        # Canonical dataset
        dates = pd.date_range("2024-06-01", periods=20, freq="D")
        canonical_df = pd.DataFrame(
            {
                "date": dates,
                "state": ["Karnataka"] * 20,
                "district": ["Bangalore Urban"] * 20,
                "age_5_17": np.random.randint(50, 100, 20),
            }
        )

        # Generate PDF
        pdf_path = generate_pdf_report(
            intelligence_reports=intelligence_reports,
            anomalies=anomalies,
            canonical_df=canonical_df,
            output_filename="test_report",
        )

        assert pdf_path.exists()
        assert pdf_path.suffix == ".pdf"
        assert "test_report" in pdf_path.name

        # Verify file size
        file_size = pdf_path.stat().st_size
        assert file_size > 0
        assert file_size > 1000  # Should be at least 1KB

        # Cleanup
        pdf_path.unlink()

    def test_generate_pdf_report_empty_data(self):
        """Test PDF generation with empty data"""
        pdf_path = generate_pdf_report(
            intelligence_reports=[], anomalies=[], canonical_df=pd.DataFrame(), output_filename="empty_report"
        )

        assert pdf_path.exists()
        assert pdf_path.stat().st_size > 0

        # Cleanup
        pdf_path.unlink()


class TestVisualizationIntegration:
    """Integration tests for visualization module"""

    def test_visualization_pipeline_complete(self):
        """Test complete visualization pipeline"""
        # Create comprehensive dataset
        dates = pd.date_range("2024-05-01", periods=30, freq="D")
        canonical_df = pd.DataFrame(
            {
                "date": list(dates) * 2,
                "state": ["Rajasthan"] * 30 + ["Rajasthan"] * 30,
                "district": ["Jaipur"] * 30 + ["Jodhpur"] * 30,
                "age_5_17": np.random.randint(40, 80, 30).tolist() + np.random.randint(30, 60, 30).tolist(),
            }
        )

        # Add spike
        canonical_df.loc[10, "age_5_17"] = 300

        # Anomalies
        anomalies = [
            {
                "anomaly_id": "int1",
                "region": {"state": "Rajasthan", "district": "Jaipur"},
                "date": "2024-05-11",
                "signal": "age_5_17",
                "anomaly_type": "spike",
                "severity": 0.85,
                "magnitude": 5.0,
            },
            {
                "anomaly_id": "int2",
                "region": {"state": "Rajasthan", "district": "Jodhpur"},
                "date": "2024-05-15",
                "signal": "age_5_17",
                "anomaly_type": "spike",
                "severity": 0.6,
                "magnitude": 2.5,
            },
        ]

        # Intelligence reports
        intelligence_reports = [
            {
                "intelligence_id": "intel1",
                "anomaly_id": "int1",
                "region": {"state": "Rajasthan", "district": "Jaipur"},
                "date": "2024-05-11",
                "pattern_type": "lifecycle_break",
                "plain_language_summary": "Suspicious pattern in Jaipur",
                "likely_cause": "Data entry error",
                "impact_assessment": "High risk",
                "recommended_action": "Audit immediately",
                "priority_level": "critical",
                "confidence": 0.85,
                "severity": 0.85,
            }
        ]

        # Test 1: Time-series plot
        ts_path = plot_timeseries(
            canonical_df=canonical_df, state="Rajasthan", district="Jaipur", signal="age_5_17", anomalies=anomalies
        )
        assert ts_path.exists()

        # Test 2: Heatmap
        heatmap_path = generate_heatmap(anomalies=anomalies, state="Rajasthan")
        assert heatmap_path.exists()

        # Test 3: Histogram
        hist_path = plot_distribution_histogram(canonical_df=canonical_df, signal="age_5_17")
        assert hist_path.exists()

        # Test 4: PDF report
        pdf_path = generate_pdf_report(
            intelligence_reports=intelligence_reports,
            anomalies=anomalies,
            canonical_df=canonical_df,
            output_filename="integration_test",
        )
        assert pdf_path.exists()
        assert pdf_path.stat().st_size > 3000  # Should be substantial

        # Cleanup
        ts_path.unlink()
        heatmap_path.unlink()
        hist_path.unlink()
        pdf_path.unlink()


class TestVisualizationEdgeCases:
    """Test edge cases in visualization"""

    def test_heatmap_single_district(self):
        """Test heatmap with single district"""
        anomalies = [{"region": {"state": "Kerala", "district": "Kochi"}, "date": "2024-07-01", "severity": 0.7}]

        output_path = generate_heatmap(anomalies=anomalies, state="Kerala")
        assert output_path.exists()

        # Cleanup
        output_path.unlink()

    def test_histogram_uniform_distribution(self):
        """Test histogram with uniform distribution (no outliers)"""
        canonical_df = pd.DataFrame(
            {
                "date": pd.date_range("2024-01-01", periods=50, freq="D"),
                "state": ["State"] * 50,
                "district": ["District"] * 50,
                "signal_test": np.random.uniform(45, 55, 50),  # Narrow range, no outliers
            }
        )

        output_path = plot_distribution_histogram(canonical_df=canonical_df, signal="signal_test")
        assert output_path.exists()

        # Cleanup
        output_path.unlink()
