"""
Visualization Module

Creates visual intelligence outputs including time-series plots, heatmaps,
distribution histograms, and comprehensive PDF reports.

Constitution Alignment:
- Principle I (Explainability): Visualizations make patterns visually clear
- Principle VII (Intelligence-First): Visual presentation layer for intelligence

Functions:
- plot_timeseries(): Time-series plot with baseline, confidence intervals, anomalies
- generate_heatmap(): Anomaly severity heatmap by region and date
- plot_distribution_histogram(): Historical vs current distribution comparison
- generate_pdf_report(): Comprehensive PDF intelligence report
"""

import logging
import json
from typing import List, Dict, Any, Optional
from datetime import datetime
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")  # Use non-GUI backend for server environments
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
from reportlab.lib.enums import TA_CENTER

from asie.config import OUTPUTS_DIR, BASELINES_DIR

logger = logging.getLogger(__name__)


def plot_timeseries(
    canonical_df: pd.DataFrame, state: str, district: str, signal: str, anomalies: Optional[List[Dict[str, Any]]] = None
) -> Path:
    """
    Create time-series plot with baseline, confidence intervals, and anomaly markers.

    Plots observed values against baseline rolling mean with ±2σ confidence interval.
    Marks anomalies with color-coded scatter points (spike=red, drop=blue, silence=gray).

    Args:
        canonical_df: Canonical dataset with all signals
        state: State name to filter
        district: District name to filter
        signal: Signal column name to plot
        anomalies: Optional list of anomaly dicts to mark on plot

    Returns:
        Path to saved PNG file
    """
    logger.info(f"Creating time-series plot for {state}/{district} - {signal}")

    # Filter to specific region
    region_df = canonical_df[(canonical_df["state"] == state) & (canonical_df["district"] == district)].copy()

    if region_df.empty:
        logger.warning(f"No data for {state}/{district}")
        raise ValueError(f"No data found for {state}/{district}")

    # Ensure date is datetime
    if not pd.api.types.is_datetime64_any_dtype(region_df["date"]):
        region_df["date"] = pd.to_datetime(region_df["date"])

    region_df = region_df.sort_values("date")

    # Load baseline model if exists
    model_file = BASELINES_DIR / f"baseline_{state}_{district}_{signal}.json"
    baseline_mean = None
    baseline_std = None

    if model_file.exists():
        with open(model_file, "r") as f:
            baseline_model = json.load(f)
            baseline_mean = baseline_model.get("rolling_mean")
            baseline_std = baseline_model.get("rolling_std")

    # Create figure
    fig, ax = plt.subplots(figsize=(12, 6))

    # Plot observed values
    ax.plot(
        region_df["date"], region_df[signal], label="Observed", color="black", linewidth=2, marker="o", markersize=4
    )

    # Plot baseline if available
    if baseline_mean is not None:
        ax.axhline(
            y=baseline_mean, color="blue", linestyle="--", linewidth=2, label=f"Baseline Mean ({baseline_mean:.1f})"
        )

        # Confidence interval (±2σ)
        if baseline_std is not None and baseline_std > 0:
            upper_bound = baseline_mean + 2 * baseline_std
            lower_bound = max(0, baseline_mean - 2 * baseline_std)
            ax.fill_between(
                region_df["date"], lower_bound, upper_bound, alpha=0.2, color="blue", label="±2σ Confidence Interval"
            )

    # Mark anomalies if provided
    if anomalies:
        region_anomalies = [
            a
            for a in anomalies
            if (
                a.get("region", {}).get("state") == state
                and a.get("region", {}).get("district") == district
                and a.get("signal") == signal
            )
        ]

        for anomaly in region_anomalies:
            anomaly_date = pd.to_datetime(anomaly["date"])
            anomaly_type = anomaly.get("anomaly_type")

            # Get observed value for this date
            date_match = region_df[region_df["date"] == anomaly_date]
            if not date_match.empty:
                anomaly_value = date_match[signal].iloc[0]

                # Color-code by anomaly type
                if anomaly_type == "spike":
                    color = "red"
                    marker = "^"
                elif anomaly_type == "drop":
                    color = "blue"
                    marker = "v"
                elif anomaly_type == "silence":
                    color = "gray"
                    marker = "x"
                else:
                    color = "orange"
                    marker = "o"

                ax.scatter(
                    anomaly_date,
                    anomaly_value,
                    color=color,
                    marker=marker,
                    s=150,
                    zorder=5,
                    label=(
                        f"{anomaly_type.capitalize()}"
                        if anomaly_type
                        not in [a.get("anomaly_type") for a in region_anomalies[: region_anomalies.index(anomaly)]]
                        else ""
                    ),
                )

    # Formatting
    ax.set_xlabel("Date", fontsize=12)
    ax.set_ylabel(f"{signal} (count)", fontsize=12)
    ax.set_title(f"{district}, {state} - {signal} Time Series", fontsize=14, fontweight="bold")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)

    # Format x-axis dates
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    plt.xticks(rotation=45)

    plt.tight_layout()

    # Save figure
    viz_dir = OUTPUTS_DIR / "visualizations"
    viz_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = viz_dir / f"timeseries_{state}_{district}_{signal}_{timestamp}.png"

    plt.savefig(output_file, dpi=150, bbox_inches="tight")
    plt.close()

    logger.info(f"Time-series plot saved to {output_file}")
    return output_file


def generate_heatmap(anomalies: List[Dict[str, Any]], state: str) -> Path:
    """
    Generate anomaly severity heatmap for a state.

    Creates pivot table with districts as rows, dates as columns, severity as values.
    Uses color gradient: green (0) → yellow (0.5) → red (1.0).

    Args:
        anomalies: List of anomaly dicts with severity scores
        state: State name to filter

    Returns:
        Path to saved PNG file
    """
    logger.info(f"Creating anomaly severity heatmap for {state}")

    # Filter anomalies to state
    state_anomalies = [a for a in anomalies if a.get("region", {}).get("state") == state]

    if not state_anomalies:
        logger.warning(f"No anomalies for {state}")
        raise ValueError(f"No anomalies found for {state}")

    # Create DataFrame for pivot
    heatmap_data = []
    for anomaly in state_anomalies:
        heatmap_data.append(
            {"district": anomaly["region"]["district"], "date": anomaly["date"], "severity": anomaly.get("severity", 0)}
        )

    df = pd.DataFrame(heatmap_data)

    # Aggregate by district and date (take max severity if multiple anomalies)
    df_agg = df.groupby(["district", "date"])["severity"].max().reset_index()

    # Create pivot table
    pivot = df_agg.pivot(index="district", columns="date", values="severity")
    pivot = pivot.fillna(0)

    # Create figure
    fig, ax = plt.subplots(figsize=(14, max(6, len(pivot) * 0.5)))

    # Create heatmap
    sns.heatmap(
        pivot,
        cmap="RdYlGn_r",  # Red-Yellow-Green reversed (green=low, red=high)
        vmin=0,
        vmax=1.0,
        annot=True,
        fmt=".2f",
        cbar_kws={"label": "Severity Score"},
        linewidths=0.5,
        ax=ax,
    )

    ax.set_title(f"{state} - Anomaly Severity Heatmap", fontsize=16, fontweight="bold")
    ax.set_xlabel("Date", fontsize=12)
    ax.set_ylabel("District", fontsize=12)

    plt.xticks(rotation=45)
    plt.tight_layout()

    # Save figure
    viz_dir = OUTPUTS_DIR / "visualizations"
    viz_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = viz_dir / f"heatmap_{state}_{timestamp}.png"

    plt.savefig(output_file, dpi=150, bbox_inches="tight")
    plt.close()

    logger.info(f"Heatmap saved to {output_file}")
    return output_file


def plot_distribution_histogram(canonical_df: pd.DataFrame, signal: str, current_period_days: int = 30) -> Path:
    """
    Create distribution histogram comparing historical vs current period.

    Overlays two histograms: full historical distribution and recent period (last 30 days).
    Marks mean/median lines and outliers (z_score >3).

    Args:
        canonical_df: Canonical dataset with all signals
        signal: Signal column name to plot
        current_period_days: Number of recent days for "current period" (default: 30)

    Returns:
        Path to saved PNG file
    """
    logger.info(f"Creating distribution histogram for {signal}")

    # Ensure date is datetime
    if not pd.api.types.is_datetime64_any_dtype(canonical_df["date"]):
        canonical_df = canonical_df.copy()
        canonical_df["date"] = pd.to_datetime(canonical_df["date"])

    # Get signal values (drop NaN)
    historical_values = canonical_df[signal].dropna()

    if historical_values.empty:
        logger.warning(f"No data for {signal}")
        raise ValueError(f"No data found for signal {signal}")

    # Get current period (last N days)
    max_date = canonical_df["date"].max()
    current_period_start = max_date - pd.Timedelta(days=current_period_days)
    current_df = canonical_df[canonical_df["date"] >= current_period_start]
    current_values = current_df[signal].dropna()

    # Calculate statistics
    hist_mean = historical_values.mean()
    hist_median = historical_values.median()
    hist_std = historical_values.std()

    # Identify outliers (z_score >3)
    z_scores = np.abs((historical_values - hist_mean) / hist_std) if hist_std > 0 else 0
    outliers = historical_values[z_scores > 3]

    # Create figure
    fig, ax = plt.subplots(figsize=(12, 6))

    # Plot histograms
    ax.hist(historical_values, bins=30, alpha=0.5, label="Historical (All Data)", color="blue", edgecolor="black")

    if not current_values.empty:
        ax.hist(
            current_values,
            bins=30,
            alpha=0.6,
            label=f"Current Period (Last {current_period_days} days)",
            color="orange",
            edgecolor="black",
        )

    # Mark mean and median
    ax.axvline(hist_mean, color="red", linestyle="--", linewidth=2, label=f"Historical Mean ({hist_mean:.1f})")
    ax.axvline(hist_median, color="green", linestyle="-.", linewidth=2, label=f"Historical Median ({hist_median:.1f})")

    # Mark outliers
    if len(outliers) > 0:
        outlier_positions = [outliers.min(), outliers.max()]
        for outlier_val in outlier_positions:
            ax.axvline(outlier_val, color="red", linestyle=":", linewidth=1, alpha=0.7)
        ax.scatter(
            outliers,
            [0] * len(outliers),
            color="red",
            marker="x",
            s=100,
            zorder=5,
            label=f"Outliers (z>3): {len(outliers)}",
        )

    # Formatting
    ax.set_xlabel(f"{signal} (count)", fontsize=12)
    ax.set_ylabel("Frequency", fontsize=12)
    ax.set_title(f"{signal} Distribution: Historical vs Current Period", fontsize=14, fontweight="bold")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()

    # Save figure
    viz_dir = OUTPUTS_DIR / "visualizations"
    viz_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = viz_dir / f"histogram_{signal}_{timestamp}.png"

    plt.savefig(output_file, dpi=150, bbox_inches="tight")
    plt.close()

    logger.info(f"Distribution histogram saved to {output_file}")
    return output_file


def generate_pdf_report(
    intelligence_reports: List[Dict[str, Any]],
    anomalies: List[Dict[str, Any]],
    canonical_df: pd.DataFrame,
    output_filename: Optional[str] = None,
) -> Path:
    """
    Generate comprehensive PDF intelligence report.

    Sections:
    1. Executive Summary: Total anomalies, priority distribution, top regions
    2. Findings: Critical/high intelligence reports with details and visualizations
    3. Appendix: Full anomaly table, methodology, glossary

    Args:
        intelligence_reports: List of intelligence report dicts (sorted by priority)
        anomalies: List of all anomaly dicts
        canonical_df: Canonical dataset for date range calculation
        output_filename: Optional custom filename (without extension)

    Returns:
        Path to saved PDF file
    """
    logger.info("Generating PDF intelligence report...")

    # Create output directory
    reports_dir = OUTPUTS_DIR / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Generate filename
    if output_filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_filename = f"asie_report_{timestamp}"

    output_file = reports_dir / f"{output_filename}.pdf"

    # Create PDF document
    doc = SimpleDocTemplate(
        str(output_file), pagesize=letter, rightMargin=72, leftMargin=72, topMargin=72, bottomMargin=18
    )

    # Container for document elements
    story = []

    # Styles
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "CustomTitle",
        parent=styles["Heading1"],
        fontSize=24,
        textColor=colors.HexColor("#1f4788"),
        spaceAfter=30,
        alignment=TA_CENTER,
    )
    heading_style = styles["Heading2"]
    body_style = styles["BodyText"]

    # ===== PAGE 1: EXECUTIVE SUMMARY =====
    story.append(Paragraph("ASIE Intelligence Report", title_style))
    story.append(Spacer(1, 12))
    story.append(Paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}", body_style))
    story.append(Spacer(1, 24))

    # Summary statistics
    story.append(Paragraph("Executive Summary", heading_style))
    story.append(Spacer(1, 12))

    # Date range
    if not canonical_df.empty:
        date_col = pd.to_datetime(canonical_df["date"])
        date_range_text = (
            f"Analysis Period: {date_col.min().strftime('%Y-%m-%d')} to {date_col.max().strftime('%Y-%m-%d')}"
        )
    else:
        date_range_text = "Analysis Period: N/A"

    story.append(Paragraph(date_range_text, body_style))
    story.append(Spacer(1, 12))

    # Total anomalies
    total_anomalies = len(anomalies)
    story.append(Paragraph(f"<b>Total Anomalies Detected:</b> {total_anomalies}", body_style))
    story.append(Spacer(1, 12))

    # Priority distribution
    priority_counts = {"critical": 0, "high": 0, "medium": 0, "low": 0}
    for report in intelligence_reports:
        priority = report.get("priority_level", "low")
        priority_counts[priority] = priority_counts.get(priority, 0) + 1

    story.append(Paragraph("<b>Intelligence Reports by Priority:</b>", body_style))
    priority_data = [
        ["Priority", "Count"],
        ["Critical", str(priority_counts["critical"])],
        ["High", str(priority_counts["high"])],
        ["Medium", str(priority_counts["medium"])],
        ["Low", str(priority_counts["low"])],
    ]

    priority_table = Table(priority_data, colWidths=[2 * inch, 1 * inch])
    priority_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.grey),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 12),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 12),
                ("BACKGROUND", (0, 1), (-1, -1), colors.beige),
                ("GRID", (0, 0), (-1, -1), 1, colors.black),
            ]
        )
    )

    story.append(priority_table)
    story.append(Spacer(1, 24))

    # Top 5 regions by severity
    if anomalies:
        region_severity = {}
        for anomaly in anomalies:
            region_key = f"{anomaly['region']['state']} / {anomaly['region']['district']}"
            severity = anomaly.get("severity", 0)
            if region_key not in region_severity:
                region_severity[region_key] = []
            region_severity[region_key].append(severity)

        # Calculate average severity per region
        region_avg_severity = {k: sum(v) / len(v) for k, v in region_severity.items()}
        top_regions = sorted(region_avg_severity.items(), key=lambda x: x[1], reverse=True)[:5]

        story.append(Paragraph("<b>Top 5 Regions by Anomaly Severity:</b>", body_style))
        top_regions_data = [["Rank", "Region", "Avg Severity"]]
        for idx, (region, severity) in enumerate(top_regions, 1):
            top_regions_data.append([str(idx), region, f"{severity:.2f}"])

        top_regions_table = Table(top_regions_data, colWidths=[0.5 * inch, 3 * inch, 1.5 * inch])
        top_regions_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.grey),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, 0), 12),
                    ("BOTTOMPADDING", (0, 0), (-1, 0), 12),
                    ("BACKGROUND", (0, 1), (-1, -1), colors.beige),
                    ("GRID", (0, 0), (-1, -1), 1, colors.black),
                ]
            )
        )

        story.append(top_regions_table)

    story.append(PageBreak())

    # ===== PAGE 2+: FINDINGS =====
    story.append(Paragraph("Detailed Intelligence Findings", heading_style))
    story.append(Spacer(1, 12))

    # Filter to reports (Case-insensitive check)
    # Include Critical, High, and Medium for better coverage
    filtered_reports = [
        r for r in intelligence_reports 
        if str(r.get("priority_level", "")).lower() in ["critical", "high", "medium"]
    ]

    if filtered_reports:
        for idx, report in enumerate(filtered_reports[:50], 1):  # Increased limit to 50
            # Report header
            priority = report.get("priority_level", "unknown").upper()
            region = f"{report['region']['state']} / {report['region']['district']}"
            date = report.get("date", "N/A")
            pattern = report.get("pattern_type", "unknown")

            story.append(
                Paragraph(f"<b>Finding {idx}: [{priority}] {pattern.replace('_', ' ').title()}</b>", styles["Heading3"])
            )
            story.append(Spacer(1, 6))

            story.append(Paragraph(f"<b>Region:</b> {region}", body_style))
            story.append(Paragraph(f"<b>Date:</b> {date}", body_style))
            story.append(Spacer(1, 6))

            # Summary
            summary = report.get("plain_language_summary", "No summary available")
            story.append(Paragraph(f"<b>Summary:</b> {summary}", body_style))
            story.append(Spacer(1, 6))

            # Recommended action
            action = report.get("recommended_action", "No action specified")
            story.append(Paragraph(f"<b>Recommended Action:</b> {action}", body_style))
            story.append(Spacer(1, 12))

            # Divider
            story.append(Spacer(1, 12))
    else:
        story.append(Paragraph("No significant findings detected (Critical/High/Medium).", body_style))

    story.append(PageBreak())

    # ===== PAGE 3: APPENDIX =====
    story.append(Paragraph("Appendix", heading_style))
    story.append(Spacer(1, 12))

    # Methodology
    story.append(Paragraph("<b>Methodology Overview:</b>", body_style))
    story.append(
        Paragraph(
            "ASIE (Aadhaar Situational Intelligence Engine) uses statistical baseline modeling "
            "and time-series anomaly detection to identify unusual patterns in UIDAI activity data. "
            "Baselines are computed using rolling statistics (mean, standard deviation) over historical "
            "periods. Anomalies are detected when observations deviate significantly from expected patterns "
            "(z-score >3 for spikes/drops, consecutive absence ≥7 days for silence). "
            "Intelligence interpretation classifies anomalies into operational patterns with actionable recommendations.",
            body_style,
        )
    )
    story.append(Spacer(1, 12))

    # Glossary
    story.append(Paragraph("<b>Glossary:</b>", body_style))
    glossary_text = """
    <b>Lifecycle Break:</b> High enrolment without corresponding demographic/biometric updates<br/>
    <b>Bio Failure Loop:</b> Biometric authentication retries without demographic changes<br/>
    <b>Migration Churn:</b> Address updates without new enrolments<br/>
    <b>Center Outage:</b> Complete signal silence across all activity types<br/>
    <b>Peer Deviation:</b> Region underperforming compared to state average<br/>
    <b>Severity Score:</b> Normalized 0.0-1.0 scale indicating anomaly magnitude
    """
    story.append(Paragraph(glossary_text, body_style))

    # Build PDF
    doc.build(story)

    logger.info(f"PDF report generated: {output_file}")
    return output_file
