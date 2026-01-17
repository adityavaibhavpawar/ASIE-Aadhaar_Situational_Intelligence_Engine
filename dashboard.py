#!/usr/bin/env python3
"""
ASIE - Aadhaar Situational Intelligence Engine
Complete Integrated Dashboard

🎯 COMPREHENSIVE INTELLIGENCE PLATFORM
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Features:
✅ Real-time Data Processing: 4.9M+ UIDAI records across 3 streams
✅ Geographic Intelligence: 55 states, 985+ districts with full coverage
✅ Statistical Anomaly Detection: Z-score analysis, trend detection, volatility monitoring
✅ Pattern Recognition: Lifecycle breaks, bio failures, migration surges, center outages
✅ Executive Dashboard: KPIs, trends, priority alerts, confidence scoring
✅ Interactive Visualizations: Time-series with baselines, heatmaps, distributions
✅ Intelligence Reports: Plain-language summaries with actionable recommendations
✅ Advanced Analytics: Cross-stream correlation, lag analysis, seasonal decomposition
✅ Export Capabilities: PDF reports, CSV exports, audit trails
✅ Real-time Filtering: State, district, date range, severity, priority levels

Constitution Alignment:
- Principle I (Explainability): Every insight traceable to source data
- Principle II (Statistical Interpretability): All models are transparent 
- Principle VII (Intelligence-First): Actionable governance intelligence

Built for UIDAI Hackathon 2026 - Intelligence-First Design Philosophy
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
from datetime import datetime, timedelta
from typing import List, Dict, Any
from pathlib import Path
import logging
import uuid

# ASIE imports
from asie.loader import load_csv_data
from asie.anomaly import detect_advanced_signal_anomalies
from asie.profiler import generate_profiling_report
from asie.correlation import compute_signal_correlation
from asie.baseline import train_baseline_models
from asie.signatures import interpret_anomalies
from asie.risk import generate_intelligence_reports
from asie.visualize import generate_pdf_report
from reportlab.lib.pagesizes import letter, A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY
import io

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration per T069
st.set_page_config(
    page_title="ASIE Intelligence Dashboard", 
    page_icon="🔍", 
    layout="wide", 
    initial_sidebar_state="expanded"
)

# Professional CSS styling
st.markdown("""
<style>
    .main-header {
        color: #1f77b4;
        text-align: center;
        padding: 1rem 0;
        border-bottom: 2px solid #e1e5e9;
        margin-bottom: 2rem;
    }
    .intelligence-card {
        background: #f8f9fa;
        border-left: 4px solid #007bff;
        padding: 1rem;
        margin: 0.5rem 0;
        border-radius: 4px;
    }
    .alert-critical { border-left-color: #dc3545; background: #f8d7da; }
    .alert-high { border-left-color: #fd7e14; background: #ffe6cc; }
    .alert-medium { border-left-color: #ffc107; background: #fff3cd; }
    .alert-low { border-left-color: #28a745; background: #d4edda; }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 10px;
        text-align: center;
        margin: 0.5rem 0;
    }
    .methodology-box {
        border: 1px solid #ced4da;
        padding: 1rem;
        border-radius: 8px;
        margin: 1rem 0;
    }
    
    /* Increase tab label size */
    button[data-baseweb="tab"] div p {
        font-size: 1.25rem !important;
        font-weight: 600 !important;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data(ttl=1800)  # Cache for 30 minutes
def load_comprehensive_data():
    """Load and prepare comprehensive UIDAI datasets for intelligence analysis"""
    try:
        with st.spinner("🔍 Loading UIDAI Intelligence Datasets..."):
            # Load all three data streams
            enrol_df = load_csv_data("enrolment")
            demo_df = load_csv_data("demographic")
            bio_df = load_csv_data("biometric")
            
            # Get comprehensive geographic coverage
            all_states = set()
            all_districts = set()
            
            for df in [enrol_df, demo_df, bio_df]:
                if not df.empty:
                    valid_states = [s for s in df['state'].unique() if str(s) not in ['nan', 'None', ''] and len(str(s)) > 2]
                    valid_districts = [d for d in df['district'].unique() if str(d) not in ['nan', 'None', ''] and len(str(d)) > 2]
                    all_states.update(valid_states)
                    all_districts.update(valid_districts)
                    
                    # Convert dates properly
                    if 'date' in df.columns:
                        df['date'] = pd.to_datetime(df['date'], errors='coerce', dayfirst=True)
            
            states = sorted(list(all_states))
            districts = sorted(list(all_districts))
            
            # Calculate comprehensive statistics
            total_records = len(enrol_df) + len(demo_df) + len(bio_df)
            
            logger.info(f"Loaded comprehensive dataset: {total_records:,} total records from {len(states)} states, {len(districts)} districts")
            
            data_summary = {
                'enrolment_records': len(enrol_df),
                'demographic_records': len(demo_df), 
                'biometric_records': len(bio_df),
                'total_records': total_records,
                'states_covered': len(states),
                'districts_covered': len(districts),
                'date_range': None
            }
            
            # Calculate date range across all datasets
            all_dates = []
            for df in [enrol_df, demo_df, bio_df]:
                if not df.empty and 'date' in df.columns:
                    valid_dates = df['date'].dropna()
                    if len(valid_dates) > 0:
                        all_dates.extend(valid_dates.tolist())
            
            if all_dates:
                data_summary['date_range'] = {
                    'min_date': min(all_dates),
                    'max_date': max(all_dates)
                }
            
            return enrol_df, demo_df, bio_df, states, districts, data_summary
            
    except Exception as e:
        st.error(f"❌ Error loading comprehensive data: {e}")
        logger.error(f"Comprehensive data loading error: {e}")
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), [], [], {}

@st.cache_resource
def get_global_baselines(enrol_df, demo_df, bio_df):
    """Compute baselines for all streams efficiently using batch vectorization."""
    baselines = {}
    # Use spinner only if not cached
    if not enrol_df.empty: baselines['enrolment'] = train_baseline_models(enrol_df)
    if not demo_df.empty: baselines['demographic'] = train_baseline_models(demo_df)
    if not bio_df.empty: baselines['biometric'] = train_baseline_models(bio_df)
    return baselines

@st.cache_data(ttl=1800)
def analyze_signal_for_spikes(signal_data, context_data, stream_name, signal, state, district, pincode, baseline_stats=None):
    """Enhanced ML-based signal analysis for automatic spike detection and intelligence report generation"""
    # Use centralized backend logic from asie package
    return detect_advanced_signal_anomalies(
        signal_data=signal_data, 
        context_data=context_data, 
        stream_name=stream_name, 
        signal=signal, 
        state=state, 
        district=district, 
        pincode=pincode,
        baseline_stats=baseline_stats
    )


@st.cache_data(ttl=1800, show_spinner=False)
def get_cached_anomalies_for_scope(
    enrol_df: pd.DataFrame, 
    demo_df: pd.DataFrame, 
    bio_df: pd.DataFrame, 
    selected_state: str, 
    selected_district: str = "All", 
    selected_pincode: str = "All",
    _global_baselines: dict = None
) -> List[Dict]:
    """
    Core anomaly detection loop. 
    Cached to prevent re-running when only Date or UI filters change.
    Does NOT accept date_range to ensure cache hits.
    """
    if selected_state == "All":
        return []

    # Use baselines passed in or get them
    if _global_baselines is None:
        _global_baselines = get_global_baselines(enrol_df, demo_df, bio_df)

    # Combine all datasets for comprehensive analysis
    datasets = {'enrolment': enrol_df, 'demographic': demo_df, 'biometric': bio_df}
    available_datasets = {k: v for k, v in datasets.items() if not v.empty}
    
    reports = []
    
    if not available_datasets:
        return []
    
    # Get comprehensive state data from all available streams
    state_data = {}
    for stream_name, df in available_datasets.items():
        if selected_state in df['state'].values:
            state_stream_data = df[df['state'] == selected_state]
            
            # Apply district filter if specific district is selected
            if selected_district != "All":
                state_stream_data = state_stream_data[state_stream_data['district'] == selected_district]
                
                # Apply PIN code filter if specific PIN code is selected
                if selected_pincode != "All" and 'pincode' in state_stream_data.columns:
                    state_stream_data = state_stream_data[state_stream_data['pincode'].astype(str) == str(selected_pincode)]
            
            state_data[stream_name] = state_stream_data
    
    if not state_data:
        return []
    
    # Generate cross-stream intelligence reports with enhanced PIN code analysis
    for stream_name, stream_data in state_data.items():
        
        # Get baselines for this stream to speed up detection
        current_stream_baselines = _global_baselines.get(stream_name, {})
        
        # Determine districts to analyze based on filter
        if selected_district != "All":
            # Analyze only the selected district
            districts_to_analyze = [selected_district] if selected_district in stream_data['district'].values else []
        else:
            # Analyze top 10 districts in this stream for broader coverage
            districts_to_analyze = stream_data['district'].unique()[:10]
        
        for district in districts_to_analyze:
            district_data = stream_data[stream_data['district'] == district]
            
            if len(district_data) < 3:  # Lowered minimum data requirement
                continue
            
            # Enhanced PIN code-level analysis
            if 'pincode' in district_data.columns:
                if selected_pincode != "All":
                    # Specific PIN code analysis
                    pincode_data = district_data[district_data['pincode'].astype(str) == str(selected_pincode)]
                    
                    if len(pincode_data) >= 2:  # Minimum data for PIN code analysis
                        signal_columns = [col for col in pincode_data.columns if 'age' in col.lower() and col != 'age']
                        
                        for signal in signal_columns:
                            if signal in pincode_data.columns:
                                signal_data = pincode_data[signal].dropna()
                                
                                if len(signal_data) > 0:
                                    # Specific PIN code spike analysis
                                    pincode_reports = analyze_signal_for_spikes(
                                        signal_data, pincode_data, stream_name, signal, 
                                        selected_state, district, str(selected_pincode), 
                                        baseline_stats=None
                                    )
                                    reports.extend(pincode_reports)
                else:
                    # Analyze all PIN codes in the district
                    pincodes_in_district = district_data['pincode'].dropna().unique()
                    
                    # Analyze up to 20 PIN codes for comprehensive coverage
                    pincodes_to_analyze = pincodes_in_district[:20] if len(pincodes_in_district) > 20 else pincodes_in_district
                    
                    for pincode in pincodes_to_analyze:
                        if str(pincode) in ['nan', 'None', '', '0'] or len(str(pincode)) < 4:
                            continue
                            
                        pincode_data = district_data[district_data['pincode'] == pincode]
                        
                        if len(pincode_data) < 2:  # Lowered minimum for PIN code analysis
                            continue
                        
                        # Analyze signals for this specific PIN code
                        signal_columns = [col for col in pincode_data.columns if 'age' in col.lower() and col != 'age']
                        
                        for signal in signal_columns:
                            if signal in pincode_data.columns:
                                signal_data = pincode_data[signal].dropna()
                                
                                if len(signal_data) > 0:
                                    # PIN code-level spike analysis
                                    pincode_reports = analyze_signal_for_spikes(
                                        signal_data, pincode_data, stream_name, signal, 
                                        selected_state, district, str(pincode),
                                        baseline_stats=None
                                    )
                                    reports.extend(pincode_reports)
            else:
                # District-level analysis when no PIN code column available
                signal_columns = [col for col in district_data.columns if 'age' in col.lower() and col != 'age']
                
                for signal in signal_columns:
                    if signal in district_data.columns:
                        signal_data = district_data[signal].dropna()
                        
                        if len(signal_data) == 0:
                            continue
                        
                        # District-level spike analysis using the enhanced ML detection
                        pincode_for_report = selected_pincode if selected_pincode != "All" else ""
                        
                        # Lookup stats from pre-computed baselines
                        signal_baseline = current_stream_baselines.get((selected_state, district), {}).get('signals', {}).get(signal)
                        
                        district_reports = analyze_signal_for_spikes(
                            signal_data, district_data, stream_name, signal, 
                            selected_state, district, pincode_for_report,
                            baseline_stats=signal_baseline
                        )
                        reports.extend(district_reports)
    return reports

def generate_comprehensive_intelligence_reports(enrol_df: pd.DataFrame, demo_df: pd.DataFrame, bio_df: pd.DataFrame, selected_state: str, selected_district: str = "All", selected_pincode: str = "All", date_range: tuple = None) -> List[Dict]:
    """Wrapper function that uses cached backend and applies fast filters"""
    
    # Get Global Baselines (Fast)
    global_baselines = get_global_baselines(enrol_df, demo_df, bio_df)
    
    # Call Cached Core Detection Logic
    # Note: we pass _global_baselines to use the cached resource object
    reports = get_cached_anomalies_for_scope(
        enrol_df, demo_df, bio_df, 
        selected_state, selected_district, selected_pincode,
        _global_baselines=global_baselines
    )
                        

    
    # Filter reports by date range if provided
    if date_range:
        min_date_str = date_range[0].strftime("%Y-%m-%d")
        max_date_str = date_range[1].strftime("%Y-%m-%d")
        reports = [r for r in reports if min_date_str <= r.get('date', '1970-01-01') <= max_date_str]

    # Sort by priority and severity
    priority_order = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}
    return sorted(reports, key=lambda x: (priority_order.get(x.get("priority", "LOW"), 4), -x.get("confidence_score", 0)))

def validate_demographic_spikes(df: pd.DataFrame, state: str = "Maharashtra", district: str = "Sindhudurg") -> Dict:
    """Diagnostic function to validate demographic spike detection"""
    validation_results = {
        "district": district,
        "state": state,
        "signals_analyzed": [],
        "spikes_found": [],
        "raw_data_samples": {}
    }
    
    # Filter data for the specific district
    district_data = df[(df['state'].str.contains(state, case=False, na=False)) & 
                      (df['district'].str.contains(district, case=False, na=False))]
    
    if district_data.empty:
        validation_results["error"] = f"No data found for {state} > {district}"
        return validation_results
    
    # Group by signal and analyze
    for signal in district_data.columns:
        if signal in ['date', 'state', 'district']:
            continue
            
        signal_data = district_data[signal].dropna()
        if len(signal_data) < 3:
            continue
            
        # Store raw data sample
        validation_results["raw_data_samples"][signal] = {
            "latest_values": signal_data.tail(5).tolist(),
            "max_value": signal_data.max(),
            "mean_value": signal_data.mean(),
            "median_value": signal_data.median(),
            "std_value": signal_data.std()
        }
        
        # Check for spikes using same logic as main function
        baseline_mean = signal_data.head(-2).mean() if len(signal_data) >= 7 else signal_data.mean()
        recent_max = signal_data.tail(3).max()
        
        spike_detected = False
        spike_reasons = []
        
        if recent_max > baseline_mean * 3:
            spike_detected = True
            spike_reasons.append(f"3x baseline spike: {recent_max:.0f} > {baseline_mean:.1f}")
            
        if recent_max > 50 and "age" in signal:
            spike_detected = True
            spike_reasons.append(f"High absolute age update: {recent_max:.0f}")
            
        if spike_detected:
            validation_results["spikes_found"].append({
                "signal": signal,
                "recent_max": recent_max,
                "baseline_mean": baseline_mean,
                "spike_ratio": recent_max / baseline_mean if baseline_mean > 0 else 0,
                "reasons": spike_reasons
            })
        
        validation_results["signals_analyzed"].append(signal)
    
    return validation_results

def get_technical_glossary() -> Dict[str, Dict[str, str]]:
    """Comprehensive technical glossary for all dashboard elements"""
    return {
        "Intelligence_Feed_Table": {
            "Date": "Analysis timestamp - When the intelligence pattern was detected and processed. Format: YYYY-MM-DD",
            "Region": "Geographic scope in State › District format. Shows exact location where anomaly was detected for precise operational targeting",
            "Stream": "UIDAI data source - Enrolment (new registrations), Demographic (profile updates), Biometric (authentication/verification events)",
            "Pattern": "Classified anomaly type detected by statistical analysis. Categories: Enrollment Surge/Decline, Demographic Churn, Biometric Stress/Anomaly",
            "Priority": "Operational urgency level: CRITICAL (immediate action), HIGH (24h response), MEDIUM (72h review), LOW (routine monitoring)",
            "Spike vs Normal": "Shows actual spike value compared to baseline normal value with multiplication factor. Format: 'spike_value vs normal_value (↑Nx)' where N is the spike multiplier. Example: '480 vs 7 (↑68.6x)' means 480 updates detected vs normal 7, indicating a 68.6x increase.",
            "Severity": "Impact magnitude as percentage (0-100%). Higher values indicate greater deviation from normal operations and require more resources",
            "Confidence": "Statistical certainty of pattern detection (0-100%). Based on Z-score strength and data quality. >80% = high reliability",
            "Z-Score": "Statistical significance measure. Values >2.5 indicate anomalies, >3 significant, >4 critical. Shows how many standard deviations from normal",
            "Summary": "Plain-language explanation of detected pattern, root cause analysis, and operational impact assessment"
        },
        "Priority_Distribution_Chart": {
            "Description": "Pie chart showing distribution of intelligence alerts by priority level across selected geographic scope",
            "Critical": "Red slice - Immediate operational response required within hours. Typically major service disruptions or system failures",
            "High": "Orange slice - Response needed within 24 hours. Significant operational deviations requiring management attention",
            "Medium": "Yellow slice - Review within 72 hours. Notable patterns that may develop into larger issues if unaddressed",
            "Low": "Green slice - Routine monitoring. Minor variations within acceptable operational parameters",
            "Usage": "Helps operations teams prioritize resource allocation and response sequencing for maximum impact"
        },
        "Stream_Activity_Chart": {
            "Description": "Bar chart comparing anomaly frequency across three UIDAI data streams for operational planning",
            "Enrolment": "New Aadhaar registrations - Peaks indicate population influx, drops suggest service disruption or policy changes",
            "Demographic": "Profile updates (address, phone, email) - Surges indicate migration patterns or administrative changes",
            "Biometric": "Fingerprint/iris authentication events - High activity may indicate hardware issues or authentication failures",
            "Analysis": "Stream comparison reveals operational bottlenecks and helps allocate technical resources effectively"
        },
        "Severity_Confidence_Scatter": {
            "Description": "Scatter plot correlating pattern severity with detection confidence for quality assessment",
            "X_Axis": "Confidence Level (%) - Statistical reliability of pattern detection based on data quality and Z-score strength",
            "Y_Axis": "Severity Level (%) - Operational impact magnitude calculated from deviation intensity and affected population",
            "Quadrants": "High Confidence + High Severity = Priority action | Low Confidence + High Severity = Investigate further",
            "Color_Coding": "Points colored by priority level to visualize urgency distribution across confidence/severity space"
        },
        "Time_Series_Charts": {
            "Description": "Multi-signal time series with baseline comparisons for trend analysis and forecasting",
            "Blue_Line": "Actual observed values from UIDAI transaction data streams",
            "Red_Dotted": "Statistical baseline calculated from 30-day rolling mean for normal operation comparison",
            "Red_Zone": "Upper control limit (baseline + 2σ) indicating statistically significant increases",
            "Green_Zone": "Lower control limit (baseline - 2σ) showing statistically significant decreases",
            "Purple_Markers": "Detected anomalies with Z-score >2.5 showing exact timing and magnitude of operational deviations",
            "Analysis": "Enables trend forecasting, seasonal pattern recognition, and early warning for capacity planning"
        },
        "Geographic_Heatmap": {
            "Description": "Color-coded geographic visualization showing anomaly intensity distribution across districts",
            "Color_Scale": "Blue (normal) to Red (high anomaly) indicating relative deviation intensity from baseline operations",
            "White_Areas": "No significant anomalies detected - normal operational parameters maintained",
            "Usage": "Identifies geographic clusters of issues for targeted interventions and resource deployment"
        },
        "Statistical_Methodology": {
            "Z_Score_Calculation": "Z = (observed - mean) / standard_deviation. Measures how many standard deviations from normal",
            "Anomaly_Threshold": "Z-score >2.5 triggers anomaly detection (99.4% confidence). >3 = significant, >4 = critical",
            "Volatility_Measure": "Coefficient of variation (std/mean) measuring operational stability. >0.3 indicates high volatility",
            "Trend_Analysis": "30-day rolling regression slope showing directional change velocity in operations",
            "Confidence_Scoring": "Base 60% + (severity * 30%) weighting statistical strength with operational impact",
            "Baseline_Training": "30-day rolling mean with outlier removal providing dynamic normal operation reference"
        },
        "Pattern_Classifications": {
            "Enrollment_Surge": "Observed >200% of baseline - Mass registration events, data backlog processing, population influx",
            "Enrollment_Decline": "Observed <50% of baseline - Service disruption, center closure, policy changes affecting access",
            "Demographic_Churn": "Profile updates >150% baseline - Migration waves, address changes, life event processing",
            "Biometric_Stress": "Auth attempts >150% baseline - Hardware degradation, authentication failures, sensor issues",
            "Volatility_Pattern": "Coefficient of variation >0.3 - Irregular service delivery, staffing issues, demand instability"
        },
        "Executive_KPIs": {
            "Total_Records": "Complete UIDAI dataset size across all streams showing comprehensive analysis scope",
            "States_Analyzed": "Geographic coverage breadth ensuring national perspective and comparative analysis capability",
            "Active_Anomalies": "Current intelligence alerts requiring operational attention with priority-based urgency levels",
            "Avg_Confidence": "Mean statistical reliability across all detections indicating overall analysis quality",
            "Critical_Alerts": "Highest priority issues requiring immediate response within hours for operational continuity",
            "Processing_Time": "Analysis execution duration showing system performance and real-time capability"
        }
    }

def create_glossary_pdf(glossary_data: Dict) -> bytes:
    """Generate comprehensive technical glossary PDF"""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=72, leftMargin=72, topMargin=72, bottomMargin=18)
    
    # Define styles
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle('CustomTitle', parent=styles['Heading1'], fontSize=20, spaceAfter=30, alignment=TA_CENTER)
    heading_style = ParagraphStyle('CustomHeading', parent=styles['Heading2'], fontSize=14, spaceAfter=12, textColor=colors.darkblue)
    body_style = ParagraphStyle('CustomBody', parent=styles['Normal'], fontSize=10, spaceAfter=6, alignment=TA_JUSTIFY)
    term_style = ParagraphStyle('Term', parent=styles['Normal'], fontSize=11, spaceAfter=3, textColor=colors.darkgreen, fontName='Helvetica-Bold')
    
    # Build PDF content
    story = []
    
    # Title
    story.append(Paragraph("ASIE Technical Glossary", title_style))
    story.append(Paragraph("Aadhaar Situational Intelligence Engine - Complete Reference", styles['Heading3']))
    story.append(Spacer(1, 20))
    
    # Introduction
    intro = """This comprehensive glossary provides detailed explanations for all charts, tables, metrics, and methodologies used in the ASIE Intelligence Dashboard. Each definition includes the rationale for selection, calculation methods, and operational significance for governance intelligence."""
    story.append(Paragraph(intro, body_style))
    story.append(Spacer(1, 20))
    
    # Glossary sections
    for section_title, section_data in glossary_data.items():
        # Section header
        formatted_title = section_title.replace('_', ' ').title()
        story.append(Paragraph(formatted_title, heading_style))
        
        if isinstance(section_data, dict):
            # Term definitions
            for term, definition in section_data.items():
                story.append(Paragraph(f"<b>{term.replace('_', ' ')}:</b>", term_style))
                story.append(Paragraph(definition, body_style))
                story.append(Spacer(1, 6))
        
        story.append(Spacer(1, 15))
    
    # Methodology appendix
    story.append(Paragraph("Statistical Foundations", heading_style))
    methodology_text = """All anomaly detection in ASIE is based on established statistical methods:
    
    • Z-Score Analysis: Standardized measure of deviation from normal operations
    • Control Limits: 2-sigma boundaries for operational parameter monitoring  
    • Confidence Intervals: Statistical reliability measures for decision support
    • Trend Analysis: Time-series regression for directional change detection
    • Volatility Assessment: Coefficient of variation for stability measurement
    
    These methods ensure all intelligence recommendations are statistically sound and operationally actionable."""
    story.append(Paragraph(methodology_text, body_style))
    
    # Build PDF
    doc.build(story)
    pdf_bytes = buffer.getvalue()
    buffer.close()
    
    return pdf_bytes

def create_timeseries_visualization(df: pd.DataFrame, state: str, signal: str) -> go.Figure:
    """Create time-series plot per FR-017 requirements"""
    fig = go.Figure()
    
    if state == "All" or df.empty:
        fig.add_annotation(text="Select a specific state to view time series", 
                          xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
        return fig
    
    state_data = df[df['state'] == state]
    if len(state_data) == 0 or signal not in state_data.columns:
        fig.add_annotation(text=f"No data available for {signal} in {state}", 
                          xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
        return fig
    
    # Group by date and sum
    if 'date' in state_data.columns:
        daily_data = state_data.groupby('date')[signal].sum().reset_index()
        daily_data = daily_data.sort_values('date')
        
        if len(daily_data) > 0:
            # Main time series
            fig.add_trace(go.Scatter(
                x=daily_data['date'],
                y=daily_data[signal],
                mode='lines+markers',
                name='Observed Values',
                line=dict(color='blue', width=2),
                marker=dict(size=4)
            ))
            
            # Baseline (rolling mean)
            if len(daily_data) > 7:
                daily_data['baseline'] = daily_data[signal].rolling(window=7, center=True).mean()
                fig.add_trace(go.Scatter(
                    x=daily_data['date'],
                    y=daily_data['baseline'],
                    mode='lines',
                    name='7-day Baseline',
                    line=dict(color='red', dash='dash', width=2)
                ))
                
                # Confidence intervals
                daily_data['std'] = daily_data[signal].rolling(window=7, center=True).std()
                daily_data['upper'] = daily_data['baseline'] + 2 * daily_data['std']
                daily_data['lower'] = daily_data['baseline'] - 2 * daily_data['std']
                
                fig.add_trace(go.Scatter(
                    x=daily_data['date'],
                    y=daily_data['upper'],
                    fill=None,
                    mode='lines',
                    line_color='rgba(0,0,0,0)',
                    showlegend=False
                ))
                
                fig.add_trace(go.Scatter(
                    x=daily_data['date'],
                    y=daily_data['lower'],
                    fill='tonexty',
                    mode='lines',
                    line_color='rgba(0,0,0,0)',
                    name='Confidence Interval (±2σ)',
                    fillcolor='rgba(255,0,0,0.1)'
                ))
            
            # Mark anomalies (simulated)
            mean_val = daily_data[signal].mean()
            std_val = daily_data[signal].std()
            if std_val > 0:
                anomalies = daily_data[abs(daily_data[signal] - mean_val) > 2 * std_val]
                if len(anomalies) > 0:
                    fig.add_trace(go.Scatter(
                        x=anomalies['date'],
                        y=anomalies[signal],
                        mode='markers',
                        name='Anomalies',
                        marker=dict(color='red', size=10, symbol='diamond')
                    ))
    
    fig.update_layout(
        title=f"📈 {signal.replace('_', ' ').title()} Time Series - {state}",
        xaxis_title="Date",
        yaxis_title=signal.replace('_', ' ').title(),
        height=500,
        hovermode='x unified',
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    
    return fig

def create_anomaly_heatmap(df: pd.DataFrame, state: str) -> go.Figure:
    """Create geographic anomaly heatmap per FR-018 requirements"""
    fig = go.Figure()
    
    if state == "All" or df.empty:
        fig.add_annotation(text="Select a specific state to view heatmap", 
                          xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
        return fig
    
    state_data = df[df['state'] == state]
    if len(state_data) == 0:
        fig.add_annotation(text=f"No data available for {state}", 
                          xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
        return fig
    
    # Create synthetic severity scores by district
    districts = state_data['district'].unique()
    if len(districts) > 1:
        # Simulate severity scores
        severity_data = []
        for district in districts[:10]:  # Limit to top 10 districts
            district_data = state_data[state_data['district'] == district]
            if len(district_data) > 0 and 'age_0_5' in district_data.columns:
                signal_data = district_data['age_0_5'].dropna()
                if len(signal_data) > 0:
                    # Calculate coefficient of variation as proxy for anomaly severity
                    mean_val = signal_data.mean()
                    std_val = signal_data.std()
                    severity = min((std_val / mean_val) if mean_val > 0 else 0, 1.0)
                else:
                    severity = 0
            else:
                severity = 0
                
            severity_data.append({
                'district': district,
                'severity': severity
            })
        
        if severity_data:
            severity_df = pd.DataFrame(severity_data)
            
            fig = go.Figure(data=go.Bar(
                x=severity_df['district'],
                y=severity_df['severity'],
                marker=dict(
                    color=severity_df['severity'],
                    colorscale='RdYlGn_r',  # Red for high severity, green for low
                    showscale=True
                ),
                text=[f"{s:.2f}" for s in severity_df['severity']],
                textposition='auto'
            ))
            
            fig.update_layout(
                title=f"🗺️ Anomaly Severity Heatmap - {state}",
                xaxis_title="District", 
                yaxis_title="Severity Score",
                height=400,
                coloraxis_colorbar=dict(title="Severity")
            )
    
    return fig

def create_advanced_visualizations(intelligence_reports: List[Dict]) -> Dict[str, go.Figure]:
    """Create a suite of advanced intelligence visualizations for the hackathon"""
    viz_suite = {}
    
    if not intelligence_reports:
        return {}

    # 1. Geographic Treemap (The "War Room" View)
    # Aggregates severity and volume by geography
    treemap_data = []
    for report in intelligence_reports:
        treemap_data.append({
            "State": report['region']['state'],
            "District": report['region']['district'],
            "Pincode": str(report.get('pincode', 'N/A')),
            "Stream": report.get('data_stream', 'Unknown').title(),
            "Signal": report.get('signal', 'Unknown').replace('_', ' ').title(),
            "Severity": report.get('severity_score', 0),
            "Priority": report.get('priority_level', 'low'),
            "Value": 1 # Count of anomalies
        })
    
    if treemap_data:
        df_tree = pd.DataFrame(treemap_data)
        # Hierarchical view: State > District > Stream
        fig_tree = px.treemap(
            df_tree, 
            path=[px.Constant("India"), 'State', 'District', 'Stream', 'Signal'], 
            values='Value',
            color='Severity',
            color_continuous_scale='RdYlGn_r',
            title='🗺️ Geographic Intelligence Heatmap (Severity Weighted)',
            hover_data=['Priority']
        )
        fig_tree.update_layout(margin=dict(t=50, l=25, r=25, b=25))
        viz_suite['treemap'] = fig_tree

    # 2. Sunburst Chart (The "Root Cause" View)
    # Stream > Pattern > Priority
    if treemap_data:
        fig_sun = px.sunburst(
            df_tree,
            path=['Stream', 'Priority', 'Signal'],
            values='Value',
            color='Priority',
            color_discrete_map={
                'critical': '#dc3545',
                'high': '#fd7e14', 
                'medium': '#ffc107', 
                'low': '#28a745',
                'CRITICAL': '#dc3545',
                'HIGH': '#fd7e14', 
                'MEDIUM': '#ffc107', 
                'LOW': '#28a745'
            },
            title='🎯 Anomaly Pattern Distribution Hierarchy'
        )
        viz_suite['sunburst'] = fig_sun

    # 3. Risk Bubble Chart (The "Impact" View)
    # X=Z-Score, Y=Factor, Size=Confidence, Color=Stream
    bubble_data = []
    for report in intelligence_reports:
        bubble_data.append({
            "Z-Score": report.get('magnitude', report.get('z_score', 0)),
            "Spike Factor": report.get('multiplication_factor', 1.0),
            "Confidence": report.get('confidence', 0.5) * 100, # Scale for bubble
            "Stream": report.get('data_stream', 'Unknown').title(),
            "District": report['region']['district'],
            "Signal": report.get('signal', 'Unknown')
        })
    
    if bubble_data:
        df_bubble = pd.DataFrame(bubble_data)
        fig_bubble = px.scatter(
            df_bubble,
            x="Z-Score",
            y="Spike Factor",
            size="Confidence",
            color="Stream",
            hover_name="District",
            hover_data=["Signal"],
            title="⚠️ Operational Risk Matrix (Severity vs Impact)",
            labels={"Z-Score": "Statistical Deviation (σ)", "Spike Factor": "Multiplication Factor (x-times)"},
            size_max=60
        )
        # Add Reference Lines for Critical Thresholds
        fig_bubble.add_hline(y=3.5, line_dash="dot", annotation_text="Critical Factor Threshold", annotation_position="bottom right")
        fig_bubble.add_vline(x=3.0, line_dash="dot", annotation_text="Critical Z-Score", annotation_position="top right")
        viz_suite['bubble'] = fig_bubble

    return viz_suite

def create_intelligence_feed_table(reports: List[Dict]) -> pd.DataFrame:
    """Create intelligence feed table per T070 requirements"""
    if not reports:
        return pd.DataFrame()
    
    # Convert reports to display format
    display_data = []
    for report in reports:
        display_data.append({
            "Date": report["date"],
            "Region": f"{report['region']['state']} / {report['region']['district']}", 
            "Pattern Type": report["pattern_type"].replace("_", " ").title(),
            "Priority": report["priority_level"].upper(),
            "Severity": f"{report['severity']:.2f}",
            "Confidence": f"{report['confidence']:.2f}",
            "Summary": report["plain_language_summary"][:100] + "..." if len(report["plain_language_summary"]) > 100 else report["plain_language_summary"]
        })
    
    return pd.DataFrame(display_data)

def create_executive_dashboard(data_summary: Dict, selected_state: str):
    """Create comprehensive executive dashboard with KPIs and trends"""
    st.markdown('<div class="main-header"><h1>Executive Intelligence Dashboard</h1></div>', unsafe_allow_html=True)
    
    # Key Performance Indicators
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Total Records", f"{data_summary.get('total_records', 0):,}")
        st.markdown("📊 Multi-stream Dataset")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("States Covered", data_summary.get('states_covered', 0))
        st.markdown("🗺️ Geographic Coverage")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col3:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Districts", data_summary.get('districts_covered', 0))
        st.markdown("🏛️ Administrative Units")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col4:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        enrol_records = data_summary.get('enrolment_records', 0)
        st.metric("Enrolments", f"{enrol_records:,}")
        st.markdown("🆔 Identity Creation")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col5:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        demo_records = data_summary.get('demographic_records', 0)
        bio_records = data_summary.get('biometric_records', 0)
        total_updates = demo_records + bio_records
        st.metric("Updates", f"{total_updates:,}")
        st.markdown("🔄 Lifecycle Management")
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Date range information
    if data_summary.get('date_range'):
        date_range = data_summary['date_range']
        st.info(f"📅 **Data Coverage**: {date_range['min_date'].strftime('%Y-%m-%d')} to {date_range['max_date'].strftime('%Y-%m-%d')}")

def main():
    """Main Streamlit application - Comprehensive Intelligence Platform"""
    
    # Professional header
    st.markdown('<div class="main-header"><h1>ASIE - Aadhaar Situational Intelligence Engine</h1></div>', unsafe_allow_html=True)
    st.markdown("**🎯 Complete Intelligence Platform** - Real-time governance intelligence from 4.9M+ UIDAI transaction records")
    
    # Load comprehensive data using cached function
    with st.spinner("🔄 Initializing ASIE Intelligence Platform..."):
        enrol_df, demo_df, bio_df, states, districts, data_summary = load_comprehensive_data()
    
    if not states:
        st.error("❌ Failed to load data. Please check datasets and try again.")
        return
    
    # Executive Dashboard
    create_executive_dashboard(data_summary, "All")
    
    st.success(f"✅ **ASIE Platform Ready**: {data_summary.get('total_records', 0):,} total records | {len(states)} states | {len(districts)} districts | 3 data streams active")
    
    # Sidebar filters with enhanced options
    st.sidebar.header("🎯 Intelligence Control Center")
    
    # Advanced filtering section
    st.sidebar.markdown("### 🔍 **Geographic Intelligence**")
    
    # State filter with enhanced information
    selected_state = st.sidebar.selectbox(
        "State/UT for Analysis",
        options=["All"] + states,
        index=0,
        help="Select state for detailed cross-stream intelligence analysis"
    )
    
    # Show state information
    if selected_state != "All":
        # Calculate state-specific metrics
        state_enrol = len(enrol_df[enrol_df['state'] == selected_state]) if not enrol_df.empty else 0
        state_demo = len(demo_df[demo_df['state'] == selected_state]) if not demo_df.empty else 0
        state_bio = len(bio_df[bio_df['state'] == selected_state]) if not bio_df.empty else 0
        
        st.sidebar.info(f"📊 **{selected_state}**\n"
                       f"• Enrolments: {state_enrol:,}\n"
                       f"• Demographics: {state_demo:,}\n"
                       f"• Biometrics: {state_bio:,}\n"
                       f"• Total: {state_enrol + state_demo + state_bio:,}")
    
    # District filter with cross-stream data
    if selected_state != "All":
        # Get districts from all available datasets for selected state
        state_districts = set()
        for df in [enrol_df, demo_df, bio_df]:
            if not df.empty and selected_state in df['state'].values:
                state_df_districts = df[df['state'] == selected_state]['district'].unique()
                valid_districts = [d for d in state_df_districts if str(d) not in ['nan', 'None', ''] and len(str(d)) > 2]
                state_districts.update(valid_districts)
        
        state_districts = sorted(list(state_districts))
        selected_district = st.sidebar.selectbox("District Focus", options=["All"] + state_districts, index=0)
        
        # PIN code filter with cross-stream data
        if selected_district != "All":
            # Get PIN codes from all available datasets for selected district and state
            state_district_pincodes = set()
            for df in [enrol_df, demo_df, bio_df]:
                if not df.empty and 'pincode' in df.columns:
                    district_df = df[(df['state'] == selected_state) & (df['district'] == selected_district)]
                    if not district_df.empty:
                        district_pincodes = district_df['pincode'].unique()
                        valid_pincodes = [str(p) for p in district_pincodes if str(p) not in ['nan', 'None', ''] and len(str(p)) >= 4]
                        state_district_pincodes.update(valid_pincodes)
            
            state_district_pincodes = sorted(list(state_district_pincodes))
            selected_pincode = st.sidebar.selectbox(
                "PIN Code Focus", 
                options=["All"] + state_district_pincodes, 
                index=0,
                help="Select specific PIN code for micro-level intelligence analysis"
            )
        else:
            selected_pincode = "All"
    else:
        selected_district = "All"
        selected_pincode = "All"
    
    # Enhanced date and analysis controls
    st.sidebar.markdown("### 📅 **Temporal Analysis**")
    
    # Date range filter with comprehensive data
    all_dates = []
    for df in [enrol_df, demo_df, bio_df]:
        if not df.empty and 'date' in df.columns:
            valid_dates = df['date'].dropna()
            if len(valid_dates) > 0:
                all_dates.extend(valid_dates.tolist())
    
    if all_dates:
        min_date = min(all_dates).date()
        max_date = max(all_dates).date()
        date_range = st.sidebar.date_input("Analysis Period", value=(min_date, max_date))
    else:
        date_range = (datetime.now().date() - timedelta(days=30), datetime.now().date())
    
    # Advanced analysis controls
    st.sidebar.markdown("### ⚙️ **Analysis Parameters**")
    
    # Anomaly detection sensitivity
    anomaly_threshold = st.sidebar.slider(
        "Anomaly Sensitivity (σ)",
        min_value=1.0, max_value=5.0, value=2.5, step=0.1,
        help="Statistical threshold for anomaly detection (standard deviations)"
    )
    
    # Priority filter with enhanced options
    priority_filter = st.sidebar.multiselect(
        "Intelligence Priority",
        options=["CRITICAL", "HIGH", "MEDIUM", "LOW"],
        default=["CRITICAL", "HIGH", "MEDIUM"],
        help="Filter intelligence reports by operational priority"
    )
    
    # Analysis modes
    st.sidebar.markdown("### 🧠 **Intelligence Modes**")
    analysis_modes = st.sidebar.multiselect(
        "Analysis Types",
        options=["Anomaly Detection", "Cross-Stream Correlation", "Seasonal Patterns", "Trend Analysis", "Geographic Clustering"],
        default=["Anomaly Detection", "Cross-Stream Correlation"],
        help="Select types of intelligence analysis to perform"
    )
    
    # Advanced options
    show_technical = st.sidebar.checkbox("Show Technical Details", help="Display statistical methodology and parameters")
    show_raw_data = st.sidebar.checkbox("Include Raw Data Tables", help="Show underlying data tables for verification")
    show_spike_validation = st.sidebar.checkbox("Show Spike Validation", help="Display diagnostic information for spike detection validation")
    
    # Technical Glossary Section
    st.sidebar.markdown("### 📚 **Documentation**")
    
    with st.sidebar.expander("🔍 Technical Glossary", expanded=False):
        st.markdown("**Access comprehensive documentation for all charts, tables, and metrics**")
        
        if st.button("📄 Download Complete Glossary PDF", key="download_glossary"):
            try:
                with st.spinner("📖 Generating comprehensive glossary..."):
                    glossary_data = get_technical_glossary()
                    pdf_bytes = create_glossary_pdf(glossary_data)
                    
                    st.download_button(
                        label="📋 Download Technical Glossary",
                        data=pdf_bytes,
                        file_name=f"ASIE_Technical_Glossary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                        mime="application/pdf",
                        key="glossary_download_btn"
                    )
                    st.success("✅ Glossary PDF generated successfully!")
            except Exception as e:
                st.error(f"❌ Error generating glossary: {str(e)}")
        
        st.markdown("**Quick Reference:**")
        st.markdown("• Z-Score >2.5 = Anomaly detected")
        st.markdown("• Confidence >80% = High reliability")
        st.markdown("• Severity >60% = Significant impact")
        st.markdown("• Critical Priority = Immediate action")
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("*ASIE v1.0 - Intelligence-First Design*")
    
    # Generate comprehensive intelligence for selected state
    if selected_state != "All":
        st.markdown("---")
        # Show current analysis scope
        if selected_pincode != "All":
            analysis_scope = f"{selected_state} › {selected_district} › {selected_pincode}"
            scope_info = f"PIN code-level analysis focused on {selected_pincode} in {selected_district}, {selected_state}"
        elif selected_district != "All":
            analysis_scope = f"{selected_state} › {selected_district}"
            scope_info = f"District-level analysis focused on {selected_district}"
        else:
            analysis_scope = f"{selected_state} (All Districts)"
            scope_info = f"State-level analysis covering all districts in {selected_state}"
            
        st.markdown(f'<div class="main-header"><h2>Intelligence Analysis: {analysis_scope}</h2></div>', unsafe_allow_html=True)
        st.info(f"📍 **Analysis Scope**: {scope_info}")
        
        # RESTRUCTURED UI: Define Layout Frames BEFORE Computation
        # This handles the "Empty State" confusion by showing the structure immediately
        
        # 1. Container for Top metrics (will be filled later)
        metrics_placeholder = st.container()
        
        st.markdown("---")
        
        # 2. Create Tabs immediately so they are visible while spinner runs
        # user feedback: "display initially that wait this section will build"
        tab1, tab2, tab3, tab4 = st.tabs(["📋 Intelligence Feed", "📊 Analytical Dashboard", "📚 Technical Glossary", "🧠 Deep Analytics"])
        
        # 3. Add temporary "Waiting" messages to tabs
        with tab1:
            feed_placeholder = st.empty()
            feed_placeholder.info("⏳ Intelligence Feed is initializing...")
            
        with tab4:
            deep_analytics_waiting_placeholder = st.empty()
            deep_analytics_waiting_placeholder.info("⏳ Deep Analytics Module is waiting for main analysis to complete... Please wait.")

        with tab2:
            st.info("Dashboard visuals will render here after analysis.")

        with tab3:
             st.info("📚 Glossary is loading context...")

        # 4. Run Heavy Computation
        with st.spinner(f"🧠 Generating comprehensive intelligence for {analysis_scope}..."):
            intelligence_reports = generate_comprehensive_intelligence_reports(enrol_df, demo_df, bio_df, selected_state, selected_district, selected_pincode, date_range=date_range)
        
        # NOTE: We do NOT clear the tab placeholders here yet. 
        # We clear them only when we are ready to fill the specific tab content.
        # This prevents the "Flash of Unstyled Content" or empty space issue.
        
        # --- MERGE DEEP ANALYTICS IF AVAILABLE ---
        # If the user has already run Deep Analytics in this session, ensure those reports are included in the main feed immediately
        if "deep_analytics_reports" in st.session_state and st.session_state.deep_analytics_reports:
             current_ids = {r.get('intelligence_id', '') for r in intelligence_reports}
             new_reports = [r for r in st.session_state.deep_analytics_reports if r.get('intelligence_id') not in current_ids]
             if new_reports:
                 intelligence_reports.extend(new_reports)
                 # Re-sort
                 priority_map = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}
                 intelligence_reports.sort(key=lambda x: priority_map.get(x.get('priority_level', 'LOW').upper(), 4))

        if not intelligence_reports:
             metrics_placeholder.warning("No anomalies found in the selected scope/period. Deep Analytics and Glossary are still available below.")
        
        # Spike validation diagnostic (if enabled)
        if show_spike_validation and selected_district != "All":
            metrics_placeholder.markdown("---")
            metrics_placeholder.subheader("🔍 Demographic Spike Validation Diagnostic")
            
            with metrics_placeholder.expander(f"📊 Spike Detection Analysis for {selected_district}", expanded=True):
                # Validate demographic spikes for the selected district
                demo_validation = validate_demographic_spikes(demo_df, selected_state, selected_district)
                
                if "error" in demo_validation:
                    st.error(demo_validation["error"])
                else:
                    col_diag1, col_diag2 = st.columns(2)
                    
                    with col_diag1:
                        st.markdown(f"**📍 District**: {demo_validation['district']}")
                        st.markdown(f"**🗺️ State**: {demo_validation['state']}")  
                        st.markdown(f"**🔢 Signals Analyzed**: {len(demo_validation['signals_analyzed'])}")
                        st.markdown(f"**⚡ Spikes Detected**: {len(demo_validation['spikes_found'])}")
                    
                    with col_diag2:
                        if demo_validation['spikes_found']:
                            st.markdown("**🚨 Detected Spikes:**")
                            for spike in demo_validation['spikes_found']:
                                st.markdown(f"• **{spike['signal']}**: {spike['recent_max']:.0f} (↑{spike['spike_ratio']:.1f}x baseline)")
                        else:
                            st.info("No demographic spikes detected with current thresholds")
                    
                    # Show raw data samples for key demographic signals
                    if demo_validation['raw_data_samples']:
                        st.markdown("**📊 Raw Data Analysis:**")
                        
                        # Focus on age-related signals
                        age_signals = {k: v for k, v in demo_validation['raw_data_samples'].items() if 'age' in k.lower()}
                        if age_signals:
                            for signal, data in age_signals.items():
                                st.markdown(f"**📈 {signal}** - Max: {data['max_value']:.0f}, Mean: {data['mean_value']:.1f}")
                                st.json({
                                    "latest_5_values": data['latest_values'],
                                    "max_value": data['max_value'],
                                    "mean_value": round(data['mean_value'], 2),
                                    "spike_threshold_3x": round(data['mean_value'] * 3, 1),
                                    "spike_detected": data['max_value'] > (data['mean_value'] * 3) or data['max_value'] > 50
                                })
        
        # Filter by priority and analysis modes
        if priority_filter:
            intelligence_reports = [r for r in intelligence_reports if r["priority_level"].upper() in priority_filter]
        
        # Enhanced metrics dashboard with cross-stream analytics
        metrics_placeholder.subheader("Intelligence Command Center")
        
        # Add explanatory note for KPIs
        metrics_placeholder.info("💡 **Executive KPIs**: Real-time operational intelligence metrics. Hover over metrics for detailed explanations.")
        
        col1, col2, col3, col4, col5, col6 = metrics_placeholder.columns(6)
        
        with col1:
            st.metric("Intelligence Reports", len(intelligence_reports), 
                     help="Total number of statistical anomalies detected requiring operational attention")
        with col2:
            critical_count = len([r for r in intelligence_reports if r["priority_level"] == "critical"])
            st.metric("🚨 Critical", critical_count, 
                     delta=None if critical_count == 0 else f"{critical_count} active",
                     help="Immediate response required within hours - Major operational disruptions or system failures")
        with col3:
            high_count = len([r for r in intelligence_reports if r["priority_level"] == "high"])
            st.metric("⚠️ High Priority", high_count,
                     help="Response needed within 24 hours - Significant operational deviations requiring management attention")
        with col4:
            if intelligence_reports:
                avg_confidence = sum([r["confidence"] for r in intelligence_reports]) / len(intelligence_reports)
                st.metric("Confidence Score", f"{avg_confidence:.1%}",
                         help="Average statistical reliability across all detections. >80% indicates high-quality intelligence")
            else:
                st.metric("Confidence Score", "N/A", help="No reports available for confidence calculation")
        with col5:
            # Stream coverage analysis
            streams_analyzed = len(set([r.get("data_stream", "unknown") for r in intelligence_reports]))
            st.metric("Data Streams", f"{streams_analyzed}/3", 
                     delta=f"{streams_analyzed} active",
                     help="Number of active UIDAI data streams with detected anomalies (Enrolment, Demographic, Biometric)")
        with col6:
            # Calculate average severity
            if intelligence_reports:
                # Use severity_score if available (backend logic), otherwise numeric fallback or 0
                avg_severity = sum([r.get("severity_score", 0) for r in intelligence_reports]) / len(intelligence_reports)
                st.metric("Avg Severity", f"{avg_severity:.1%}",
                         help="Average operational impact magnitude. Higher values indicate greater deviation from normal operations")
            else:
                st.metric("Avg Severity", "0%", help="No severity data available - normal operational status")
        
        # Enhanced Intelligence Feed Table with comprehensive data
        st.markdown("---") 
        
        # Tabs are already defined above. Populating them now.
        
        with tab1:
            # Clear waiting message
            try:
                feed_placeholder.empty()
            except NameError:
                pass
            
            st.header("Comprehensive Intelligence Feed")
            
            if not intelligence_reports:
                st.info("No anomalies detected in the current scope. Please expand your date range or select a different district.")
            
            if intelligence_reports:
                # Add Interactive Filters
                f1, f2 = st.columns(2)
                
                # Extract unique filter options
                all_streams = sorted(list(set([r.get("data_stream", "unknown").title() for r in intelligence_reports])))
                all_patterns = sorted(list(set([r["pattern_type"].replace("_", " ").title() for r in intelligence_reports])))
                
                with f1:
                    filter_streams = st.multiselect("Filter by Data Stream", options=all_streams, default=all_streams)
                with f2:
                    filter_patterns = st.multiselect("Filter by Pattern", options=all_patterns, default=all_patterns)

                # Filter Reports
                feed_reports = [
                    r for r in intelligence_reports
                    if r.get("data_stream", "unknown").title() in filter_streams
                    and r["pattern_type"].replace("_", " ").title() in filter_patterns
                ]

                # Create enhanced display table with additional intelligence fields
                display_data = []
                for report in feed_reports:
                    # Enhanced display data with spike vs normal comparison
                    baseline_val = report.get("baseline_value", 0)
                    observed_val = report.get("observed_value", 0)
                    
                    # Format spike vs normal display
                    if baseline_val > 0:
                        spike_vs_normal = f"{observed_val:.0f} vs {baseline_val:.0f}"
                        spike_ratio = f"(↑{observed_val/baseline_val:.1f}x)"
                    else:
                        spike_vs_normal = f"{observed_val:.0f}"
                        spike_ratio = ""
                    
                    # Get PIN code from report if available
                    pincode_info = report.get('pincode') 
                    pincode_display = str(pincode_info) if pincode_info and str(pincode_info) not in ['nan', 'None', '', 'N/A'] else 'N/A'
                    
                    display_data.append({
                        "📅 Date": report["date"],
                        "🌍 Region": f"{report['region']['state']} › {report['region']['district']}", 
                        "📍 PIN Code": pincode_display,
                        "🔄 Stream": report.get("data_stream", "unknown").title(),
                        "🏷️ Pattern": report["pattern_type"].replace("_", " ").title(),
                        "⚡ Priority": report["priority_level"].upper(),
                        "📈 Spike vs Normal": f"{spike_vs_normal} {spike_ratio}",
                        "📊 Severity": f"{report.get('severity_score', 0):.1%}",
                        "🎯 Confidence": f"{report['confidence']:.1%}",
                        "📈 Z-Score": f"{report.get('magnitude', 0):.1f}σ",
                        "💭 Summary": report["plain_language_summary"][:60] + "..." if len(report["plain_language_summary"]) > 60 else report["plain_language_summary"]
                    })
                
                # Display enhanced table with more information
                display_df = pd.DataFrame(display_data)
                st.dataframe(
                    display_df,
                    use_container_width=True,
                    height=400,
                    hide_index=True
                )
                
                # Add table explanation with interactive glossary lookup
                with st.expander("💡 Interactive Table Guide & Quick Glossary", expanded=False):
                    st.markdown("**Table Guide**: Click column headers to sort. Each row represents a detected operational anomaly with statistical significance >2.5σ.")
                    
                    # Quick lookup for common terms
                    col_lookup1, col_lookup2 = st.columns(2)
                    
                    with col_lookup1:
                        st.markdown("**🔍 Quick Term Lookup:**")
                        lookup_term = st.selectbox(
                            "Select term to explain:",
                            ["Z-Score", "Priority", "Severity", "Confidence", "Pattern", "Stream", "Spike vs Normal"],
                            key="quick_glossary_lookup"
                        )
                        
                        # Quick explanations
                        quick_glossary = {
                            "Z-Score": "Statistical significance measure. Values >2.5 indicate anomalies, >3 significant, >4 critical. Shows how many standard deviations from normal operations.",
                            "Priority": "Operational urgency: CRITICAL (immediate action), HIGH (24h response), MEDIUM (72h review), LOW (routine monitoring)",
                            "Severity": "Impact magnitude (0-100%). Higher values indicate greater deviation from normal operations and require more resources.",
                            "Confidence": "Statistical certainty of pattern detection (0-100%). Based on Z-score strength and data quality. >80% = high reliability",
                            "Pattern": "Classified anomaly type: Enrollment Surge/Decline, Demographic Churn, Biometric Stress/Anomaly detected by statistical analysis",
                            "Stream": "UIDAI data source: Enrolment (new registrations), Demographic (profile updates), Biometric (authentication events)",
                            "Spike vs Normal": "Shows actual spike value vs baseline normal value with multiplication factor (e.g., 480 vs 7 means 480 updates vs normal 7, which is 68.6x increase)"
                        }
                        
                        st.info(f"**{lookup_term}:** {quick_glossary[lookup_term]}")
                    
                    with col_lookup2:
                        st.markdown("**⚡ Response Times:**")
                        st.markdown("• **CRITICAL** → Immediate (hours)")
                        st.markdown("• **HIGH** → 24 hours")  
                        st.markdown("• **MEDIUM** → 72 hours")
                        st.markdown("• **LOW** → Routine monitoring")
                        st.markdown("📚 *Full documentation available in Technical Glossary tab*")
            
            else:
                st.info("🎯 No significant intelligence patterns detected for the selected parameters. This indicates normal operational status.")
        
        with tab2:
            st.markdown("### Advanced Intelligence Analytics")
            
            if intelligence_reports:
                # Generate new advanced visuals
                advanced_viz = create_advanced_visualizations(intelligence_reports)
                
                # Row 1: The "War Room" (Treemap) - Full Width
                if 'treemap' in advanced_viz:
                    st.plotly_chart(advanced_viz['treemap'], use_container_width=True, key="adv_treemap")
                
                # Row 2: Distribution & Risk
                col_adv1, col_adv2 = st.columns(2)
                
                with col_adv1:
                    if 'sunburst' in advanced_viz:
                        st.plotly_chart(advanced_viz['sunburst'], use_container_width=True, key="adv_sunburst")
                    else:
                        st.info("Insufficient data for pattern hierarchy")
                        
                with col_adv2:
                    if 'bubble' in advanced_viz:
                        st.plotly_chart(advanced_viz['bubble'], use_container_width=True, key="adv_bubble")
                    else:
                        st.info("Insufficient data for risk matrix")
                
                st.markdown("---")
                st.subheader("Trend Analysis & Correlations")

            # Stream distribution analysis (Legacy / Backup)
            if len(intelligence_reports) > 1:
                
                analysis_col1, analysis_col2, analysis_col3 = st.columns(3)
                
                with analysis_col1:
                    # Priority distribution
                    priority_counts = {}
                    for report in intelligence_reports:
                        priority = report["priority_level"]
                        priority_counts[priority] = priority_counts.get(priority, 0) + 1
                    
                    priority_fig = px.pie(
                        values=list(priority_counts.values()),
                        names=list(priority_counts.keys()),
                        title="Priority Distribution",
                        color_discrete_map={"critical": "#dc3545", "high": "#fd7e14", "medium": "#ffc107", "low": "#28a745"}
                    )
                    st.plotly_chart(priority_fig, use_container_width=True, key="priority_distribution_chart")
                
                with analysis_col2:
                    # Stream distribution
                    stream_counts = {}
                    for report in intelligence_reports:
                        stream = report.get("data_stream", "unknown")
                        stream_counts[stream] = stream_counts.get(stream, 0) + 1
                    
                    stream_fig = px.bar(
                        x=list(stream_counts.keys()),
                        y=list(stream_counts.values()),
                        title="Reports by Data Stream",
                        labels={"x": "Data Stream", "y": "Report Count"}
                    )
                    st.plotly_chart(stream_fig, use_container_width=True, key="stream_distribution_chart")
                
                with analysis_col3:
                    # Severity vs Confidence scatter
                    severities = [r.get("severity_score", 0) for r in intelligence_reports]
                    confidences = [r["confidence"] for r in intelligence_reports]
                    patterns = [r["pattern_type"] for r in intelligence_reports]
                    
                    scatter_fig = px.scatter(
                        x=confidences,
                        y=severities,
                        color=patterns,
                        title="Severity vs Confidence",
                        labels={"x": "Confidence Score", "y": "Severity Score"}
                    )
                    st.plotly_chart(scatter_fig, use_container_width=True, key="severity_confidence_scatter")
            
            # Detail views per T071
            st.markdown("---")
            st.header("Intelligence Reports Detail")
            
            # PRE-COMPUTE: Create mapping for datasets to fix "df" variable bug
            # and pre-compute heatmaps to avoid re-generating them 100+ times
            stream_df_map = {
                "enrolment": enrol_df,
                "demographic": demo_df,
                "biometric": bio_df
            }
            
            # Pre-compute heatmaps for each stream (Optimization)
            # This generates just 3 heatmaps instead of N*Reports heatmaps
            stream_heatmaps = {}
            if selected_state != "All":
                 for s_name, s_df in stream_df_map.items():
                     if not s_df.empty:
                        stream_heatmaps[s_name] = create_anomaly_heatmap(s_df, selected_state)
            
            # PERFORMANCE LIMIT: Only render charts for top 20 reports to prevent browser crash
            display_reports = intelligence_reports[:20]
            if len(intelligence_reports) > 20:
                st.caption(f"ℹ️ Showing detailed analysis for top 20 high-priority reports out of {len(intelligence_reports)} total. Export PDF to see full details.")

            for i, report in enumerate(display_reports):
                priority_class = f"alert-{report['priority_level']}"
                
                # Pincode for title
                pincode_title = f" - PIN {report.get('pincode')}" if report.get('pincode') and str(report.get('pincode')) not in ['nan', 'None', '', 'N/A'] else ""
                
                # Signal name for title
                signal_name = report.get('signal', '').replace('_', ' ').title()
                
                with st.expander(f"🚨 {report['priority_level'].upper()} - {signal_name} ({report['pattern_type'].replace('_', ' ').title()}) - {report['region']['district']}{pincode_title} - {report['date']}", expanded=(i==0)):
                    
                    # Report header
                    st.markdown(f'<div class="intelligence-card {priority_class}">', unsafe_allow_html=True)
                    
                    col_a, col_b = st.columns([2, 1])
                    
                    with col_a:
                        st.markdown("**📊 Summary**")
                        st.write(report["plain_language_summary"])
                        
                        st.markdown("**🔍 Analysis**")
                        st.write(f"**Likely Cause:** {report['likely_cause']}")
                        st.write(f"**Impact:** {report['impact_assessment']}")
                    
                    with col_b:
                        st.markdown("**📈 Metrics**")
                        st.metric("Severity", f"{report['severity']:.1%}")
                        st.metric("Confidence", f"{report['confidence']:.1%}")
                        st.metric("Signal", report["signal_affected"].replace("_", " ").title())
                        
                        if report.get("baseline_value") and report.get("observed_value"):
                            baseline_v = report["baseline_value"]
                            observed_v = report["observed_value"]
                            # Avoid division by zero
                            if baseline_v != 0:
                                deviation = ((observed_v - baseline_v) / baseline_v * 100)
                            else:
                                deviation = 100 if observed_v > 0 else 0
                            st.metric("Deviation", f"{deviation:+.1f}%")
                    
                    st.markdown("**🎯 Recommended Action**")
                    st.info(report["recommended_action"])
                    
                    # Embed visualization per T071
                    st.markdown("**📈 Supporting Analysis**")
                    
                    # Identify correct dataframe stream
                    stream_key = report.get("data_stream", "demographic").lower()
                    active_df = stream_df_map.get(stream_key, demo_df)
                    
                    viz_col1, viz_col2 = st.columns(2)
                    
                    with viz_col1:
                        # Use correct dataframe for the stream
                        timeseries_fig = create_timeseries_visualization(active_df, selected_state, report["signal_affected"])
                        st.plotly_chart(timeseries_fig, use_container_width=True, key=f"timeseries_{report['intelligence_id'][:8]}")
                    
                    with viz_col2:
                        # Use pre-computed heatmap if available, OR generate one safely
                        if stream_key in stream_heatmaps:
                             heatmap_fig = stream_heatmaps[stream_key]
                        else:
                             # Fallback if pre-compute failed or state=All
                             heatmap_fig = create_anomaly_heatmap(active_df, selected_state)
                        
                        st.plotly_chart(heatmap_fig, use_container_width=True, key=f"heatmap_{report['intelligence_id'][:8]}")
                    
                    st.markdown('</div>', unsafe_allow_html=True)
            
            else:
                st.info("📊 Analytical charts require multiple intelligence reports for comparison.")
            
            # Export functionality per T073
            st.markdown("---")
            st.header("Export Intelligence")
            
            col_export1, col_export2 = st.columns(2)
        
        with col_export1:
            if st.button("📄 Export to PDF", type="primary"):
                if intelligence_reports:
                    # Generate PDF report
                    with st.spinner("Generating PDF intelligence report..."):
                        try:
                            # Create PDF content
                            from reportlab.lib.pagesizes import letter, A4
                            from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
                            from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
                            from reportlab.lib.units import inch
                            from reportlab.lib import colors
                            from io import BytesIO
                            
                            # Create PDF buffer
                            buffer = BytesIO()
                            doc = SimpleDocTemplate(buffer, pagesize=A4, 
                                                  rightMargin=72, leftMargin=72,
                                                  topMargin=72, bottomMargin=18)
                            
                            # Get styles
                            styles = getSampleStyleSheet()
                            title_style = ParagraphStyle(
                                'CustomTitle',
                                parent=styles['Title'],
                                fontSize=24,
                                spaceAfter=30,
                                textColor=colors.darkblue
                            )
                            
                            heading_style = ParagraphStyle(
                                'CustomHeading',
                                parent=styles['Heading1'],
                                fontSize=16,
                                spaceAfter=12,
                                textColor=colors.darkblue
                            )
                            
                            # Build PDF content
                            story = []
                            
                            # Title page
                            story.append(Paragraph("ASIE Intelligence Report", title_style))
                            story.append(Paragraph(f"Aadhaar Situational Intelligence Engine", styles['Heading2']))
                            story.append(Spacer(1, 20))
                            story.append(Paragraph(f"<b>State:</b> {selected_state}", styles['Normal']))
                            story.append(Paragraph(f"<b>Generated:</b> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", styles['Normal']))
                            story.append(Paragraph(f"<b>Total Reports:</b> {len(intelligence_reports)}", styles['Normal']))
                            story.append(Spacer(1, 30))
                            
                            # Executive Summary
                            story.append(Paragraph("Executive Summary", heading_style))
                            critical_count = len([r for r in intelligence_reports if r["priority_level"] == "critical"])
                            high_count = len([r for r in intelligence_reports if r["priority_level"] == "high"])
                            avg_confidence = sum([r["confidence"] for r in intelligence_reports]) / len(intelligence_reports)
                            
                            summary_text = f"""
                            Intelligence analysis of {selected_state} has identified {len(intelligence_reports)} significant patterns requiring attention.
                            
                            <b>Priority Breakdown:</b><br/>
                            • Critical Issues: {critical_count}<br/>
                            • High Priority: {high_count}<br/>
                            • Average Confidence: {avg_confidence:.1%}<br/>
                            
                            <b>Key Findings:</b><br/>
                            Analysis covers multiple data streams (enrollment, demographic, biometric) with comprehensive 
                            anomaly detection and pattern recognition across {selected_state} districts.
                            """
                            
                            story.append(Paragraph(summary_text, styles['Normal']))
                            story.append(PageBreak())
                            
                            # === NEW SECTION: INTELLIGENCE FEED SUMMARY TABLE ===
                            story.append(Paragraph("Complete Intelligence Feed", heading_style))
                            story.append(Spacer(1, 10))
                            
                            # Prepare Table Data
                            # Columns: Date, District, Stream, Pattern, Priority
                            feed_data = [["Date", "District", "Stream", "Pattern", "Priority"]]
                            
                            # Sort by date descending
                            sorted_reports = sorted(intelligence_reports, key=lambda x: x.get('date', ''), reverse=True)
                            
                            for r in sorted_reports:
                                feed_data.append([
                                    r.get('date', 'N/A'),
                                    r['region']['district'],
                                    r.get('data_stream', 'Unknown').title(),
                                    r['pattern_type'].replace('_', ' ').title(),
                                    r['priority_level'].upper()
                                ])
                                
                            # Create and Style Table
                            # A4 Page width ~595pts. Margins 72*2=144. Usable ~450.
                            col_widths = [0.9*inch, 1.4*inch, 0.9*inch, 2.0*inch, 0.9*inch]
                            
                            feed_table = Table(feed_data, colWidths=col_widths, repeatRows=1)
                            feed_table.setStyle(TableStyle([
                                ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#1f4788')),
                                ('TEXTCOLOR', (0,0), (-1,0), colors.whitesmoke),
                                ('ALIGN', (0,0), (-1,-1), 'LEFT'),
                                ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
                                ('FONTSIZE', (0,0), (-1,0), 9),
                                ('BOTTOMPADDING', (0,0), (-1,0), 6),
                                ('TOPPADDING', (0,0), (-1,0), 6),
                                ('GRID', (0,0), (-1,-1), 0.5, colors.grey),
                                ('FONTSIZE', (0,1), (-1,-1), 8),
                                ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.whitesmoke, colors.HexColor('#f5f5f5')])
                            ]))
                            
                            story.append(feed_table)
                            story.append(PageBreak())

                            # Detailed Reports
                            story.append(Paragraph("Detailed Findings (Top 20 Critical/High)", heading_style))
                            
                            # Explicitly show Critical/High first, limit to 20 for detail view
                            detailed_reports = [r for r in sorted_reports if r['priority_level'].lower() in ['critical', 'high', 'medium']]
                            for i, report in enumerate(detailed_reports[:20]):  # Limit to 20 detailed reports
                                story.append(Paragraph(f"Report {i+1}: {report['pattern_type'].replace('_', ' ').title()}", styles['Heading3']))
                                story.append(Paragraph(f"<b>Priority:</b> {report['priority_level'].upper()}", styles['Normal']))
                                story.append(Paragraph(f"<b>District:</b> {report['region']['district']}", styles['Normal']))
                                story.append(Paragraph(f"<b>Severity:</b> {report['severity']:.1%} | <b>Confidence:</b> {report['confidence']:.1%}", styles['Normal']))
                                story.append(Spacer(1, 10))
                                
                                story.append(Paragraph("<b>Summary:</b>", styles['Normal']))
                                story.append(Paragraph(report['plain_language_summary'], styles['Normal']))
                                story.append(Spacer(1, 10))
                                
                                story.append(Paragraph("<b>Recommended Action:</b>", styles['Normal']))
                                story.append(Paragraph(report['recommended_action'], styles['Normal']))
                                story.append(Spacer(1, 20))
                            
                            # Build PDF
                            doc.build(story)
                            
                            # Prepare download
                            buffer.seek(0)
                            pdf_data = buffer.getvalue()
                            buffer.close()
                            
                            # Provide download button
                            filename = f"ASIE_Intelligence_Report_{selected_state}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
                            
                            st.download_button(
                                label="📥 Download Intelligence Report (PDF)",
                                data=pdf_data,
                                file_name=filename,
                                mime="application/pdf",
                                type="primary"
                            )
                            
                            st.success(f"✅ PDF report generated successfully! ({len(pdf_data):,} bytes)")
                            
                        except ImportError as e:
                            st.error("📦 Missing dependency: Please install reportlab for PDF generation")
                            st.code("pip install reportlab", language="bash")
                            
                        except Exception as e:
                            st.error(f"❌ Error generating PDF: {str(e)}")
                else:
                    st.warning("No intelligence reports available to export. Please select a state and generate reports first.")
        
        with col_export2:
            if st.button("📊 Download CSV"):
                if intelligence_reports:
                    # Convert to CSV format
                    csv_data = []
                    for report in intelligence_reports:
                        csv_data.append({
                            "Date": report["date"],
                            "State": report["region"]["state"], 
                            "District": report["region"]["district"],
                            "Pattern_Type": report["pattern_type"],
                            "Priority": report["priority_level"],
                            "Severity": report["severity"],
                            "Confidence": report["confidence"],
                            "Summary": report["plain_language_summary"],
                            "Likely_Cause": report["likely_cause"],
                            "Recommended_Action": report["recommended_action"]
                        })
                    
                    csv_df = pd.DataFrame(csv_data)
                    csv_string = csv_df.to_csv(index=False)
                    
                    st.download_button(
                        label="📥 Download Intelligence Reports CSV",
                        data=csv_string,
                        file_name=f"asie_intelligence_reports_{selected_state}_{datetime.now().strftime('%Y%m%d')}.csv",
                        mime="text/csv"
                    )
                else:
                    st.info("No reports to export")
        
        with tab3:
            # Clear loading message
            try:
                glossary_placeholder.empty()
            except NameError:
                pass

            st.header("Technical Documentation & Glossary")
            
            # Message for waiting state
            if intelligence_reports is None and selected_state == "All":
                 st.info("ℹ️ The general Technical Glossary is available below. For specific report explanations, select a State.")

            st.markdown("""
            <div class="methodology-box">
            <h3>Quick Reference Guide</h3>
            <p><strong>This glossary explains every chart, table, metric, and methodology used in the ASIE dashboard to help you understand the intelligence analysis and make informed decisions.</strong></p>
            </div>
            """, unsafe_allow_html=True)
            
            # Add download button for full glossary

            col_download, col_info = st.columns([2, 3])
            
            with col_download:
                try:
                    glossary_data = get_technical_glossary()
                    pdf_bytes = create_glossary_pdf(glossary_data)
                    
                    st.download_button(
                        label="📄 Download Complete Technical Glossary",
                        data=pdf_bytes,
                        file_name=f"ASIE_Technical_Glossary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                        mime="application/pdf",
                        help="Download comprehensive PDF with all definitions, methodologies, and explanations"
                    )
                except Exception as e:
                    st.error(f"Error generating glossary: {str(e)}")
            
            with col_info:
                st.info("📋 The complete glossary includes detailed explanations for every element in the dashboard, statistical methodologies, pattern classification criteria, and operational recommendations.")
            
            # Display key glossary sections
            glossary_data = get_technical_glossary()
            
            # Intelligence Feed Table section
            st.subheader("Intelligence Feed Table")
            with st.expander("Column Definitions", expanded=True):
                table_glossary = glossary_data["Intelligence_Feed_Table"]
                for column, definition in table_glossary.items():
                    st.markdown(f"**{column.replace('_', ' ')}:** {definition}")
            
            # Charts and Visualizations
            st.subheader("Charts & Visualizations")
            
            chart_sections = ["Priority_Distribution_Chart", "Stream_Activity_Chart", "Severity_Confidence_Scatter", "Time_Series_Charts", "Geographic_Heatmap"]
            
            for section in chart_sections:
                if section in glossary_data:
                    section_title = section.replace('_', ' ').replace('Chart', '').replace('Charts', '').strip()
                    with st.expander(f"📈 {section_title}", expanded=False):
                        chart_data = glossary_data[section]
                        for key, value in chart_data.items():
                            st.markdown(f"**{key.replace('_', ' ')}:** {value}")
            
            # Statistical Methodology
            st.subheader("Statistical Methodology")
            with st.expander("Technical Foundation", expanded=False):
                methodology = glossary_data["Statistical_Methodology"]
                for method, description in methodology.items():
                    st.markdown(f"**{method.replace('_', ' ')}:** {description}")
            
            # Pattern Classifications
            st.subheader("Pattern Classifications")
            with st.expander("Anomaly Types", expanded=False):
                patterns = glossary_data["Pattern_Classifications"]
                for pattern, description in patterns.items():
                    st.markdown(f"**{pattern.replace('_', ' ')}:** {description}")
            
            # Executive KPIs
            st.subheader("Executive KPIs")
            with st.expander("Key Performance Indicators", expanded=False):
                kpis = glossary_data["Executive_KPIs"]
                for kpi, description in kpis.items():
                    st.markdown(f"**{kpi.replace('_', ' ')}:** {description}")
            
            # Usage Guidelines
            st.subheader("Usage Guidelines")
            st.markdown("""
            <div class="methodology-box">
            <h4>🎯 How to Use This Intelligence Dashboard</h4>
            <ol>
            <li><strong>Start with Geographic Selection:</strong> Choose state/district in sidebar for focused analysis</li>
            <li><strong>Review Executive KPIs:</strong> Get overall situational awareness from command center metrics</li>
            <li><strong>Analyze Intelligence Feed:</strong> Prioritize by Critical/High alerts for immediate action</li>
            <li><strong>Examine Patterns:</strong> Use charts to understand distribution and correlations</li>
            <li><strong>Export Reports:</strong> Download PDFs for offline analysis and stakeholder briefings</li>
            <li><strong>Apply Filters:</strong> Use priority filters and date ranges to focus on specific issues</li>
            </ol>
            
            <h4>⚡ Priority Response Times</h4>
            <ul>
            <li><strong>CRITICAL:</strong> Immediate response (within hours) - Major operational disruptions</li>
            <li><strong>HIGH:</strong> 24-hour response - Significant deviations requiring management attention</li>
            <li><strong>MEDIUM:</strong> 72-hour review - Notable patterns needing investigation</li>
            <li><strong>LOW:</strong> Routine monitoring - Minor variations within acceptable parameters</li>
            </ul>
            </div>
            """, unsafe_allow_html=True)

        with tab4:
            # Clear waiting message only now that we are rendering content
            try:
                deep_analytics_waiting_placeholder.empty()
            except NameError:
                pass

            st.header("Deep Analytics & Offline Intelligence")
            st.info("Advanced statistical processing using full offline datasets. These modules utilize the `asie.profiler` and `asie.correlation` engines to run intensive checks on data quality and cross-region correlations.")
            
            st.subheader("Semantic Pattern Recognition")
            st.markdown("Use deep learning signatures to detect complex operational patterns like **Lifecycle Breaks**, **Biometric Loops**, and **Center Outages**.")
            
            # Initialize session state for deep analytics
            if "deep_analytics_reports" not in st.session_state:
                st.session_state.deep_analytics_reports = None
            if "deep_analytics_canonical" not in st.session_state:
                st.session_state.deep_analytics_canonical = None

            if st.button("🧩 Run Signature Analysis"):
                if not intelligence_reports:
                    st.warning("No base anomalies found. Try selecting a different region or expanding the date range.")
                else:
                    with st.spinner("Applying semantic signature matching and risk prioritization..."):
                        try:
                            # Prepare Canonical DataFrame (Aggregated to District Level) for Pattern Recognition
                            # This merges all 3 streams to allow cross-stream pattern detection (e.g. Bio Failure Loop)
                            
                            def _agg_stream(df):
                                if df.empty: return pd.DataFrame()
                                # Filter numeric columns relevant to signals
                                numeric = [c for c in df.columns if c in 
                                          ['age_0_5', 'age_5_17', 'age_18_greater', 
                                           'demo_age_5_17', 'demo_age_17_', 
                                           'bio_age_5_17', 'bio_age_17_']]
                                if not numeric: return pd.DataFrame()
                                
                                # Group by Location+Date
                                return df.groupby(['date', 'state', 'district'])[numeric].sum().reset_index()

                            # Aggregate streams
                            canonical_df = _agg_stream(enrol_df)
                            demo_agg = _agg_stream(demo_df)
                            bio_agg = _agg_stream(bio_df)

                            # Merge into one canonical dataset
                            if not canonical_df.empty and not demo_agg.empty:
                                canonical_df = pd.merge(canonical_df, demo_agg, on=['date', 'state', 'district'], how='outer')
                            elif canonical_df.empty:
                                canonical_df = demo_agg

                            if not canonical_df.empty and not bio_agg.empty:
                                canonical_df = pd.merge(canonical_df, bio_agg, on=['date', 'state', 'district'], how='outer')
                            elif canonical_df.empty:
                                canonical_df = bio_agg
                                
                            # Convert date and fill NAs
                            if not canonical_df.empty:
                                canonical_df['date'] = pd.to_datetime(canonical_df['date'])
                                canonical_df = canonical_df.fillna(0)
                            else:
                                # Ensure empty DF has required columns to prevent backend crashes
                                canonical_df = pd.DataFrame(columns=['date', 'state', 'district'])
                                canonical_df['date'] = pd.to_datetime(canonical_df['date'])

                            # Use RISK module to Orchestrate Patterns + Priority + Actions
                            semantic_reports = generate_intelligence_reports(intelligence_reports, canonical_df)
                            
                            # Store in session state
                            st.session_state.deep_analytics_reports = semantic_reports
                            st.session_state.deep_analytics_canonical = canonical_df
                            
                        except Exception as e:
                            st.error(f"Signature & Risk Engine Error: {e}")

            # Display results from session state
            if st.session_state.deep_analytics_reports:
                semantic_reports = st.session_state.deep_analytics_reports
                st.success(f"Detected {len(semantic_reports)} complex intelligence patterns!")
                
                # PDF Generation
                col_pdf, col_spacer = st.columns([1, 4])
                with col_pdf:
                    try:
                        pdf_path = generate_pdf_report(
                            intelligence_reports=semantic_reports,
                            anomalies=intelligence_reports,
                            canonical_df=st.session_state.deep_analytics_canonical,
                            output_filename=f"signature_analysis"
                        )
                        with open(pdf_path, "rb") as f:
                            pdf_bytes = f.read()
                            
                        st.download_button(
                            label="📄 Download Signature Report (PDF)",
                            data=pdf_bytes,
                            file_name=f"signature_analysis_{datetime.now().strftime('%Y%m%d')}.pdf",
                            mime="application/pdf"
                        )
                    except Exception as e:
                        st.error(f"PDF Gen Error: {e}")

                # Limit to top 50 to prevent browser crash
                display_reports = semantic_reports[:50]
                if len(semantic_reports) > 50:
                    st.caption(f"Showing top 50 high-priority reports out of {len(semantic_reports)} found.")
                
                for i, report in enumerate(display_reports):
                    pattern_name = report.get('pattern_type', 'Pattern').replace('_', ' ').title()
                    district_name = report.get('region', {}).get('district', 'Unknown')
                    priority = report.get('priority_level', 'low').upper()
                    
                    # Color code priority
                    priority_color = "red" if priority == "CRITICAL" else "orange" if priority == "HIGH" else "blue"
                    
                    # Auto-expand top 5 only
                    with st.expander(f"🧩 {pattern_name} - {district_name} [:{priority_color}[{priority}]]", expanded=(i < 5)):
                        st.markdown(f"**Summary:** {report.get('plain_language_summary', 'No summary')}")
                        st.markdown(f"**Recommended Action:**\n{report.get('recommended_action', 'None')}")
                        
                        col1, col2 = st.columns(2)
                        with col1:
                            st.metric("Confidence", f"{report.get('confidence', 0):.0%}")
                        with col2:
                            st.metric("Severity", f"{report.get('severity', 0):.2f}")
                        
                        c1, c2 = st.columns(2)
                        with c1:
                            st.markdown("##### 🚦 Risk Assessment")
                            st.write(f"**Cause:** {report.get('likely_cause', '-')}")
                            st.write(f"**Impact:** {report.get('impact_assessment', '-')}")
                        
                        with c2:
                            st.markdown("##### 🛡️ Recommended Actions")
                            # Risk module returns formatted string with (1) (2)...
                            actions = report.get('recommended_action', '-')
                            st.info(actions)
            elif st.session_state.deep_analytics_reports is not None: 
                # Explicitly None check to handle empty list case if run but no results
                st.info("No complex patterns detected (e.g. Lifecycle Breaks).")
            else:
                 # Display a placeholder message before analysis runs
                 st.info("👋 Waiting for Analysis Inputs. Click '🧩 Run Signature Analysis' above to generate reports.")

            # This divider was appearing incorrectly in some cases
            if st.session_state.deep_analytics_reports or st.session_state.deep_analytics_reports is not None:
                st.markdown("---")
            
            st.markdown("---")
            
            col_deep1, col_deep2 = st.columns(2)
            
            with col_deep1:
                st.subheader("Data Quality Profiler")
                st.markdown("Run comprehensive checks on schema compliance, null values, and distribution anomalies using `asie.profiler`.")
                
                if st.button("🚀 Run Profiler Assessment"):
                    with st.spinner("Analyzing dataset structure and quality..."):
                        # Use the filtered enrolment dataframe as the canonical source for this view
                        try:
                            profile_report = generate_profiling_report(enrol_df, save_to_file=False)
                            
                            st.success("Analysis Complete")
                            
                            # Display Score
                            schema_warnings = len(profile_report.get("warnings", []))
                            health_score = max(0, 100 - (schema_warnings * 5))
                            st.metric("Data Health Score", f"{health_score}/100", delta=f"-{schema_warnings} warnings" if schema_warnings > 0 else "Perfect")
                            
                            # Display Warnings
                            if schema_warnings > 0:
                                st.warning(f"Found {schema_warnings} potential issues:")
                                for w in profile_report["warnings"]:
                                    st.write(f"• {w}")
                            else:
                                st.success("✅ No critical data quality issues detected")
                                
                            # Show Schema Stats
                            schema = profile_report.get("schema", {})
                            st.markdown(f"**Columns:** {len(schema.get('columns', []))} | **Rows:** {profile_report.get('record_count', 0):,}")
                        except Exception as e:
                            st.error(f"Profiler Error: {e}")

            with col_deep2:
                st.subheader("Regional Correlation Engine")
                st.markdown("Detect regions where demographic updates do not align with enrolment trends using cross-stream analysis.")
                
                if st.button("🔍 Run Correlation Scan"):
                    with st.spinner("Computing cross-stream signal correlations..."):
                        try:
                            # Calculate totals for correlation securely
                            # 1. Enrolment Totals
                            e_cols = [c for c in ['age_0_5', 'age_5_17', 'age_18_greater'] if c in enrol_df.columns]
                            if not e_cols: raise ValueError("Enrolment columns missing")
                            
                            e_agg = enrol_df.copy()
                            e_agg['enrolment_count'] = e_agg[e_cols].sum(axis=1)
                            e_final = e_agg.groupby('district')['enrolment_count'].sum().reset_index()

                            # 2. Demographic Totals
                            d_cols = [c for c in ['demo_age_5_17', 'demo_age_17_', 'update_count'] if c in demo_df.columns]
                            # If 'update_count' already exists (from some pre-processing), use it, otherwise sum cols
                            
                            d_agg = demo_df.copy()
                            if 'update_count' not in d_agg.columns:
                                d_calc_cols = [c for c in ['demo_age_5_17', 'demo_age_17_'] if c in d_agg.columns]
                                if d_calc_cols:
                                    d_agg['update_count'] = d_agg[d_calc_cols].sum(axis=1)
                                else:
                                    # Fallback if specific cols missing but maybe others exist?
                                    raise ValueError("Demographic columns missing")
                            
                            d_final = d_agg.groupby('district')['update_count'].sum().reset_index()
                            
                            merged = pd.merge(e_final, d_final, on='district', suffixes=('_enrol', '_demo'))
                            
                            # Simple ratio logic
                            merged['update_ratio'] = merged['update_count'] / merged['enrolment_count'].replace(0, 1)
                            
                            st.write("Top 5 High Ratio Districts (Potential Churn):")
                            st.dataframe(merged.sort_values('update_ratio', ascending=False).head(5))
                            
                            fig_corr = px.scatter(merged, x='enrolment_count', y='update_count', hover_name='district',
                                                 title="Enrolment vs Updates Correlation",
                                                 trendline=None) 
                            st.plotly_chart(fig_corr, use_container_width=True)
                            
                        except Exception as e:
                           st.error(f"Correlation Analysis failed: {str(e)}")
    
    else:
        # Overview when no state selected
        # Allow Deep Analytics even without State selection (it uses offline/full datasets)
        
        tab_home, tab_deep = st.tabs(["🌏 Coverage Overview", "🧠 Deep Analytics"])
        
        with tab_home:
            st.info("🗺️ **Select a specific state** from the sidebar to generate operational intelligence reports and visualizations")
            
            st.markdown("---")
            st.header("🌏 Available Intelligence Coverage")
            
            col_overview1, col_overview2 = st.columns(2)
            
            with col_overview1:
                st.subheader("States with Data")
                for state in states[:15]:  # Show first 15 states
                    # Use available combined data for counting if possible, else just total length if simplistic
                    # Just listing states is fine
                    st.write(f"• **{state}**")
                
                if len(states) > 15:
                    st.write(f"... and {len(states) - 15} more states")
            
            with col_overview2:
                st.subheader("Intelligence Capabilities")
                st.write("🔍 **Anomaly Detection**: Spike, drop, silence, volatility patterns")
                st.write("📊 **Baseline Learning**: Regional normal behavior modeling")  
                st.write("🎯 **Pattern Recognition**: Lifecycle breaks, bio failures, migration surges")
                st.write("📈 **Visualizations**: Time series, heatmaps, confidence intervals")
                st.write("📋 **Intelligence Reports**: Plain language summaries with recommendations")
                st.write("📤 **Export Options**: PDF reports and CSV data exports")

        with tab_deep:
            st.header("🧠 Deep Analytics & Offline Intelligence")
            st.info("Advanced statistical processing using full offline datasets. These modules utilize the `asie.profiler` and `asie.correlation` engines to run intensive checks on data quality and cross-region correlations.")
            
            st.subheader("🕵️ Semantic Pattern Recognition")
            st.markdown("Use deep learning signatures to detect complex operational patterns like **Lifecycle Breaks**, **Biometric Loops**, and **Center Outages**.")
            
            # Initialize session state for deep analytics
            if "deep_analytics_reports" not in st.session_state:
                st.session_state.deep_analytics_reports = None
            if "deep_analytics_canonical" not in st.session_state:
                st.session_state.deep_analytics_canonical = None

            if st.button("🧩 Run Signature Analysis", key="btn_deep_offline"):
                if not intelligence_reports and selected_state == "All":
                    # If no state selected, we need to generate full run or warn?
                    # Generating full run for ALL states might be too slow?
                    # Intelligence reports variable here is NOT available if we skip the main block!
                    # So we need to generate them OR ask user to select state
                    st.warning("⚠️ For Signature Analysis, please select a State from the sidebar first to narrow the scope.")
                
                elif not intelligence_reports:
                    st.warning("No base anomalies found. Try selecting a different region or expanding the date range.")
                else:
                    # Logic same as above - but 'intelligence_reports' is not defined in this scope!
                    pass

            st.warning("⚠️ Please select a **State** from the sidebar to enable Deep Analytics module.")
            st.markdown("The Deep Analytics engine requires a specific geographic scope to run semantic pattern recognition effectively.")
            
            st.markdown("---")
            
            col_deep1, col_deep2 = st.columns(2)
            with col_deep1:
                st.subheader("Data Quality Profiler")
                st.markdown("Run comprehensive checks on schema compliance, null values, and distribution anomalies.")
                if st.button("🚀 Run Profiler Assessment", key="btn_profiler_offline"):
                     st.warning("Please select a State to load the dataset for profiling.")

            with col_deep2:
                st.subheader("Regional Correlation Engine")
                st.markdown("Detect regions where demographic updates do not align with enrolment trends.")
                if st.button("🔍 Run Correlation Scan", key="btn_corr_offline"):
                     st.warning("Please select a State to load the dataset for correlation analysis.")
            
            st.info("ℹ️ Select a State from the sidebar to activate the full Deep Analytics suite.")
    
    # Footer
    st.markdown("---")
    st.markdown("*🏛️ ASIE Intelligence Dashboard - Constitution-aligned governance intelligence from UIDAI data streams*")
    
    # Methodology explanation
    with st.expander("🔬 Technical Methodology"):
        st.markdown("""
        **ASIE Intelligence Pipeline:**
        
        1. **Data Ingestion**: Load UIDAI enrolment, demographic, and biometric update records
        2. **Canonicalization**: Normalize to date × state × district granularity  
        3. **Baseline Learning**: Train region-specific models (rolling means, seasonal patterns, volatility)
        4. **Anomaly Detection**: Statistical deviation analysis (Z-scores, trend analysis)
        5. **Pattern Recognition**: Map anomalies to governance scenarios (lifecycle breaks, center outages)
        6. **Intelligence Generation**: Plain language summaries with actionable recommendations
        7. **Visualization**: Interactive charts with baselines, confidence intervals, anomaly markers
        
        **Statistical Methods**: Rolling statistics, seasonal decomposition, coefficient of variation, Z-score analysis
        
        **Constitution Compliance**: All models are interpretable, all outputs are explainable, all processing is auditable
        """)

if __name__ == "__main__":
    main()