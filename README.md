<div align="center">

#  ASIE Aadhaar Situational Intelligence Engine

###  UIDAI Hackathon 2026 Submission

[![Status](https://img.shields.io/badge/Status-Prototype_Complete-success?style=for-the-badge)](/)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)

---

*Transforming raw Aadhaar transaction logs into actionable governance intelligence*

[Getting Started](#-quick-start) 
[Features](#-key-features) 
[Documentation](#-architecture) 
[API Reference](#-module-reference)

</div>

---

##  Executive Summary

**ASIE** (Aadhaar Situational Intelligence Engine) is a next-generation governance analytics platform that goes beyond simple aggregate counting. Instead of just reporting *"Process X is down"*, ASIE tells the story of:

> **"Why it is down, where the anomaly is concentrated, and what pattern it matches."**

Built specifically for the **UIDAI Hackathon 2026**, this system demonstrates how **Situational Intelligence** can be derived from enrolment and update logs to ensure:

-  **Operational Efficiency** � Rapid detection of service disruptions
-  **Data Integrity** � Identification of suspicious transaction patterns  
-  **Fraud Prevention** � Early warning for coordinated manipulation attempts

---

##  Key Features

### 1.  Semantic Pattern Recognition
Traditional systems trigger alerts on raw thresholds. ASIE identifies **specific behavioral signatures**:

| Pattern Name | Detection Logic | Risk Implication |
|--------------|-----------------|------------------|
| **Lifecycle Break** | Child enrolment  while adult updates  | Operator policy violation |
| **Bio-Loop** | Biometric failures  immediate demographic updates | Potential identity manipulation |
| **Center Outage** | Zero volume for 3+ consecutive days | Infrastructure failure vs. holiday |
| **Demographic Surge** | Address updates spike > 5s | Mass migration or data harvesting |
| **Pincode Anomaly** | Single pincode dominates regional traffic | Possible synthetic identity farm |

### 2.  Constitutional AI & Fairness
We implement **"Constitution-as-Code"** � ethical principles are enforced via automated tests.

```python
# From tests/test_constitution.py
class TestPrincipleI_Explainability:
    """Every anomaly MUST have a human-readable explanation."""
    def test_anomalies_have_plain_language_explanations(self):
        assert "explanation" in anomaly.columns
```

**Key Safeguards:**
- **Regional Autonomy:** Each district is compared only to its *own* historical baseline
- **Bias Prevention:** Rural areas are not penalized for naturally lower volumes
- **Transparency:** Every alert includes a "Why This Was Flagged" explanation

### 3.  Automated Data Governance
The **Data Profiler** acts as an automated gatekeeper:

| Check | Description | Score Impact |
|-------|-------------|--------------|
| Completeness | % of non-null values per column | 0-100% |
| Temporal Integrity | Missing dates in sequence | Pass/Fail |
| Schema Validation | Expected columns and types present | Pass/Fail |
| Freshness | Data recency check | Days stale |

---

##  Tech Stack

<table>
<tr>
<td align="center" width="150"><b>Category</b></td>
<td><b>Technologies</b></td>
</tr>
<tr>
<td align="center"> Core Engine</td>
<td>Python 3.10+, NumPy (Vectorized Ops), Pandas, SciPy</td>
</tr>
<tr>
<td align="center"> Frontend</td>
<td>Streamlit, Plotly (Interactive Charts), Custom CSS</td>
</tr>
<tr>
<td align="center"> Visualization</td>
<td>Matplotlib, ReportLab (PDF Generation)</td>
</tr>
<tr>
<td align="center"> Testing</td>
<td>PyTest, cProfile (Performance Benchmarking)</td>
</tr>
<tr>
<td align="center"> Configuration</td>
<td>python-dotenv, Environment Variables</td>
</tr>
</table>

---

##  Quick Start

### Prerequisites
- Python 3.10 or higher
- pip (Python package manager)

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/YourRepo/AISE.git
cd AISE

# 2. Create virtual environment
python -m venv .venv

# 3. Activate environment
# Windows:
.\.venv\Scripts\activate
# Linux/Mac:
source .venv/bin/activate

# 4. Install dependencies
pip install -r requirements.txt

# 5. Launch the dashboard
streamlit run dashboard.py
```

The application will open automatically at `http://localhost:8501`

---

##  Dashboard Guide

The interface is organized into **4 strategic tabs** designed for different user personas:

### Tab 1:  Overview (Executive View)
*Target User: Senior Officers, Decision Makers*
- Real-time KPI cards (Total Anomalies, Risk Score, Coverage)
- State-wise anomaly heatmap
- "Intelligence Feed" with prioritized alerts

### Tab 2:  Analytics (Operational View)
*Target User: Regional Managers, Analysts*
- Interactive time-series charts with zoom/pan
- Toggle between Enrolment / Demographic / Biometric metrics
- Drill-down from State  District  Date

### Tab 3:  Data Profiler (Engineering View)
*Target User: Data Engineers, QA Teams*
- Dataset health scores (Completeness, Freshness)
- Missing date detection
- Schema validation results

### Tab 4:  Deep Analytics (Data Science View)
*Target User: Data Scientists, Investigators*
- Structural Break Analysis (Change Point Detection)
- Cross-metric Correlation Matrices
- Advanced statistical diagnostics

---

##  Architecture

```

                        DATA SOURCES                             
                
    Enrolment      Demographic      Biometric             
      CSVs           Updates         Updates              
                

                                            
                                            

                      INGESTION LAYER                            
     
    loader.py  preprocess.py  aggregate.py                  
    (Load)        (Clean)         (Merge to Canonical)        
     

                              
                              

                     ANALYTICS ENGINE                            
           
   baseline      anomaly    signatures      risk       
    .py           .py          .py          .py        
   (Learn)      (Detect)    (Interpret)  (Prioritize   
           

                              
                              

                    PRESENTATION LAYER                           
     
    dashboard.py (Streamlit)  visualize.py (Plotly)         
     

```

---

##  Module Reference

| Module | Purpose | Key Functions |
|--------|---------|---------------|
| `loader.py` | Data ingestion from CSV/API | `load_enrolment_data()`, `load_demographic_data()` |
| `preprocess.py` | Data cleaning & normalization | `clean_dataframe()`, `normalize_dates()` |
| `aggregate.py` | Merge into canonical format | `create_canonical_dataset()` |
| `baseline.py` | Learn normal patterns | `train_all_baselines()`, `calculate_rolling_stats()` |
| `anomaly.py` | Statistical anomaly detection | `detect_all_anomalies()`, `z_score_detection()` |
| `signatures.py` | Semantic pattern matching | `interpret_anomalies()`, `detect_lifecycle_break()` |
| `risk.py` | Priority scoring | `generate_intelligence_reports()`, `calculate_risk_score()` |
| `profiler.py` | Data quality assessment | `profile_dataset()`, `check_completeness()` |
| `correlation.py` | Cross-metric analysis | `compute_correlation_matrix()` |
| `visualize.py` | Chart generation | `plot_timeseries()`, `create_heatmap()` |
| `config.py` | Environment configuration | `ANOMALY_THRESHOLD`, `BASELINE_WINDOW` |

---

#

**Current Benchmarks:**
| Operation | Dataset Size | Time |
|-----------|-------------|------|
| Data Ingestion | 1M rows | 0.8s |
| Baseline Training | 1M rows | 1.3s |
| Full Anomaly Scan | 5M rows | 0.5s |

---

##  Project Structure

```
AISE/
  asie/                      # Core Python Package
    __init__.py
    aggregate.py              # Data merging logic
    anomaly.py                # Z-Score & IQR detection
    baseline.py               # Rolling window statistics
    config.py                 # Environment configuration
    correlation.py            # Cross-metric analysis
    exceptions.py             # Custom error types
    loader.py                 # CSV/API data loading
    preprocess.py             # Data cleaning
    profiler.py               # Data quality scoring
    risk.py                   # Intelligence report generation
    signatures.py             # Semantic pattern library
    visualize.py              # Plotly chart generation

  datasets/                  # Sample data for hackathon
  outputs/                   # Generated reports & logs
  project_report/            # LaTeX technical documentation
  scripts/                   # Utility & benchmark scripts
  tests/                     # PyTest test suite
    test_constitution.py      # Ethical AI validation
    test_anomaly.py           # Detection logic tests
    ...

  dashboard.py               # Streamlit entry point
  requirements.txt           # Python dependencies
  .env.example               # Environment template
  README.md                  # This file
```

---

##  Configuration

Configuration is managed via environment variables (`.env` file):

| Variable | Default | Description |
|----------|---------|-------------|
| `ANOMALY_THRESHOLD` | 3.0 | Z-Score threshold for anomaly detection |
| `BASELINE_WINDOW` | 30 | Days of history for rolling statistics |
| `RANDOM_SEED` | 42 | Seed for reproducible results |
| `LOG_LEVEL` | INFO | Logging verbosity |
| `PAGE_SIZE` | 1000 | API pagination limit |

---

##  Future Roadmap

| Phase | Feature | Status |
|-------|---------|--------|
| **Phase 1** | Core Analytics + Dashboard |  Complete |
| **Phase 2** | LSTM Predictive Forecasting |  Planned |
| **Phase 3** | GIS Map Integration |  Planned |
| **Phase 4** | Field Feedback Loop |  Planned |

---

##  Team UIDAI_5441

Built with  for **Digital India** and the **UIDAI Hackathon 2026**.

---

<div align="center">

**[ Back to Top](#-asie--aadhaar-situational-intelligence-engine)**

</div>
