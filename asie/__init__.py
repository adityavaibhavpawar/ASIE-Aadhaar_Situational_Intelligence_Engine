"""
ASIE - Aadhaar Situational Intelligence Engine

A national-scale governance intelligence system that ingests UIDAI Aadhaar data,
profiles data quality, learns region-specific normal behavior patterns, detects
anomalies, and generates plain-language actionable intelligence reports.
"""

import numpy as np
import random
from asie.config import RANDOM_SEED

__version__ = "0.1.0"
__author__ = "ASIE Development Team"

# Set random seeds for reproducibility (Constitution Principle IV)
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

# Export core functionality
from .loader import load_csv_data
from .aggregate import aggregate_by_region
from .anomaly import detect_spike_anomalies, detect_drop_anomalies, detect_advanced_signal_anomalies
from .profiler import profile_schema



