"""
ASIE Configuration Module

Loads environment variables, validates API credentials, and defines global constants.
Implements Constitution Principle VI (Secure Configuration Management).
"""

import os
import logging
import json
from datetime import datetime
from dotenv import load_dotenv
from pathlib import Path

# Load environment variables from .env file
load_dotenv()

# Global Constants
RANDOM_SEED = int(os.getenv("RANDOM_SEED", "42"))
ANOMALY_THRESHOLD = float(os.getenv("ANOMALY_THRESHOLD", "3.0"))

# Validate critical parameters
if ANOMALY_THRESHOLD <= 0:
    raise ValueError(f"ANOMALY_THRESHOLD must be > 0, got {ANOMALY_THRESHOLD}")

BASELINE_WINDOW = int(os.getenv("BASELINE_WINDOW", "30"))
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "5"))
PAGE_SIZE = int(os.getenv("PAGE_SIZE", "1000"))

# File Paths
PROJECT_ROOT = Path(__file__).parent.parent
DATASETS_DIR = PROJECT_ROOT / "datasets"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
CANONICAL_DIR = OUTPUTS_DIR / "canonical"
ANOMALIES_DIR = OUTPUTS_DIR / "anomalies"
INTELLIGENCE_DIR = OUTPUTS_DIR / "intelligence"
REPORTS_DIR = OUTPUTS_DIR / "reports"
VISUALIZATIONS_DIR = OUTPUTS_DIR / "visualizations"
PROFILES_DIR = OUTPUTS_DIR / "profiles"
BASELINES_DIR = OUTPUTS_DIR / "baselines"
AUDIT_LOG_PATH = OUTPUTS_DIR / "audit.log"

# API Configuration
API_CONFIG = {
    "enrolment": {
        "endpoint": os.getenv("UIDAI_ENROL_ENDPOINT", "https://uidai.gov.in/api/v1/enrolment"),
        "api_key": os.getenv("UIDAI_ENROL_API_KEY"),
        "timeout": 30,
        "max_retries": MAX_RETRIES,
    },
    "demographic": {
        "endpoint": os.getenv("UIDAI_DEMO_ENDPOINT", "https://uidai.gov.in/api/v1/demographic_update"),
        "api_key": os.getenv("UIDAI_DEMO_API_KEY"),
        "timeout": 30,
        "max_retries": MAX_RETRIES,
    },
    "biometric": {
        "endpoint": os.getenv("UIDAI_BIO_ENDPOINT", "https://uidai.gov.in/api/v1/biometric_update"),
        "api_key": os.getenv("UIDAI_BIO_API_KEY"),
        "timeout": 30,
        "max_retries": MAX_RETRIES,
    },
}


def validate_api_config(dataset_type: str) -> None:
    """
    Validate that API configuration is complete for the specified dataset type.
    Fail-fast if API key is missing.

    Args:
        dataset_type: One of "enrolment", "demographic", "biometric"

    Raises:
        ValueError: If dataset_type is invalid
        RuntimeError: If API key is missing or None
    """
    if dataset_type not in API_CONFIG:
        raise ValueError(f"Invalid dataset_type: {dataset_type}. " f"Must be one of: {list(API_CONFIG.keys())}")

    config = API_CONFIG[dataset_type]
    if config["api_key"] is None or config["api_key"] == "":
        raise RuntimeError(
            f"Missing API key for {dataset_type}. " f"Please set UIDAI_{dataset_type.upper()[:5]}_API_KEY in .env file."
        )


def validate_all_api_keys() -> dict:
    """
    Validate all API keys are present.
    Returns dict with validation status for each dataset type.

    Returns:
        dict: {dataset_type: bool} indicating which keys are valid
    """
    validation_results = {}

    for dataset_type in API_CONFIG.keys():
        try:
            validate_api_config(dataset_type)
            validation_results[dataset_type] = True
        except RuntimeError:
            validation_results[dataset_type] = False

    return validation_results


# Validate configuration on module import (optional, can be disabled)
# Uncomment to enable fail-fast validation:
# for dataset_type in API_CONFIG.keys():
#     validate_api_config(dataset_type)


# ============================================================================
# Logging Configuration
# ============================================================================

# Ensure outputs directory exists
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# Configure logging
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.FileHandler(AUDIT_LOG_PATH), logging.StreamHandler()],
)

# Create module logger
logger = logging.getLogger("asie")


def log_processing_metadata(stage: str, **metadata) -> None:
    """
    Log processing metadata for audit trail.

    Implements Constitution Principle I (Explainability & Auditability) by
    maintaining detailed audit logs of all processing stages.

    Args:
        stage: Processing stage name (e.g., "ingestion", "profiling", "baseline_training")
        **metadata: Additional metadata to log (e.g., record_count, date_range, warnings)

    Example:
        log_processing_metadata(
            "ingestion",
            source_type="csv",
            dataset_type="enrolment",
            record_count=1000,
            date_range=("2024-01-01", "2024-12-31")
        )
    """

    # Convert numpy types to native Python types for JSON serialization
    def convert_to_json_serializable(obj):
        """Convert numpy types to native Python types."""
        import numpy as np

        if isinstance(obj, (np.integer, np.int64, np.int32)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64, np.float32)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert_to_json_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [convert_to_json_serializable(item) for item in obj]
        return obj
    
    # Mask sensitive keys
    def mask_sensitive_data(data):
        """Mask sensitive information in metadata."""
        if not isinstance(data, dict):
            return data
            
        sensitive_keys = ['api_key', 'password', 'secret', 'token', 'auth']
        masked_data = {}
        
        for key, value in data.items():
            if any(sensitive in key.lower() for sensitive in sensitive_keys):
                # Mask the value, showing only first 3 and last 2 characters
                if isinstance(value, str) and len(value) > 5:
                    masked_value = f"{value[:3]}***{value[-2:]}"
                else:
                    masked_value = "***MASKED***"
                masked_data[key] = masked_value
            else:
                masked_data[key] = value
        return masked_data

    safe_metadata = mask_sensitive_data(convert_to_json_serializable(metadata))
    entry = {"stage": stage, "timestamp": datetime.now().isoformat(), **safe_metadata}
    logger.info(f"AUDIT: {json.dumps(entry)}")
