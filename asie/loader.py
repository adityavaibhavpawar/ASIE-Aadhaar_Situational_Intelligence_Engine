"""Data Ingestion Module

This module handles loading UIDAI Aadhaar data from both CSV files and live APIs.
Supports dual ingestion mode with unified output format.
"""

import logging
import glob
import os
from pathlib import Path
from typing import Optional, Dict, List
from datetime import datetime, timedelta
import pandas as pd
import requests
import time

from asie.config import API_CONFIG, DATASETS_DIR, MAX_RETRIES, PAGE_SIZE, validate_api_config, log_processing_metadata
from asie.preprocess import normalize_region_names, normalize_dates
from asie.exceptions import (
    FileNotFoundError as ASIEFileNotFoundError,
    SchemaValidationError,
    AuthenticationError,
    APIConnectionError,
)

logger = logging.getLogger(__name__)


def load_csv_data(dataset_type: str) -> pd.DataFrame:
    """Load data from CSV files for a specific dataset type.

    Scans datasets/{dataset_type}/ for api_data_aadhar_{type}_*.csv files,
    loads all matching files, concatenates into single DataFrame, validates
    required columns, and returns unified DataFrame.

    Args:
        dataset_type: One of 'enrolment', 'demographic', 'biometric'

    Returns:
        Unified DataFrame with all records from matching CSV files

    Raises:
        ASIEFileNotFoundError: If no CSV files found for dataset_type
        SchemaValidationError: If required columns are missing
        ValueError: If invalid dataset_type provided
    """
    logger.info(f"Loading CSV data for dataset_type={dataset_type}")

    # Validate dataset_type
    valid_types = ["enrolment", "demographic", "biometric"]
    if dataset_type not in valid_types:
        raise ValueError(f"Invalid dataset_type '{dataset_type}'. Must be one of: {valid_types}")

    # Map dataset types to actual directory names
    dataset_dir_map = {
        "enrolment": "enrolment",
        "demographic": "demographic_update", 
        "biometric": "biometric_update"
    }
    
    actual_dir = dataset_dir_map[dataset_type]
    dataset_path = Path(DATASETS_DIR) / actual_dir
    
    if not dataset_path.exists():
        dataset_path.mkdir(parents=True, exist_ok=True)
        logger.warning(f"Created missing directory: {dataset_path}")

    # Construct search pattern - use actual directory name for files
    pattern = str(dataset_path / f"api_data_aadhar_{dataset_type}_*.csv")

    # Find matching files
    csv_files = glob.glob(pattern)

    if not csv_files:
        error_msg = f"No CSV files found matching pattern: {pattern}"
        logger.error(error_msg)
        raise ASIEFileNotFoundError(error_msg)

    logger.info(f"Found {len(csv_files)} CSV files for {dataset_type}")

    # Load and concatenate all files
    dataframes = []
    for csv_file in csv_files:
        try:
            df = pd.read_csv(csv_file)
            dataframes.append(df)
            logger.debug(f"Loaded {len(df)} rows from {os.path.basename(csv_file)}")
        except Exception as e:
            logger.error(f"Failed to load {csv_file}: {e}")
            raise

    # Concatenate all dataframes
    unified_df = pd.concat(dataframes, ignore_index=True)
    logger.info(f"Concatenated {len(dataframes)} files into {len(unified_df)} total rows")

    # Validate required columns based on dataset type
    required_columns = ["date", "state", "district"]

    if dataset_type == "enrolment":
        required_columns.extend(["age_0_5", "age_5_17", "age_18_greater"])
    elif dataset_type == "demographic":
        required_columns.extend(["demo_age_5_17", "demo_age_17_"])
    elif dataset_type == "biometric":
        required_columns.extend(["bio_age_5_17", "bio_age_17_"])
    else:
        raise ValueError(f"Invalid dataset_type: {dataset_type}")

    missing_cols = set(required_columns) - set(unified_df.columns)
    if missing_cols:
        error_msg = f"Missing required columns in {dataset_type} data: {missing_cols}"
        logger.error(error_msg)
        raise SchemaValidationError(error_msg)

    logger.info(f"Schema validation passed for {dataset_type}")

    # Apply data preprocessing (Normalization)
    try:
        unified_df = normalize_region_names(unified_df)
        unified_df = normalize_dates(unified_df)
        logger.info(f"Data preprocessing completed for {dataset_type}")
    except Exception as e:
        logger.error(f"Preprocessing failed for {dataset_type}: {e}")
        # Continue with raw data if preprocessing fails, but log error
    
    return unified_df


def fetch_api_data(
    dataset_type: str,
    state_filter: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> pd.DataFrame:
    """Fetch data from UIDAI API with pagination.

    Loads credentials from config.API_CONFIG, constructs REST endpoint URL,
    implements paginated fetch with params (limit=1000, offset, filters),
    handles empty page detection, accumulates all pages into DataFrame,
    calls normalize_api_response(), and returns unified DataFrame.

    Args:
        dataset_type: One of 'enrolment', 'demographic', 'biometric'
        state_filter: Optional state name filter
        start_date: Optional start date filter (YYYY-MM-DD)
        end_date: Optional end date filter (YYYY-MM-DD)

    Returns:
        Unified DataFrame with all records from API

    Raises:
        AuthenticationError: If API returns 401/403
        APIConnectionError: If max retries exceeded
        ValueError: If API returns 400 (bad request)
    """
    logger.info(f"Fetching API data for dataset_type={dataset_type}")

    # Validate API configuration
    validate_api_config(dataset_type)

    api_config = API_CONFIG[dataset_type]
    endpoint = api_config["endpoint"]
    api_key = api_config["api_key"]
    timeout = api_config["timeout"]

    # Prepare headers
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    # Accumulate all pages
    all_records = []
    offset = 0
    page_count = 0
    retry_count = 0
    
    # Rate limiting awareness - track requests per minute
    request_times = []
    rate_limit_warning_threshold = 95  # Warning at 95 requests/minute (buffer for 100/min limit)

    while True:
        # Construct query parameters
        params = {"limit": PAGE_SIZE, "offset": offset}

        if state_filter:
            params["state"] = state_filter
        if start_date:
            params["start_date"] = start_date
        if end_date:
            params["end_date"] = end_date

        # Fetch page with retry logic
        try:
            # Rate limiting check - record request time and check if approaching limits
            current_time = datetime.now()
            request_times.append(current_time)
            
            # Remove requests older than 1 minute for rate calculation
            one_minute_ago = current_time - timedelta(minutes=1)
            request_times = [t for t in request_times if t > one_minute_ago]
            
            # Check if approaching rate limit (100 requests/minute)
            requests_per_minute = len(request_times)
            if requests_per_minute >= rate_limit_warning_threshold:
                logger.warning(
                    f"API rate limiting: {requests_per_minute} requests in last minute "
                    f"(approaching 100/min limit). Consider throttling or pagination delays."
                )
            
            response = _fetch_with_retry(
                endpoint, headers=headers, params=params, timeout=timeout, max_retries=MAX_RETRIES
            )

            # Track retry count from last attempt
            retry_count += getattr(response, "_retry_count", 0)

            data = response.json()

            # Check for empty page (pagination complete)
            if not data or len(data) == 0:
                logger.info(f"Reached end of pagination at offset={offset}")
                break

            all_records.extend(data)
            page_count += 1
            offset += PAGE_SIZE

            logger.debug(f"Fetched page {page_count}: {len(data)} records (total: {len(all_records)})")

        except (AuthenticationError, APIConnectionError, ValueError) as e:
            # Re-raise known exceptions
            raise
        except Exception as e:
            error_msg = f"Unexpected error during API fetch: {e}"
            logger.error(error_msg)
            raise APIConnectionError(error_msg)

    logger.info(f"Fetched {len(all_records)} total records across {page_count} pages")

    # Convert to DataFrame
    df = pd.DataFrame(all_records)

    # Normalize API response
    df = normalize_api_response(df, dataset_type)

    # Log API ingestion metadata
    log_processing_metadata(
        "ingestion",
        source_type="api",
        dataset_type=dataset_type,
        record_count=len(df),
        total_pages=page_count,
        total_records=len(all_records),
        retry_count=retry_count,
        state_filter=state_filter,
        date_range=f"{start_date} to {end_date}" if start_date and end_date else "all",
    )

    return df


def _fetch_with_retry(url: str, headers: Dict, params: Dict, timeout: int, max_retries: int) -> requests.Response:
    """Fetch URL with exponential backoff retry logic.

    Implements retry logic with exponential backoff: 2^attempt seconds (1s, 2s, 4s, 8s, 16s).
    Retries on connection errors, timeouts, and 5xx responses.
    Fail-fast on 401/403 (raises AuthenticationError).
    Fail-fast on 400 (raises ValueError).

    Args:
        url: API endpoint URL
        headers: Request headers (including Authorization)
        params: Query parameters
        timeout: Request timeout in seconds
        max_retries: Maximum retry attempts

    Returns:
        Response object with _retry_count attribute

    Raises:
        AuthenticationError: If 401/403 received
        ValueError: If 400 received
        APIConnectionError: If max retries exceeded
    """
    attempt = 0
    last_exception = None

    while attempt <= max_retries:
        try:
            response = requests.get(url, headers=headers, params=params, timeout=timeout)

            # Check status codes
            if response.status_code in [401, 403]:
                error_msg = f"Authentication failed: {response.status_code} - {response.text}"
                logger.error(error_msg)
                raise AuthenticationError(error_msg)

            if response.status_code == 400:
                error_msg = f"Bad request: {response.text}"
                logger.error(error_msg)
                raise ValueError(error_msg)

            if response.status_code >= 500:
                # Server error - retry
                logger.warning(f"Server error {response.status_code}, attempt {attempt+1}/{max_retries+1}")
                last_exception = APIConnectionError(f"Server returned {response.status_code}")
                attempt += 1
                if attempt <= max_retries:
                    wait_time = 2**attempt
                    logger.warning(f"Retrying after {wait_time}s...")
                    time.sleep(wait_time)
                continue

            # Success
            response._retry_count = attempt
            return response

        except (requests.ConnectionError, requests.Timeout) as e:
            logger.warning(f"Connection error on attempt {attempt+1}/{max_retries+1}: {e}")
            last_exception = e
            attempt += 1
            if attempt <= max_retries:
                wait_time = 2**attempt
                logger.warning(f"Retrying after {wait_time}s...")
                time.sleep(wait_time)
            continue
        except Exception as e:
            # Unexpected error - don't retry
            logger.error(f"Unexpected error: {e}")
            raise

    # Max retries exceeded
    error_msg = f"Max retries ({max_retries}) exceeded. Last error: {last_exception}"
    logger.error(error_msg)
    raise APIConnectionError(error_msg)


def normalize_api_response(df: pd.DataFrame, dataset_type: str) -> pd.DataFrame:
    """Normalize API response fields to canonical schema.

    Defines field_mappings dict for each dataset type to rename columns
    from API format to canonical format. Validates required columns exist,
    converts types (date to datetime64, state/district to str).

    Args:
        df: Raw DataFrame from API response
        dataset_type: One of 'enrolment', 'demographic', 'biometric'

    Returns:
        Normalized DataFrame matching canonical schema

    Raises:
        SchemaValidationError: If required columns missing after mapping
    """
    logger.info(f"Normalizing API response for dataset_type={dataset_type}")

    # Define field mappings for each dataset type
    field_mappings = {
        "enrolment": {
            "enrollment_date": "date",
            "state_name": "state",
            "district_name": "district",
            "pin_code": "pincode",
            "age_group_0_5": "age_0_5",
            "age_group_5_17": "age_5_17",
            "age_group_18_greater": "age_18_greater",
        },
        "demographic": {
            "update_date": "date",
            "state_name": "state",
            "district_name": "district",
            "pin_code": "pincode",
            "demo_updates_5_17": "demo_age_5_17",
            "demo_updates_17_plus": "demo_age_17_",
        },
        "biometric": {
            "update_date": "date",
            "state_name": "state",
            "district_name": "district",
            "pin_code": "pincode",
            "bio_updates_5_17": "bio_age_5_17",
            "bio_updates_17_plus": "bio_age_17_",
        },
    }

    if dataset_type not in field_mappings:
        raise ValueError(f"Invalid dataset_type: {dataset_type}")

    # Get mapping for this dataset type
    mapping = field_mappings[dataset_type]

    # Rename columns (only rename if column exists in df)
    rename_dict = {old: new for old, new in mapping.items() if old in df.columns}
    df = df.rename(columns=rename_dict)

    logger.debug(f"Renamed {len(rename_dict)} columns using field mapping")

    # Validate required columns
    required_columns = ["date", "state", "district"]
    missing_cols = set(required_columns) - set(df.columns)
    if missing_cols:
        error_msg = f"Missing required columns after normalization: {missing_cols}"
        logger.error(error_msg)
        raise SchemaValidationError(error_msg)

    # Convert types
    df["date"] = pd.to_datetime(df["date"])
    df["state"] = df["state"].astype(str)
    df["district"] = df["district"].astype(str)

    logger.info(f"Normalized {len(df)} rows with correct types")

    return df
