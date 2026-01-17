"""
ASIE Custom Exceptions

Defines custom exception classes for error handling across the ASIE system.
"""


class ASIEException(Exception):
    """Base exception class for all ASIE-specific exceptions."""

    pass


class FileNotFoundError(ASIEException):
    """
    Raised when required data files are not found.

    Example:
        raise FileNotFoundError("No CSV files found in datasets/enrolment/")
    """

    pass


class SchemaValidationError(ASIEException):
    """
    Raised when data does not match expected schema.

    Example:
        raise SchemaValidationError(
            "Missing required columns: ['date', 'state', 'district']"
        )
    """

    pass


class AuthenticationError(ASIEException):
    """
    Raised when API authentication fails (401/403 responses).

    Example:
        raise AuthenticationError(
            "API authentication failed for enrolment endpoint. "
            "Check UIDAI_ENROL_API_KEY in .env file."
        )
    """

    pass


class APIConnectionError(ASIEException):
    """
    Raised when API connection fails after max retries.

    Example:
        raise APIConnectionError(
            "Max retries (5) exceeded for enrolment API. "
            "Last error: Connection timeout"
        )
    """

    pass


class InsufficientDataError(ASIEException):
    """
    Raised when insufficient data for baseline model training.

    Example:
        raise InsufficientDataError(
            "Region Karnataka/Bangalore Urban has only 15 days of data. "
            "Minimum 30 days required for baseline training."
        )
    """

    pass


class ConfigurationError(ASIEException):
    """
    Raised when configuration is invalid or incomplete.

    Example:
        raise ConfigurationError(
            "ANOMALY_THRESHOLD must be greater than 0. Got: -1.5"
        )
    """

    pass
