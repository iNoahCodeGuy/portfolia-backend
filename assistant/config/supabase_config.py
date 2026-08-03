"""Supabase configuration for Noah's AI Assistant.

This module replaces Google Cloud Platform services with Supabase:
- Cloud SQL PostgreSQL → Supabase Postgres (with pgvector extension)
- Cloud Storage → Supabase Storage
- Secret Manager → Environment variables
- Pub/Sub → Direct database writes (simpler architecture)

Environment Variables Required:
- SUPABASE_URL: Your Supabase project URL
- SUPABASE_SERVICE_ROLE_KEY: Service role key (for server-side operations)
- SUPABASE_ANON_KEY: Anonymous key (for client-side operations, optional)
- OPENAI_API_KEY: OpenAI API key for embeddings and chat
"""

import os
import logging
from typing import Optional
from dataclasses import dataclass
from dotenv import load_dotenv

# Load environment variables from .env file for local development
load_dotenv()


@dataclass
class SupabaseConfig:
    """Supabase configuration settings.

    All configuration is driven by environment variables so the same code
    runs locally and on Railway.
    """

    # Supabase connection
    url: str
    service_role_key: str
    anon_key: Optional[str] = None

    # Storage buckets
    public_bucket: str = "public"  # For images, public assets
    private_bucket: str = "private"  # For resumes, CSVs, KB data

    # Database settings
    database_name: str = "postgres"  # Default Supabase database

    def __post_init__(self):
        """Validate required configuration."""
        if not self.url:
            raise ValueError("SUPABASE_URL environment variable is required")
        if not self.service_role_key:
            raise ValueError("SUPABASE_SERVICE_ROLE_KEY environment variable is required")


class SupabaseSettings:
    """Global settings manager for Supabase integration.

    Why this approach:
    - Centralized configuration management
    - Easy environment detection (local vs production)
    - Backward compatible with existing Settings pattern
    - Clear separation between Supabase config and application config
    """

    def __init__(self):
        """Initialize settings from environment variables.

        Works the same locally (.env file), on Railway (service variables),
        and in tests (monkeypatched environment).
        """
        # Environment is declared explicitly. The previous VERCEL_ENV check
        # never fired: the backend deploys on Railway, so production ran with
        # is_production=False and therefore DEBUG-level logging.
        self.is_production = os.getenv("APP_ENV", "development").lower() == "production"

        # Supabase configuration (strip whitespace to prevent header issues)
        self.supabase_config = SupabaseConfig(
            url=os.getenv("SUPABASE_URL", "").strip(),
            service_role_key=os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip(),
            anon_key=os.getenv("SUPABASE_ANON_KEY", "").strip() if os.getenv("SUPABASE_ANON_KEY") else None
        )

        # Anthropic configuration (primary LLM provider)
        self.anthropic_api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
        self.anthropic_model = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-5-20250929").strip()

        # OpenAI configuration (for embeddings only)
        self.openai_api_key = os.getenv("OPENAI_API_KEY", "").strip()
        self.embedding_model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small").strip()

        # External services — the single place env vars for Twilio/Resend
        # are read; services take their config from these attributes.
        self.resend_api_key = os.getenv("RESEND_API_KEY", "").strip()
        # No placeholder default: an unset sender is a configuration error,
        # not a reason to send from a domain nobody owns.
        self.resend_from_email = os.getenv("RESEND_FROM_EMAIL", "").strip()
        self.admin_email = os.getenv("ADMIN_EMAIL", "").strip()
        self.twilio_account_sid = os.getenv("TWILIO_ACCOUNT_SID", "").strip()
        self.twilio_auth_token = os.getenv("TWILIO_AUTH_TOKEN", "").strip()
        # TWILIO_PHONE_NUMBER is the legacy name for TWILIO_FROM
        self.twilio_from_number = (
            os.getenv("TWILIO_FROM") or os.getenv("TWILIO_PHONE_NUMBER") or ""
        ).strip()
        self.admin_phone = os.getenv("ADMIN_PHONE_NUMBER", "").strip()
        self.noah_phone = os.getenv("NOAH_PHONE_NUMBER", "").strip()
        self.frontend_url = os.getenv("FRONTEND_URL", "").strip()

        # Empty when unset: the fight-link block omits itself rather than
        # serving a placeholder URL to a visitor.
        self.youtube_fight_link = os.getenv("YOUTUBE_FIGHT_LINK", "").strip()

        # Path to the career CSV, still used by the migration script.
        self.career_kb_path = "data/career_kb.csv"

    def validate_api_key(self):
        """Validate that OpenAI API key is present and properly formatted.

        This replaces cloud_settings.validate_api_key() from GCP version.
        Also checks for common issues like trailing newlines that cause HTTP header errors.
        """
        if not self.openai_api_key:
            raise ValueError(
                "OpenAI API key not found. Please set OPENAI_API_KEY in your .env file."
            )

        # Check for newlines that cause "Illegal header value" errors
        if '\n' in self.openai_api_key or '\r' in self.openai_api_key:
            raise ValueError(
                "OpenAI API key contains newline characters. "
                "This causes 'Illegal header value' errors in HTTP requests. "
                "Check your environment variables for trailing newlines."
            )

        return True

    def validate_supabase(self):
        """Validate that Supabase configuration is complete.

        Call this before any Supabase operations to ensure proper setup.
        Also checks for common issues like trailing newlines.
        """
        try:
            # Check if config exists and is valid
            self.supabase_config  # This will raise ValueError if invalid

            # Check for newlines or other non-printable characters
            if '\n' in self.supabase_config.url or '\r' in self.supabase_config.url:
                raise ValueError(
                    "Supabase URL contains newline characters. "
                    "Check your environment variables for trailing newlines."
                )
            if '\n' in self.supabase_config.service_role_key or '\r' in self.supabase_config.service_role_key:
                raise ValueError(
                    "Supabase service role key contains newline characters. "
                    "Check your environment variables for trailing newlines."
                )

            return True
        except ValueError as e:
            raise ValueError(
                f"Supabase configuration incomplete: {e}. "
                "Please set SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY in your .env file."
            )

    def validate_configuration(self) -> bool:
        """Validate all required configuration.

        This replaces cloud_settings.validate_configuration() from GCP version.
        """
        self.validate_api_key()
        self.validate_supabase()
        return True


def configure_logging():
    """Configure production-ready logging for the application.

    Sets up logging with appropriate levels for different environments:
    - Production (APP_ENV=production): INFO level
    - Development: DEBUG level

    Log format includes timestamp, module name, level, and message for
    easy troubleshooting in both local terminal and Vercel function logs.

    Why this approach:
    - Uses Python's built-in logging (zero dependencies)
    - Environment-aware (auto-detects production vs development)
    - Writes to stdout, which Railway captures
    - Works with LangSmith observability (logs appear in traces)

    Usage:
        ```python
        import logging
        logger = logging.getLogger(__name__)

        logger.info("User query processed successfully")
        logger.debug(f"Retrieved {len(chunks)} chunks")  # Only in dev
        logger.error("Failed to connect to Supabase")
        ```
    """
    # Detect environment (use is_production from settings if available, else check env)
    try:
        is_production = supabase_settings.is_production
    except NameError:
        # Settings not initialized yet, check env directly
        is_production = os.getenv("APP_ENV", "development").lower() == "production"

    # Set log level based on environment
    level = logging.INFO if is_production else logging.DEBUG

    # Configure root logger
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # Reduce noise from verbose third-party libraries
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)
    logging.getLogger("supabase").setLevel(logging.WARNING)

    # Silence extremely verbose HTTP/2 and networking libraries
    logging.getLogger("hpack").setLevel(logging.ERROR)  # HTTP/2 header compression (very verbose)
    logging.getLogger("hpack.hpack").setLevel(logging.ERROR)
    logging.getLogger("hpack.table").setLevel(logging.ERROR)
    logging.getLogger("urllib3").setLevel(logging.WARNING)  # HTTP connection pooling
    logging.getLogger("urllib3.connectionpool").setLevel(logging.WARNING)

    # Reduce LangSmith tracing noise in production
    logging.getLogger("langsmith").setLevel(logging.ERROR if is_production else logging.WARNING)
    logging.getLogger("langsmith.client").setLevel(logging.ERROR if is_production else logging.WARNING)
    logging.getLogger("langsmith.run_trees").setLevel(logging.ERROR if is_production else logging.WARNING)
    logging.getLogger("anthropic").setLevel(logging.WARNING)
    logging.getLogger("anthropic._base_client").setLevel(logging.WARNING)
    logging.getLogger("openai._base_client").setLevel(logging.WARNING)

    # Keep assistant.* loggers at DEBUG in development for detailed debugging
    # In production, they'll inherit the root INFO level
    if not is_production:
        logging.getLogger("assistant").setLevel(logging.DEBUG)

    # Log configuration complete (but only in debug mode to avoid spam)
    logger = logging.getLogger(__name__)
    logger.debug(f"Logging configured: level={logging.getLevelName(level)}, environment={'production' if is_production else 'development'}")


# Singleton instance
# This replaces 'cloud_settings' from the GCP implementation
supabase_settings = SupabaseSettings()


# Helper function to get Supabase client (lazy initialization)
_supabase_client = None

def get_supabase_client():
    """Get or create Supabase client instance.

    Why lazy initialization:
    - Client creation might fail if environment vars are missing
    - Tests can mock this function easily
    - Allows for client recycling/pooling in the future

    Returns:
        supabase.Client: Authenticated Supabase client

    Example:
        from config.supabase_config import get_supabase_client

        supabase = get_supabase_client()
        result = supabase.table('messages').select('*').execute()
    """
    global _supabase_client

    if _supabase_client is None:
        try:
            from supabase import create_client, Client

            config = supabase_settings.supabase_config
            _supabase_client = create_client(
                config.url,
                config.service_role_key
            )
        except ImportError:
            raise ImportError(
                "Supabase Python client not installed. "
                "Run: pip install supabase"
            )
        except Exception as e:
            raise RuntimeError(
                f"Failed to create Supabase client: {e}. "
                "Check your SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY."
            )

    return _supabase_client


# Initialize logging when module is imported
configure_logging()
