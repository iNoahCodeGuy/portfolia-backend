"""External services module for Noah's AI Assistant.

This module provides wrappers for external services:
- Resend: Transactional email delivery
- Twilio: SMS notifications

All services are configured via environment variables for security.
"""

from .resend_service import ResendService
from .twilio_service import TwilioService

__all__ = [
    'ResendService',
    'TwilioService'
]
