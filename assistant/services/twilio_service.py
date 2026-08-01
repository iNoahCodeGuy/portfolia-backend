"""Twilio SMS service for notifications.

Thin wrapper around the Twilio API used by the capture notification path
(assistant/flows/capture/notifications.py) to text Noah about new leads
and crush confessions. Degrades gracefully: if credentials are missing,
`enabled` is False and send_sms() logs instead of sending.

Environment Variables:
- TWILIO_ACCOUNT_SID: Twilio account SID
- TWILIO_AUTH_TOKEN: Twilio auth token
- TWILIO_FROM (or TWILIO_PHONE_NUMBER): Sender number (E.164 format)
"""

import os
import logging
from typing import Optional, Dict, Any
from datetime import datetime

try:
    from twilio.rest import Client
    from twilio.base.exceptions import TwilioRestException
    TWILIO_AVAILABLE = True
except ImportError:
    TWILIO_AVAILABLE = False
    logging.warning("Twilio package not installed. SMS functionality will be degraded.")

logger = logging.getLogger(__name__)


class TwilioService:
    """Twilio SMS service wrapper."""

    def __init__(self):
        """Initialize Twilio service from the central settings object."""
        from assistant.config.supabase_config import supabase_settings
        self.account_sid = supabase_settings.twilio_account_sid or None
        self.auth_token = supabase_settings.twilio_auth_token or None
        self.from_phone = supabase_settings.twilio_from_number or None
        self.admin_phone = supabase_settings.admin_phone or None

        if not TWILIO_AVAILABLE:
            logger.warning("Twilio package not available. Install with: pip install twilio")
            self.enabled = False
            return

        if not all([self.account_sid, self.auth_token, self.from_phone]):
            logger.warning("Twilio credentials not set. SMS functionality disabled.")
            self.enabled = False
            return

        try:
            self.client = Client(self.account_sid, self.auth_token)
            self.enabled = True
            logger.info(f"TwilioService initialized. From: {self.from_phone}")

        except Exception as e:
            logger.error(f"Failed to initialize Twilio client: {e}")
            self.enabled = False

    def send_sms(
        self,
        to_phone: str,
        message: str,
        from_phone: Optional[str] = None
    ) -> Dict[str, Any]:
        """Send an SMS via Twilio.

        Args:
            to_phone: Recipient phone number (E.164 format: +1-555-0123)
            message: SMS message text (max 1600 characters)
            from_phone: Sender phone (defaults to configured number)

        Returns:
            Dict with status and message SID

        Raises:
            Exception: If SMS sending fails

        Note:
            Phone numbers must be in E.164 format: +[country code][number]
            Example: +14155552671 for US number
        """
        if not self.enabled:
            logger.warning(f"SMS service disabled. Would send: {message[:50]}... to {to_phone}")
            return {'status': 'disabled', 'message': 'SMS service not configured'}

        # Validate phone number format
        if not to_phone.startswith('+'):
            logger.warning(f"Phone number should be in E.164 format: {to_phone}")
            to_phone = f"+1{to_phone.replace('-', '').replace(' ', '')}"  # Assume US if not specified

        try:
            sms = self.client.messages.create(
                body=message,
                from_=from_phone or self.from_phone,
                to=to_phone
            )

            logger.info(f"SMS sent to {to_phone} (SID: {sms.sid}, Status: {sms.status})")

            return {
                'status': 'sent',
                'message_sid': sms.sid,
                'to': to_phone,
                'delivery_status': sms.status,
                'message_preview': message[:50]
            }

        except TwilioRestException as e:
            logger.error(f"Twilio API error sending to {to_phone}: {e.msg}")
            raise Exception(f"SMS sending failed: {e.msg}")

        except Exception as e:
            logger.error(f"Failed to send SMS to {to_phone}: {e}")
            raise Exception(f"SMS sending failed: {e}")

    def health_check(self) -> Dict[str, Any]:
        """Check if Twilio service is healthy.

        Returns:
            Dict with status and configuration info

        This checks:
        - Package availability
        - Credentials configured
        - Account status (via API)
        """
        if not self.enabled:
            return {
                'status': 'disabled',
                'reason': 'Credentials not configured or package not installed',
                'package_available': TWILIO_AVAILABLE
            }

        try:
            # Test API connection by fetching account info
            account = self.client.api.accounts(self.account_sid).fetch()

            return {
                'status': 'healthy',
                'account_status': account.status,
                'from_phone': self.from_phone,
                'admin_phone': self.admin_phone,
                'package_available': TWILIO_AVAILABLE
            }

        except Exception as e:
            return {
                'status': 'unhealthy',
                'reason': str(e),
                'package_available': TWILIO_AVAILABLE
            }


# Global instance for convenience
_twilio_service = None

def get_twilio_service() -> TwilioService:
    """Get or create global Twilio service instance.

    Returns:
        TwilioService instance

    Example:
        from services import get_twilio_service

        twilio = get_twilio_service()
        twilio.send_contact_alert(...)
    """
    global _twilio_service
    if _twilio_service is None:
        _twilio_service = TwilioService()
    return _twilio_service
