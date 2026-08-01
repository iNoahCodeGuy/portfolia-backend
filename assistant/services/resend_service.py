"""Resend email service for transactional email.

Thin wrapper around the Resend API used by the capture notification path
(assistant/flows/capture/notifications.py) to email Noah about new leads.
Degrades gracefully: if RESEND_API_KEY is missing, `enabled` is False and
send_email() logs instead of sending.

Environment Variables:
- RESEND_API_KEY: Resend API key (https://resend.com/api-keys)
- RESEND_FROM_EMAIL: Verified sender email
"""

import os
import logging
from typing import Optional, Dict, Any
from datetime import datetime

try:
    import resend
    RESEND_AVAILABLE = True
except ImportError:
    RESEND_AVAILABLE = False
    logging.warning("Resend package not installed. Email functionality will be degraded.")

logger = logging.getLogger(__name__)


class ResendService:
    """Resend email service wrapper."""

    def __init__(self):
        """Initialize Resend service from the central settings object."""
        from assistant.config.supabase_config import supabase_settings
        self.api_key = supabase_settings.resend_api_key or None
        self.from_email = supabase_settings.resend_from_email
        # No placeholder fallback: with no admin email configured the
        # notification path skips email rather than sending to a fake address.
        self.admin_email = supabase_settings.admin_email or None

        if not RESEND_AVAILABLE:
            logger.warning("Resend package not available. Install with: pip install resend")
            self.enabled = False
            return

        if not self.api_key:
            logger.warning("RESEND_API_KEY not set. Email functionality disabled.")
            self.enabled = False
            return

        # Configure Resend
        resend.api_key = self.api_key
        self.enabled = True

        logger.info(f"ResendService initialized. From: {self.from_email}")

    def send_email(
        self,
        to_email: str,
        subject: str,
        html: str,
        from_email: Optional[str] = None,
        reply_to: Optional[str] = None
    ) -> Dict[str, Any]:
        """Send an email via Resend.

        Args:
            to_email: Recipient email address
            subject: Email subject line
            html: HTML email body
            from_email: Sender email (defaults to configured from_email)
            reply_to: Reply-to email address

        Returns:
            Dict with status and message ID

        Raises:
            Exception: If email sending fails
        """
        if not self.enabled:
            logger.warning(f"Email service disabled. Would send: {subject} to {to_email}")
            return {'status': 'disabled', 'message': 'Email service not configured'}

        try:
            params = {
                "from": from_email or self.from_email,
                "to": [to_email],
                "subject": subject,
                "html": html
            }

            if reply_to:
                params["reply_to"] = [reply_to]

            response = resend.Emails.send(params)

            logger.info(f"Email sent to {to_email}: {subject} (ID: {response.get('id')})")

            return {
                'status': 'sent',
                'message_id': response.get('id'),
                'to': to_email,
                'subject': subject
            }

        except Exception as e:
            logger.error(f"Failed to send email to {to_email}: {e}")
            raise Exception(f"Email sending failed: {e}")

    def health_check(self) -> Dict[str, Any]:
        """Check if Resend service is healthy.

        Returns:
            Dict with status and configuration info
        """
        if not self.enabled:
            return {
                'status': 'disabled',
                'reason': 'API key not configured or package not installed'
            }

        return {
            'status': 'healthy',
            'from_email': self.from_email,
            'admin_email': self.admin_email,
            'package_available': RESEND_AVAILABLE
        }


# Global instance for convenience
_resend_service = None

def get_resend_service() -> ResendService:
    """Get or create global Resend service instance.

    Returns:
        ResendService instance

    Example:
        from services import get_resend_service

        resend = get_resend_service()
        resend.send_contact_notification(...)
    """
    global _resend_service
    if _resend_service is None:
        _resend_service = ResendService()
    return _resend_service
