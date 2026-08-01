"""Resume distribution nodes for intelligent hiring manager interactions.

This module implements the Intelligent Resume Distribution System (Hybrid Approach):
- Mode 1 (Education): Pure teaching, zero resume mentions
- Mode 2 (Hiring Signals): Education + subtle availability mention when signals detected
- Mode 3 (Explicit Request): Immediate resume distribution without qualification

See docs/features/INTELLIGENT_RESUME_DISTRIBUTION.md for full specification.
See docs/context/CONVERSATION_PERSONALITY.md Section 6.1 for behavioral modes.

Philosophy: "Portfolia needs to mainly offer education on generative AI applications;
she only goes deeper if the user asks for the resume to be sent."
"""

from __future__ import annotations
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from assistant.state.conversation_state import ConversationState


def extract_email_from_query(query: str) -> str:
    """Extract email address from user query if provided.

    Args:
        query: User query that may contain email

    Returns:
        Email address if found, empty string otherwise
    """
    email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
    match = re.search(email_pattern, query)
    return match.group(0) if match else ""


def extract_name_from_query(query: str) -> str:
    """Extract name from user query if provided (simple heuristic).

    Args:
        query: User query that may contain name

    Returns:
        Name if detected, empty string otherwise
    """
    # Simple pattern: "My name is X" or "I'm X" (case-insensitive)
    name_patterns = [
        r'(?:my name is|i\'m|this is)\s+([A-Z][a-z]+(?: [A-Z][a-z]+)?)',
    ]

    for pattern in name_patterns:
        match = re.search(pattern, query, re.IGNORECASE)
        if match:
            return match.group(1)

    return ""


def should_gather_job_details(state: ConversationState) -> bool:
    """Determine if we should ask for job details (post-interest gathering).

    Job details are gathered AFTER the user has expressed interest in Noah
    (resume sent) to help Noah prepare for the conversation. This is done
    naturally and conversationally, not as an interrogation.

    Conditions for gathering:
    1. Resume has been sent (user expressed explicit interest)
    2. Job details not yet gathered (first time only)
    3. Not confessing crush (wrong context)

    Returns:
        True if we should naturally ask about company/position
    """
    # Only gather after resume sent (user expressed interest)
    if not state.get("resume_sent", False):
        return False

    # Only gather once (check if we already have company info)
    job_details = state.get("job_details", {})
    if job_details.get("company"):
        return False

    # Don't gather in confession context
    if state.get("role") == "confession":
        return False

    return True


def get_job_details_prompt() -> str:
    """Generate natural job details gathering prompt.

    This prompt is added to the LLM's system instructions AFTER resume sent
    to naturally ask about the hiring context. The tone is conversational,
    not interrogative.

    Returns:
        Additional system instruction for gathering job details
    """
    return """
IMPORTANT: The user has requested Noah's resume (sent successfully).
Now, to help Noah prepare for your conversation, naturally ask about the hiring context.

Add this to the END of your response (after answering their question):

"Just curious — what company are you with? And what's the position you're hiring for?"

Keep it conversational and friendly. If they don't want to share, that's completely fine.
The goal is to help Noah understand the context, not to interrogate.
"""


def extract_job_details_from_query(state: ConversationState) -> ConversationState:
    """Extract job details from user query after resume sent.

    This function uses simple heuristics to extract company name, position,
    and other details when the user responds to the job details prompt.

    Patterns detected:
    - Company: "I'm with [Company]", "at [Company]", "[Company] is"
    - Position: "[Title] role", "[Title] position", "hiring a/an [Title]"
    - Timeline: "immediately", "ASAP", "in X weeks/months"

    Args:
        state: ConversationState with query containing potential job details

    Returns:
        Updated state with job_details populated if extracted
    """
    query = state.get("query", "")
    if not query:
        return state

    job_details = state.get("job_details", {})

    # Extract company name (case-insensitive)
    company_patterns = [
        r'(?:i\'m with|with)\s+([A-Z][A-Za-z0-9\s&.]+?)(?:\s*,|\s+(?:and|hiring|looking))',
        r'(?:i work at|at)\s+([A-Z][A-Za-z0-9\s&.]+?)(?:\s*,|\s+(?:and|hiring))',
        r'([A-Z][A-Za-z0-9\s&.,]+?)\s+(?:is hiring|is looking)',
        r'(?:company is|our company is)\s+([A-Z][A-Za-z0-9\s&.,]+)',
        r'(?:for)\s+([A-Z][A-Za-z0-9\s&.]+?)(?:\s+(?:and|,|hiring))',
    ]
    for pattern in company_patterns:
        match = re.search(pattern, query, re.IGNORECASE)
        if match:
            company = match.group(1).strip()
            # Clean up common false positives
            if len(company) > 2 and company not in ['The', 'A', 'An', 'We', 'They', 'I']:
                job_details["company"] = company
                break

    # Extract position/title
    position_patterns = [
        r'(?:position is|role is)\s+([A-Z][A-Za-z\s]+(?:Engineer|Developer|Manager|Specialist|Architect)?)',
        r'(?:hiring (?:a|an|for))\s+([A-Z][A-Za-z\s]+(?:Engineer|Developer|Manager|Specialist|Architect)?)',
        r'([A-Z][A-Za-z\s]+?)\s+(?:role|position)(?:\s|,|\.|!|\?)',
        r'(?:for (?:the|a|an))\s+([A-Z][A-Za-z\s]+?)(?:\s+(?:role|position))',
    ]
    for pattern in position_patterns:
        match = re.search(pattern, query, re.IGNORECASE)
        if match:
            position = match.group(1).strip()
            if len(position) > 2:
                job_details["position"] = position
                break

    # Extract timeline
    timeline_patterns = [
        r'\b(immediately|ASAP|as soon as possible)\b',
        r'(?:start|begin|available)\s+(?:in\s+)?(\d+\s+(?:weeks?|months?))',
        r'(?:within|in)\s+(\d+\s+(?:weeks?|months?))',
    ]
    for pattern in timeline_patterns:
        match = re.search(pattern, query, re.IGNORECASE)
        if match:
            timeline = match.group(0).strip()
            job_details["timeline"] = timeline
            break

    # Return state with updated job_details
    state["job_details"] = job_details
    return state
