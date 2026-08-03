"""Role capabilities.

One question lives here: does this visitor's entry path get code snippets?

The answer keys on the canonical role-mode vocabulary
(stage2_role_routing.ROLE_MODES), not on display strings. The previous
version compared against an enum of pre-refactor display names
("Hiring Manager (technical)", "Software Developer") that classify_role_mode
stopped producing. Role(role) raised ValueError for every real visitor, so
role_include_code always returned False and code snippets silently never
loaded in production.
"""

from assistant.flows.node_logic.stage2_role_routing import (
    TECHNICAL_ROLE_MODES,
    normalize_role,
)


def role_include_code(role: str | None) -> bool:
    """Whether this role should get code snippets appended.

    Args:
        role: Either a role_mode key or a display name — normalize_role
            accepts both, so callers holding state["role"] work unchanged.
    """
    if not role:
        return False
    return normalize_role(role) in TECHNICAL_ROLE_MODES
