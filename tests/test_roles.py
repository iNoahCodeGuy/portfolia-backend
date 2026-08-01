"""Role capability configuration.

Regression this file exists for: the previous version of these tests fed
`Role` enum values straight back into `role_include_code`, so it only ever
checked the dead vocabulary against itself. Meanwhile the live pipeline
passed display names like "See what Noah has built", which matched nothing —
`role_include_code` returned False for every real visitor and code snippets
never loaded. The tests below use the values the pipeline actually produces.
"""

import pytest

from assistant.agents.roles import role_include_code
from assistant.flows.node_logic.stage2_role_routing import (
    ROLE_MODES,
    TECHNICAL_ROLE_MODES,
    _ROLE_DISPLAY,
    normalize_role,
)


@pytest.mark.parametrize("role_mode", sorted(ROLE_MODES))
def test_every_role_mode_resolves_to_itself(role_mode):
    assert normalize_role(role_mode) == role_mode


@pytest.mark.parametrize("role_mode,display", sorted(_ROLE_DISPLAY.items()))
def test_display_names_round_trip_to_their_role_mode(role_mode, display):
    """The pipeline stores display names in state["role"]; capability checks
    receive that string and must resolve it back to the role_mode."""
    assert normalize_role(display) == role_mode


@pytest.mark.parametrize("role_mode,display", sorted(_ROLE_DISPLAY.items()))
def test_include_code_agrees_for_display_name_and_role_mode(role_mode, display):
    expected = role_mode in TECHNICAL_ROLE_MODES
    assert role_include_code(role_mode) is expected
    assert role_include_code(display) is expected, (
        f"display name {display!r} must behave like role_mode {role_mode!r}"
    )


def test_technical_paths_get_code():
    assert role_include_code("See what Noah has built") is True
    assert role_include_code("How I relate to Enterprise AI") is True


def test_non_technical_paths_do_not():
    assert role_include_code("Learn more about Noah") is False
    assert role_include_code("Just looking around") is False
    assert role_include_code("Confess a crush") is False


def test_legacy_and_unknown_roles_are_safe():
    """Legacy roles map to explorer (what classify_role_mode does); unknown
    input must not raise — the old implementation swallowed a ValueError."""
    assert normalize_role("Hiring Manager (technical)") == "explorer"
    assert role_include_code("Unknown Role X") is False
    assert role_include_code(None) is False
    assert role_include_code("") is False
