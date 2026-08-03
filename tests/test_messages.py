"""Canonical chat_history access.

These helpers replaced 40+ hand-rolled copies of the same dict-vs-object
branch. The shapes below are the ones that actually reach the pipeline, so
this file is the contract: if a caller stops handling one of them, a test
fails here rather than a detector silently skipping a message in production.
"""

from types import SimpleNamespace

import pytest

from assistant.state.messages import (
    ASSISTANT,
    USER,
    assistant_messages,
    count_user_messages,
    iter_messages,
    last_assistant_message,
    last_user_message,
    user_messages,
)


def _langchain_message(type_: str, content: str) -> SimpleNamespace:
    """Stand-in for a LangChain HumanMessage/AIMessage."""
    return SimpleNamespace(type=type_, content=content)


API_SHAPE = [
    {"role": "user", "content": "hi"},
    {"role": "assistant", "content": "hey"},
]
LANGCHAIN_DICT_SHAPE = [
    {"type": "human", "content": "hi"},
    {"type": "ai", "content": "hey"},
]
LANGCHAIN_OBJECT_SHAPE = [
    _langchain_message("human", "hi"),
    _langchain_message("ai", "hey"),
]


@pytest.mark.parametrize(
    "history", [API_SHAPE, LANGCHAIN_DICT_SHAPE, LANGCHAIN_OBJECT_SHAPE]
)
def test_every_wire_shape_normalizes_identically(history):
    assert list(iter_messages(history)) == [(USER, "hi"), (ASSISTANT, "hey")]


def test_empty_and_missing_history_are_safe():
    for history in (None, [], ()):
        assert list(iter_messages(history)) == []
        assert last_assistant_message(history) == ""
        assert last_user_message(history) == ""
        assert count_user_messages(history) == 0


def test_unrecognizable_messages_are_skipped_not_guessed():
    """A message with no usable role is dropped: labeling it with the wrong
    speaker is worse than omitting it."""
    history = [
        {"role": "user", "content": "keep me"},
        {"content": "no role at all"},
        {"role": "system", "content": "not a conversation turn"},
        "a bare string",
    ]
    assert list(iter_messages(history)) == [(USER, "keep me")]


def test_missing_content_becomes_empty_string():
    assert list(iter_messages([{"role": "user"}])) == [(USER, "")]


def test_non_string_content_is_coerced():
    assert list(iter_messages([{"role": "user", "content": 42}])) == [(USER, "42")]


def test_last_message_helpers_pick_the_most_recent():
    history = [
        {"role": "assistant", "content": "first"},
        {"role": "user", "content": "middle"},
        {"role": "assistant", "content": "latest"},
    ]
    assert last_assistant_message(history) == "latest"
    assert last_user_message(history) == "middle"


def test_role_filters_and_counter_agree():
    history = API_SHAPE + LANGCHAIN_DICT_SHAPE
    assert user_messages(history) == ["hi", "hi"]
    assert assistant_messages(history) == ["hey", "hey"]
    assert count_user_messages(history) == 2


def test_mixed_shapes_in_one_history():
    """Real sessions mix shapes: the API sends dicts, restored backups may
    contain LangChain objects."""
    history = [
        {"role": "user", "content": "from the api"},
        _langchain_message("ai", "from langchain"),
    ]
    assert list(iter_messages(history)) == [
        (USER, "from the api"),
        (ASSISTANT, "from langchain"),
    ]
