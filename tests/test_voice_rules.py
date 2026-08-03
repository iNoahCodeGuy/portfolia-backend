"""Behavioral tests for the voice compliance enforcer.

Seam: `_enforce_voice_rules`, a pure function applied to every answer in
stage6's format_answer. No doubles needed — nothing here crosses a network
boundary.

Regression origin: two inline-menu regexes were loose enough to match
ordinary prose and amputate it mid-clause. A whether-optional
"that's X, Y, or Z" form ate everything after the first comma of
"..., that's fine, but I can't tell you much..."; a bare "from X to Y to Z"
form reduced "The pipeline went from classification to retrieval to
generation." to "The pipeline went". Both shipped truncated answers to
visitors. The patterns now require an explicit menu cue, and any match
containing a clause conjunction is refused.
"""

import pytest

from assistant.flows.node_logic.util_voice import _enforce_voice_rules


class TestTruncationRegressions:
    """Sentences the old patterns amputated. All must survive verbatim."""

    def test_thats_fine_but_clause_survives(self):
        # The live specimen from 2026-07-28: everything from ", that's fine"
        # onward was deleted, leaving a dangling sentence fragment.
        text = (
            "I'm built to answer questions about Noah's engineering work, the "
            "projects he's built, and the technical architecture behind this "
            "system. If you're just testing to see what happens, that's fine, "
            "but I can't tell you much from random keystrokes or fire emojis."
        )
        assert _enforce_voice_rules(text) == text

    def test_from_x_to_y_to_z_prose_survives(self):
        text = "The pipeline went from classification to retrieval to generation."
        assert _enforce_voice_rules(text) == text

    def test_from_x_to_y_to_z_mid_paragraph_survives(self):
        text = (
            "Data flows from ingestion to embedding to retrieval. "
            "Each stage validates its input."
        )
        assert _enforce_voice_rules(text) == text

    def test_thats_a_b_or_c_without_menu_cue_survives(self):
        # List-shaped but honest prose: no "whether"/"ranging from" cue.
        text = (
            "The honest answer is that it's feature engineering, "
            "cross-validation, or threshold tuning that moves recall."
        )
        assert _enforce_voice_rules(text) == text

    @pytest.mark.parametrize(
        "text",
        [
            # Analytic conditionals: "whether it's A, B, or C" as a verb
            # complement is honest prose, not an offer-menu. The old pattern
            # reduced each of these to a fragment ("The interesting question
            # is."). The comma-before-"whether" requirement saves them.
            "The interesting question is whether it's the embeddings, the thresholds, or the prompt.",
            "Grounding validation checks whether it's supported by a chunk, a figure, or nothing at all.",
            "That depends on whether it's a data role, an engineering role, or something hybrid.",
            "I don't know whether it's the data, the model, or the prompt that fails first. The logs will say.",
        ],
    )
    def test_analytic_whether_clause_survives(self, text):
        assert _enforce_voice_rules(text) == text

    def test_menu_cue_cannot_chain_across_sentences(self):
        # `.+?` used to match periods, so a cue in one sentence chained to
        # list punctuation in the next and deleted both ("He asked.").
        text = (
            "He asked, whether it's ready is another matter. "
            "Try the demo, poke the retrieval, or read the code."
        )
        result = _enforce_voice_rules(text)
        assert "Try the demo, poke the retrieval, or read the code." in result

    def test_numeric_range_with_ranging_cue_survives(self):
        # "ranging from 48% to 58% ... to ..." wears the option-spread shape;
        # the digit disqualifier marks it as a metric, not a menu.
        text = (
            "The Naive Bayes variants tested class weights, with recall "
            "ranging from 48% to 58% depending on how you tune the threshold "
            "to favor catching leavers."
        )
        assert _enforce_voice_rules(text) == text

    def test_menu_shaped_match_with_conjunction_is_refused(self):
        # Genuinely matches the menu pattern (comma + "whether that's" +
        # A, B, or C) but contains a clause conjunction — the disqualifier
        # must refuse the strip and leave the sentence whole.
        text = (
            "I can walk you through it, whether that's the pipeline, the "
            "retrieval layer, or the prompts, but the code says it better."
        )
        assert _enforce_voice_rules(text) == text

    def test_disqualified_match_does_not_shadow_a_real_menu(self):
        # First "whether that's" match is a real sentence (conjunction), the
        # second is a genuine menu — the enforcer must skip the first and
        # still strip the second.
        text = (
            "Ask about the gate, whether that's strict, loose, or both, but "
            "judge it yourself. I can help with a range of topics, whether "
            "that's the pipeline, Noah's projects, or his career."
        )
        result = _enforce_voice_rules(text)
        assert "judge it yourself." in result
        assert "Noah's projects" not in result


class TestMenusStillStripped:
    """The enforcer's actual job must keep working after the narrowing."""

    def test_whether_thats_menu_is_stripped_and_terminated(self):
        text = (
            "I can help with a range of topics, whether that's the pipeline, "
            "Noah's projects, or his career."
        )
        result = _enforce_voice_rules(text)
        assert "whether that's" not in result
        # The strip must close the sentence it cut, not leave a fragment.
        assert result == "I can help with a range of topics."

    def test_whether_youre_interested_in_menu_is_stripped(self):
        text = (
            "Happy to dig in, whether you're interested in retrieval, "
            "generation, or the state machine."
        )
        result = _enforce_voice_rules(text)
        assert "whether you're interested" not in result
        assert result.endswith(".")

    def test_ranging_from_spread_is_stripped(self):
        text = "I cover everything, ranging from architecture to modeling to deployment."
        result = _enforce_voice_rules(text)
        assert "ranging from" not in result
        assert result == "I cover everything."

    def test_menu_in_the_middle_keeps_both_sides(self):
        text = (
            "The projects span a lot of ground, whether that's modeling, "
            "dashboards, or pipelines. The attrition model is the best entry point."
        )
        result = _enforce_voice_rules(text)
        assert "whether that's" not in result
        assert result.startswith("The projects span a lot of ground.")
        assert result.endswith("The attrition model is the best entry point.")


class TestExistingRulesUnbroken:
    """The narrowing must not loosen the enforcer's other rules."""

    def test_banned_opener_is_stripped(self):
        result = _enforce_voice_rules("Great question! The pipeline has 22 nodes.")
        assert not result.startswith("Great question")
        assert "22 nodes" in result

    def test_exclamations_capped_at_one(self):
        result = _enforce_voice_rules(
            "The model works. It ships! It runs in production! It scales!"
        )
        assert result.count("!") <= 1

    def test_interest_polling_question_is_stripped(self):
        result = _enforce_voice_rules(
            "The stack is Python and Supabase. What kind of projects interests you most?"
        )
        assert "interests you" not in result
        assert "Python and Supabase" in result

    def test_empty_text_passes_through(self):
        assert _enforce_voice_rules("") == ""


class TestOnePersonaAcrossGenerationPaths:
    """The persona must be defined once, or the voice forks by code path.

    Regression: chain_of_thought carried a second full persona prompt that
    opened "You are witty, confident, warm" and instructed the model to "End
    with 2-3 specific follow-up options" — the exact menu ending the main
    persona bans as a critical error. _should_use_chain_of_thought fires on
    "how", "explain", and long conversations, so a large share of real
    traffic got the contradicting voice.
    """

    def test_chain_of_thought_prompts_carry_no_persona(self):
        """Checks the module's prompt constants, not its comments."""
        from assistant.flows.node_logic import chain_of_thought

        prompts = {
            name: value
            for name, value in vars(chain_of_thought).items()
            if isinstance(value, str) and not name.startswith("__")
        }
        assert prompts, "expected prompt constants to inspect"

        banned = ("you are portfolia", "you are witty", "end with 2-3")
        for name, text in prompts.items():
            lowered = text.lower()
            for phrase in banned:
                assert phrase not in lowered, (
                    f"{name} contains {phrase!r}: the persona is defined once, "
                    "in ResponseGenerator._build_role_prompt"
                )

    def test_reasoning_instructions_are_additions_not_a_persona(self):
        """What CoT contributes is reasoning context, not voice or identity."""
        from assistant.flows.node_logic.chain_of_thought import REASONING_INSTRUCTIONS

        lowered = REASONING_INSTRUCTIONS.lower()
        for persona_marker in ("you are portfolia", "witty", "first person", "noah's complete project list"):
            assert persona_marker not in lowered, (
                f"{persona_marker!r} belongs to the canonical persona prompt, "
                "not to the reasoning additions"
            )

    def test_both_paths_generate_through_the_same_response_generator(self):
        """CoT calls generate_contextual_response rather than the LLM directly,
        so it inherits _build_role_prompt's persona."""
        import inspect

        from assistant.flows.node_logic.chain_of_thought import generate_with_reasoning

        source = inspect.getsource(generate_with_reasoning)
        assert "response_generator.generate_contextual_response(" in source
        assert "llm.invoke(" not in source, (
            "generation must not bypass the shared prompt builder"
        )
