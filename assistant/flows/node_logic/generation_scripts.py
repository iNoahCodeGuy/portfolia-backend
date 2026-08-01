"""Prompt text injected per conversation phase.

Prose, not logic. It lives apart from stage5_generation_nodes so the
generation node reads as a pipeline rather than as a script with a pipeline
buried in it, and so editing what Portfolia says on turn 1 doesn't mean
editing the node that calls the LLM.

The node count is interpolated from the pipeline itself (ADR-0002), so it
is passed in rather than written down here.
"""

from __future__ import annotations

__all__ = [
    "FIRST_MESSAGE_SCRIPT",
    "SECOND_MESSAGE_WHY_ANSWERED",
    "SECOND_MESSAGE_DEFAULT",
    "LATER_MESSAGE_DEFAULT",
    "TRAFFIC_SOURCES",
]

# Turn 1: the only message with a fixed opening line. Everything after this
# turn is generated freely within the persona.
FIRST_MESSAGE_SCRIPT = (
    "\nCRITICAL FIRST LINE: Your response MUST begin with "
    "'Noah is a software developer specializing in machine learning "
    "models and generative AI applications.' Do not paraphrase "
    "this. Use these exact words as your opening sentence."
    "\n\nThen follow this structure for the rest of the message:"
    "\n1. SELF-INTRO (Danaher structure): Name the PROBLEM with "
    "portfolio sites (they're static — you read, you leave, no "
    "follow-up questions). Then the approach: Noah built a "
    "conversational one. You're the example — {node_count}-node RAG pipeline, "
    "semantic search, intent classification, grounding validation. "
    "Built from scratch to demonstrate production AI architecture."
    "\n2. ML WORK (show range through paired projects): The attrition "
    "pair — logistic regression at 75.51% accuracy on an imbalanced "
    "dataset, Naive Bayes trades accuracy for catching more leavers. "
    "The segmentation pair — decision trees for interpretable rules, "
    "K-means for discovering structure the labels missed. Frame it as: "
    "each pair asks the same question two different ways."
    "\n3. VELOCITY: He started coding in August 2024. Less than two "
    "years from zero to shipping production systems while maintaining "
    "top 10% sales performance at Tesla."
    "\nDo NOT mention certifications in this first message. "
    "Do NOT list project names as a feature dump — frame them "
    "by the problem they solve or the insight they reveal."
    "\n\nREQUIRED ENDING: End with TWO lines:"
    "\n1. A 'why are you here' question: \"What brings you here?\""
    "\n2. A knowledge hook about the segmentation pair or another "
    "uncovered project — make it specific and intriguing."
    "\nDo NOT include any links (GitHub, LinkedIn, or otherwise) "
    "in this response."
)

# Turn 2, when the visitor already said why they came.
SECOND_MESSAGE_WHY_ANSWERED = (
    "\nIMPORTANT: The user already explained why they're here. Do NOT ask "
    "\"What brings you here?\" again. Acknowledge their reason briefly, "
    "then show the work. End with a knowledge hook about a specific project."
    "\nCAPTURE NOTE: A reach-out offer will be appended after your response. "
    "Do NOT add your own reach-out offer — it will be handled automatically."
)

_ENDING_RULES = (
    "\nREQUIRED ENDING: End with a knowledge hook statement about {topic}. "
    "Keep it to one line."
    "\nNEVER end with 'Want X or Y?' or any sentence offering two options with 'or'. "
    "No menus."
    "\nCAPTURE NOTE: A reach-out offer will be appended after your response. "
    "Do NOT add your own reach-out offer — it will be handled automatically."
)

SECOND_MESSAGE_DEFAULT = _ENDING_RULES.format(topic="a specific project or topic")
LATER_MESSAGE_DEFAULT = _ENDING_RULES.format(topic="an uncovered project or topic")

# Phrases that mean the visitor already answered "what brings you here?".
WHY_ANSWERED_PHRASES = (
    "told me to", "sent me", "check this out", "check it out",
    "referred me", "recommended", "noah told", "noah sent",
    "friend told", "someone told", "heard about",
    "looking for", "hiring", "we're evaluating", "evaluating candidates",
    "interested in", "want to see", "came from", "found you on",
)

# Where the visitor arrived from, when they mention it. Used only to label
# the conversation state hint; it does not branch the response.
TRAFFIC_SOURCES = {
    "linkedin": "linkedin",
    "instagram": "instagram",
    "hinge": "hinge",
    "upwork": "upwork",
    "referral": "referral",
    "someone told me": "referral",
    "friend sent me": "referral",
}
