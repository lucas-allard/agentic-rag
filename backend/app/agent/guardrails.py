"""Guardrails — safety limits and validation for the agent."""

import logging

from app.config import settings

logger = logging.getLogger(__name__)

# Topics the agent should refuse to answer
OFF_TOPIC_KEYWORDS = [
    "météo", "weather",
    "recette", "cuisine",
    "sport", "football",
    "politique", "élection",
    "jeu vidéo", "gaming",
]


def is_off_topic(question: str) -> bool:
    """Check if a question is clearly outside the agent's scope.

    Args:
        question: The user's question.

    Returns:
        True if the question appears off-topic.
    """
    lower = question.lower()
    return any(kw in lower for kw in OFF_TOPIC_KEYWORDS)


def check_step_limit(step_count: int) -> bool:
    """Check if the agent has exceeded the maximum number of steps.

    Args:
        step_count: Current step count.

    Returns:
        True if the limit is exceeded.
    """
    return step_count >= settings.agent_max_steps


def build_fallback_response(reason: str) -> str:
    """Build a graceful fallback response when the agent cannot proceed.

    Args:
        reason: Why the agent is falling back.

    Returns:
        A user-friendly fallback message.
    """
    if reason == "max_steps":
        return (
            "Je n'ai pas pu trouver une réponse complète dans les limites de recherche. "
            "Voici ce que j'ai trouvé jusqu'ici. Pourriez-vous reformuler votre question "
            "ou me donner plus de précisions ?"
        )
    if reason == "off_topic":
        return (
            "Je suis un assistant spécialisé dans les archives d'expertise industrielle "
            "de Zuhiatz Solutions. Je ne peux répondre qu'aux questions liées aux rapports "
            "d'expertise, aux sinistres et aux équipements industriels."
        )
    if reason == "service_unavailable":
        return (
            "Le service est temporairement indisponible. "
            "Veuillez réessayer dans quelques instants."
        )
    return "Une erreur inattendue s'est produite. Veuillez réessayer."


OFF_TOPIC_RESPONSE = build_fallback_response("off_topic")
MAX_STEPS_RESPONSE = build_fallback_response("max_steps")
SERVICE_UNAVAILABLE_RESPONSE = build_fallback_response("service_unavailable")
