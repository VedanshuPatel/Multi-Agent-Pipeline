"""Recommendation agent: approve, deny or refer, within limits set by the decision rules."""

from underwriting import guardrails, prompts
from underwriting.llm import LLM
from underwriting.models import RecommendationDecision


def recommendation_agent(intake: dict, enrichment: dict, risk: dict, llm: LLM) -> dict:
    """Let the LLM choose among the decisions the rules allow; code rejects any other choice
    and records the rules behind the allowed set."""
    if not intake or not enrichment or not risk:
        raise ValueError("recommendation needs the intake, enrichment and risk records")
    rules = guardrails.decision_rules(intake, enrichment)
    case = {
        "allowed_decisions": rules.allowed_decisions,
        "rules_triggered": rules.rules_triggered,
        "intake": intake,
        "enrichment": enrichment,
        "risk": risk,
    }
    answer = llm(
        instructions=prompts.RECOMMENDATION.instructions,
        prompt=prompts.render(case),
        schema=RecommendationDecision,
    ).output
    guardrails.check_decision(answer.decision, rules.allowed_decisions)
    return {
        "decision": answer.decision,
        "allowed_decisions": rules.allowed_decisions,
        "rules_triggered": rules.rules_triggered,
        "rationale": answer.rationale,
        "needs_human_review": answer.decision == "refer",
        "decided_by": "recommendation_agent",
    }
