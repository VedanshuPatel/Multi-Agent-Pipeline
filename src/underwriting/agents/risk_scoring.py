"""Risk scoring agent: scores the applicant's risk of future claims from 0 to 100."""

from underwriting import guardrails, prompts
from underwriting.llm import LLM
from underwriting.models import RiskAssessment


def risk_scoring_agent(intake: dict, enrichment: dict, llm: LLM) -> dict:
    """Score the applicant with the LLM; code rejects a score outside 0-100 and assigns the
    risk level from the score."""
    if not intake or not enrichment:
        raise ValueError("risk scoring needs both the intake and the enrichment records")
    assessment = llm(
        instructions=prompts.RISK_SCORING.instructions,
        prompt=prompts.render({"intake": intake, "enrichment": enrichment}),
        schema=RiskAssessment,
    ).output
    guardrails.check_risk_score(assessment.risk_score)
    return assessment.model_dump() | {"risk_level": guardrails.risk_level(assessment.risk_score)}
