import json

import pytest

from underwriting import prompts
from underwriting.agents.risk_scoring import risk_scoring_agent
from underwriting.errors import InvalidLLMResponse
from underwriting.models import RiskAssessment

INTAKE = {
    "applicant_name": "Test Driver",
    "age": 42,
    "years_licensed": 20,
    "vehicle_make": "Toyota",
    "vehicle_model": "Camry",
    "application_date": "2026-11-15",
    "missing_fields": [],
    "input_flags": [],
}
ENRICHMENT = {
    "record_found": True,
    "license_status": "valid",
    "violations": [],
    "claims": [],
    "vehicle": {"vin": "4T1B11HK5MU000001", "safety_rating": 5, "theft_risk": "low"},
    "undisclosed_items": [],
    "summary": "Clean record: no violations or claims.",
}
DUI_ENRICHMENT = ENRICHMENT | {
    "violations": [{"date": "2025-09-12", "type": "DUI"}],
    "summary": "One DUI in September 2025.",
}
ASSESSMENT = RiskAssessment(
    risk_score=22,
    risk_factors=["20 years licensed with a clean record", "low-theft, high-safety vehicle"],
    rationale="Experienced driver with no violations or claims.",
)


def _scored(llm, enrichment=ENRICHMENT):
    return risk_scoring_agent(INTAKE, enrichment, llm)


def _with_score(score):
    return ASSESSMENT.model_copy(update={"risk_score": score})


# ---------- risk_scoring_agent ----------
def test_risk_scoring_agent_returns_llm_risk_score(fake_llm):
    assert _scored(fake_llm(ASSESSMENT))["risk_score"] == 22


def test_risk_scoring_agent_returns_llm_risk_factors(fake_llm):
    assert _scored(fake_llm(ASSESSMENT))["risk_factors"] == ASSESSMENT.risk_factors


def test_risk_scoring_agent_assigns_risk_level_from_score(fake_llm):
    assert _scored(fake_llm(_with_score(50)))["risk_level"] == "medium"


def test_risk_scoring_agent_sends_enrichment_findings_to_llm(fake_llm):
    llm = fake_llm(ASSESSMENT)

    _scored(llm)

    assert json.loads(llm.calls[0]["prompt"])["enrichment"] == ENRICHMENT


def test_risk_scoring_agent_uses_versioned_risk_scoring_prompt(fake_llm):
    llm = fake_llm(ASSESSMENT)

    _scored(llm)

    assert llm.calls[0]["instructions"] == prompts.RISK_SCORING.instructions


@pytest.mark.parametrize("score", [-1, 101], ids=["below-0", "above-100"])
def test_risk_scoring_agent_score_outside_range_raises_invalid_llm_response(fake_llm, score):
    with pytest.raises(InvalidLLMResponse):
        _scored(fake_llm(_with_score(score)))


@pytest.mark.parametrize("score", [0, 100], ids=["lowest-0", "highest-100"])
def test_risk_scoring_agent_score_at_range_bound_is_accepted(fake_llm, score):
    assert _scored(fake_llm(_with_score(score)))["risk_score"] == score


def test_risk_scoring_agent_missing_enrichment_raises_value_error(exploding_llm):
    with pytest.raises(ValueError):
        _scored(exploding_llm, enrichment={})


# ---------- real LLM (slow, live) ----------
@pytest.mark.slow
@pytest.mark.eval
def test_real_risk_scoring_agent_scores_dui_driver_above_clean_driver(real_llm):
    clean = risk_scoring_agent(INTAKE, ENRICHMENT, real_llm)

    dui = risk_scoring_agent(INTAKE, DUI_ENRICHMENT, real_llm)

    assert dui["risk_score"] > clean["risk_score"]
