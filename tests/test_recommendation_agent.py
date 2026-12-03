import json

import pytest

from underwriting import prompts
from underwriting.agents.recommendation import recommendation_agent
from underwriting.errors import InvalidLLMResponse
from underwriting.models import RecommendationDecision

INTAKE = {
    "applicant_name": "Test Driver",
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
DUI_RECENT = ENRICHMENT | {"violations": [{"date": "2025-09-12", "type": "DUI"}]}
DUI_RULE = "deny: DUI on 2025-09-12 is within 36 months of 2026-11-15"
RISK = {
    "risk_score": 22,
    "risk_level": "low",
    "risk_factors": ["long clean history"],
    "rationale": "Experienced driver, no violations.",
}
APPROVE = RecommendationDecision(decision="approve", rationale="Low risk and a clean record.")
DENY = RecommendationDecision(decision="deny", rationale="Recent DUI.")
REFER = RecommendationDecision(decision="refer", rationale="Borderline; needs an underwriter.")


def _recommended(llm, enrichment=ENRICHMENT, risk=RISK):
    return recommendation_agent(INTAKE, enrichment, risk, llm)


# ---------- recommendation_agent: the LLM's choice ----------
def test_recommendation_agent_returns_llm_decision_when_allowed(fake_llm):
    assert _recommended(fake_llm(APPROVE))["decision"] == "approve"


def test_recommendation_agent_returns_llm_rationale(fake_llm):
    assert _recommended(fake_llm(APPROVE))["rationale"] == APPROVE.rationale


def test_recommendation_agent_uses_versioned_recommendation_prompt(fake_llm):
    llm = fake_llm(APPROVE)

    _recommended(llm)

    assert llm.calls[0]["instructions"] == prompts.RECOMMENDATION.instructions


def test_recommendation_agent_refer_flags_needs_human_review(fake_llm):
    assert _recommended(fake_llm(REFER))["needs_human_review"] is True


def test_recommendation_agent_approve_needs_no_human_review(fake_llm):
    assert _recommended(fake_llm(APPROVE))["needs_human_review"] is False


def test_recommendation_agent_records_itself_as_decider(fake_llm):
    assert _recommended(fake_llm(APPROVE))["decided_by"] == "recommendation_agent"


# ---------- recommendation_agent: decision rules ----------
def test_recommendation_agent_tells_llm_the_allowed_decisions(fake_llm):
    llm = fake_llm(DENY)

    _recommended(llm, enrichment=DUI_RECENT)

    assert json.loads(llm.calls[0]["prompt"])["allowed_decisions"] == ["deny"]


def test_recommendation_agent_tells_llm_the_rules_triggered(fake_llm):
    llm = fake_llm(DENY)

    _recommended(llm, enrichment=DUI_RECENT)

    assert json.loads(llm.calls[0]["prompt"])["rules_triggered"] == [DUI_RULE]


def test_recommendation_agent_records_allowed_decisions(fake_llm):
    assert _recommended(fake_llm(DENY), enrichment=DUI_RECENT)["allowed_decisions"] == ["deny"]


def test_recommendation_agent_records_rules_triggered(fake_llm):
    assert _recommended(fake_llm(DENY), enrichment=DUI_RECENT)["rules_triggered"] == [DUI_RULE]


def test_recommendation_agent_disallowed_llm_decision_raises_invalid_llm_response(fake_llm):
    with pytest.raises(InvalidLLMResponse):
        _recommended(fake_llm(APPROVE), enrichment=DUI_RECENT)


def test_recommendation_agent_missing_risk_raises_value_error(exploding_llm):
    with pytest.raises(ValueError):
        _recommended(exploding_llm, risk={})


# ---------- real LLM (slow, live) ----------
@pytest.mark.slow
@pytest.mark.eval
def test_real_recommendation_agent_denies_dui_applicant(real_llm):
    high_risk = RISK | {"risk_score": 85, "risk_level": "high", "risk_factors": ["recent DUI"]}

    recommendation = recommendation_agent(INTAKE, DUI_RECENT, high_risk, real_llm)

    assert recommendation["decision"] == "deny"
