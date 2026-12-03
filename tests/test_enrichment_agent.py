import copy
import json

import pytest

from underwriting import prompts
from underwriting.agents.enrichment import enrichment_agent
from underwriting.errors import InvalidLLMResponse
from underwriting.models import EnrichmentAssessment

INTAKE = {
    "applicant_name": "Test Driver",
    "license_number": "D5550199",
    "disclosed_violations": ["speeding ticket, 2025"],
    "disclosed_claims": [],
    "application_date": "2026-11-15",
    "missing_fields": [],
    "input_flags": [],
}
RECORD = {
    "license_status": "valid",
    "violations": [{"date": "2025-07-19", "type": "speeding"}],
    "claims": [{"date": "2026-03-14", "type": "collision", "at_fault": True, "amount_usd": 8200}],
    "vehicle": {"vin": "1FA6P8CF5R5000003", "safety_rating": 4, "theft_risk": "high"},
}
CLEAN_RECORD = RECORD | {"violations": [], "claims": []}
ASSESSMENT = EnrichmentAssessment(
    undisclosed_items=["at-fault collision claim on 2026-03-14 ($8,200)"],
    summary="One speeding ticket and one recent at-fault claim on record.",
)


@pytest.fixture
def records(fake_driver_records):
    return fake_driver_records({"D5550199": RECORD})


@pytest.fixture
def no_records(fake_driver_records):
    return fake_driver_records({})


def _enriched(llm, records, intake=INTAKE):
    return enrichment_agent(intake, records, llm)


# ---------- enrichment_agent: records found ----------
def test_enrichment_agent_looks_up_record_by_intake_license_number(fake_llm, records):
    _enriched(fake_llm(ASSESSMENT), records)

    assert records.looked_up == ["D5550199"]


def test_enrichment_agent_includes_found_violations_unchanged(fake_llm, records):
    assert _enriched(fake_llm(ASSESSMENT), records)["violations"] == RECORD["violations"]


def test_enrichment_agent_includes_found_license_status(fake_llm, records):
    assert _enriched(fake_llm(ASSESSMENT), records)["license_status"] == "valid"


def test_enrichment_agent_sends_records_to_llm(fake_llm, records):
    llm = fake_llm(ASSESSMENT)

    _enriched(llm, records)

    assert json.loads(llm.calls[0]["prompt"])["records"] == RECORD


def test_enrichment_agent_uses_versioned_enrichment_prompt(fake_llm, records):
    llm = fake_llm(ASSESSMENT)

    _enriched(llm, records)

    assert llm.calls[0]["instructions"] == prompts.ENRICHMENT.instructions


def test_enrichment_agent_returns_llm_undisclosed_items(fake_llm, records):
    enrichment = _enriched(fake_llm(ASSESSMENT), records)

    assert enrichment["undisclosed_items"] == ASSESSMENT.undisclosed_items


def test_enrichment_agent_undisclosed_items_against_clean_record_raise_invalid_llm_response(
    fake_llm, fake_driver_records
):
    clean_records = fake_driver_records({"D5550199": CLEAN_RECORD})

    with pytest.raises(InvalidLLMResponse):
        _enriched(fake_llm(ASSESSMENT), clean_records)


# ---------- enrichment_agent: no record ----------
def test_enrichment_agent_unknown_license_marks_record_not_found(exploding_llm, no_records):
    assert _enriched(exploding_llm, no_records)["record_found"] is False


def test_enrichment_agent_unknown_license_does_not_call_llm(exploding_llm, no_records):
    _enriched(exploding_llm, no_records)  # raises if the LLM is called


def test_enrichment_agent_missing_license_number_skips_lookup(exploding_llm, records):
    _enriched(exploding_llm, records, intake=INTAKE | {"license_number": None})

    assert records.looked_up == []


def test_enrichment_agent_not_found_results_are_independent(exploding_llm, no_records):
    first = _enriched(exploding_llm, no_records)
    first["violations"].append({"date": "2026-01-01", "type": "DUI"})

    second = _enriched(exploding_llm, no_records)

    assert second["violations"] == []


# ---------- enrichment_agent: input ----------
def test_enrichment_agent_empty_intake_raises_value_error(exploding_llm, records):
    with pytest.raises(ValueError):
        _enriched(exploding_llm, records, intake={})


def test_enrichment_agent_does_not_mutate_intake(fake_llm, records):
    intake = copy.deepcopy(INTAKE)

    _enriched(fake_llm(ASSESSMENT), records, intake=intake)

    assert intake == INTAKE


# ---------- real LLM (slow, live) ----------
@pytest.mark.slow
@pytest.mark.eval
def test_real_enrichment_agent_flags_undisclosed_claim(real_llm, driver_records):
    enrichment = enrichment_agent(INTAKE, driver_records, real_llm)

    assert len(enrichment["undisclosed_items"]) > 0
