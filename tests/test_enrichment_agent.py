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


class FakeDriverRecords:
    """A DriverRecordRepository over a dict that remembers every license looked up."""

    def __init__(self, records):
        self.looked_up = []
        self._records = records

    def find(self, license_number):
        self.looked_up.append(license_number)
        return self._records.get(license_number)


def _enriched(llm, intake=INTAKE, records=None):
    records = records if records is not None else FakeDriverRecords({"D5550199": RECORD})
    return enrichment_agent(intake, records, llm)


# ---------- enrichment_agent: records found ----------
def test_enrichment_agent_looks_up_record_by_intake_license_number(fake_llm):
    records = FakeDriverRecords({"D5550199": RECORD})

    _enriched(fake_llm(ASSESSMENT), records=records)

    assert records.looked_up == ["D5550199"]


def test_enrichment_agent_includes_found_violations_unchanged(fake_llm):
    assert _enriched(fake_llm(ASSESSMENT))["violations"] == RECORD["violations"]


def test_enrichment_agent_includes_found_license_status(fake_llm):
    assert _enriched(fake_llm(ASSESSMENT))["license_status"] == "valid"


def test_enrichment_agent_sends_records_to_llm(fake_llm):
    llm = fake_llm(ASSESSMENT)

    _enriched(llm)

    assert json.loads(llm.calls[0]["prompt"])["records"] == RECORD


def test_enrichment_agent_uses_versioned_enrichment_prompt(fake_llm):
    llm = fake_llm(ASSESSMENT)

    _enriched(llm)

    assert llm.calls[0]["instructions"] == prompts.ENRICHMENT.instructions


def test_enrichment_agent_returns_llm_undisclosed_items(fake_llm):
    assert _enriched(fake_llm(ASSESSMENT))["undisclosed_items"] == ASSESSMENT.undisclosed_items


def test_enrichment_agent_undisclosed_items_against_clean_record_raise_invalid_llm_response(
    fake_llm,
):
    records = FakeDriverRecords({"D5550199": CLEAN_RECORD})

    with pytest.raises(InvalidLLMResponse):
        _enriched(fake_llm(ASSESSMENT), records=records)


# ---------- enrichment_agent: no record ----------
def test_enrichment_agent_unknown_license_marks_record_not_found(exploding_llm):
    assert _enriched(exploding_llm, records=FakeDriverRecords({}))["record_found"] is False


def test_enrichment_agent_unknown_license_does_not_call_llm(exploding_llm):
    _enriched(exploding_llm, records=FakeDriverRecords({}))  # raises if the LLM is called


def test_enrichment_agent_missing_license_number_skips_lookup(exploding_llm):
    records = FakeDriverRecords({"D5550199": RECORD})

    _enriched(exploding_llm, intake=INTAKE | {"license_number": None}, records=records)

    assert records.looked_up == []


def test_enrichment_agent_not_found_results_are_independent(exploding_llm):
    first = _enriched(exploding_llm, records=FakeDriverRecords({}))
    first["violations"].append({"date": "2026-01-01", "type": "DUI"})

    second = _enriched(exploding_llm, records=FakeDriverRecords({}))

    assert second["violations"] == []


# ---------- enrichment_agent: input ----------
def test_enrichment_agent_empty_intake_raises_value_error(exploding_llm):
    with pytest.raises(ValueError):
        _enriched(exploding_llm, intake={})


def test_enrichment_agent_does_not_mutate_intake(fake_llm):
    intake = copy.deepcopy(INTAKE)

    _enriched(fake_llm(ASSESSMENT), intake=intake)

    assert intake == INTAKE


# ---------- real LLM (slow, live) ----------
@pytest.mark.slow
@pytest.mark.eval
def test_real_enrichment_agent_flags_undisclosed_claim(real_llm, driver_records):
    enrichment = enrichment_agent(INTAKE, driver_records, real_llm)

    assert len(enrichment["undisclosed_items"]) > 0
