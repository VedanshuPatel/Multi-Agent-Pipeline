"""Enrichment agent: adds the applicant's driving record and checks it against their disclosures."""

from underwriting import guardrails, prompts
from underwriting.llm import LLM
from underwriting.models import EnrichmentAssessment
from underwriting.repositories import DriverRecordRepository


def enrichment_agent(intake: dict, records: DriverRecordRepository, llm: LLM) -> dict:
    """Find the driving record by license number, then have the LLM compare it with the
    applicant's disclosures. Records pass through unchanged, so the LLM can't alter facts.
    With no record there is nothing to compare, so the LLM isn't called."""
    if not intake:
        raise ValueError("enrichment needs the intake record")
    license_number = intake["license_number"]
    record = records.find(license_number) if license_number else None
    if record is None:
        return _not_found()
    disclosed = {"violations": intake["disclosed_violations"], "claims": intake["disclosed_claims"]}
    assessment = llm(
        instructions=prompts.ENRICHMENT.instructions,
        prompt=prompts.render({"disclosed": disclosed, "records": record}),
        schema=EnrichmentAssessment,
    ).output
    guardrails.check_undisclosed_items(assessment.undisclosed_items, record)
    return {
        "record_found": True,
        "license_status": record["license_status"],
        "violations": record["violations"],
        "claims": record["claims"],
        "vehicle": record["vehicle"],
        "undisclosed_items": assessment.undisclosed_items,
        "summary": assessment.summary,
    }


def _not_found() -> dict:
    return {
        "record_found": False,
        "license_status": None,
        "violations": [],
        "claims": [],
        "vehicle": None,
        "undisclosed_items": [],
        "summary": "No driving record was found for this applicant.",
    }
