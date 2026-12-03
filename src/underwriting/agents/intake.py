"""Intake agent: turns a raw application into a normalized intake record."""

from datetime import date

from underwriting import guardrails, prompts
from underwriting.llm import LLM
from underwriting.models import IntakeExtraction

REQUIRED_FIELDS = ("applicant_name", "date_of_birth", "license_number", "vehicle_vin")


def intake_agent(raw_application: dict, llm: LLM) -> dict:
    """Validate the form, normalize it with the LLM, then add the facts code computes itself:
    age, missing fields, and flags for instruction-like text."""
    guardrails.validate_application(raw_application)
    input_flags = guardrails.screen_for_injection(raw_application)
    extraction = llm(
        instructions=prompts.INTAKE.instructions,
        prompt=prompts.render(raw_application),
        schema=IntakeExtraction,
    ).output
    intake = extraction.model_dump()
    intake["application_date"] = raw_application["application_date"]
    intake["age"] = _age(
        guardrails.parse_date_of_birth(intake["date_of_birth"]),
        date.fromisoformat(intake["application_date"]),
    )
    intake["missing_fields"] = [name for name in REQUIRED_FIELDS if not intake[name]]
    intake["input_flags"] = input_flags
    return intake


def _age(born: date | None, on: date) -> int | None:
    if born is None:
        return None
    return on.year - born.year - ((on.month, on.day) < (born.month, born.day))
