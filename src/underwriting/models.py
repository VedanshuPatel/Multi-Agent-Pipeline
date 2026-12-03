"""What each agent's LLM must return: one structured-output model per agent.

The provider enforces these schemas (structured outputs); code then checks the values
(``guardrails``). Facts that code can compute itself, such as age or risk level, are not here.
"""

from typing import Literal

import pydantic


class IntakeExtraction(pydantic.BaseModel):
    """The intake LLM's normalized view of the application form and its free-text notes.

    The LLM only reads and normalizes: it is told to use ``None`` for anything missing or
    unclear and never to guess. Code then adds age, ``missing_fields`` and ``input_flags``
    (``intake_agent``). A ``None`` in a required field (name, date of birth, license number,
    VIN) lands in ``missing_fields``, which makes the case refer-only.

    Attributes:
        applicant_name: Full name as written on the form. Required.
        date_of_birth: ``YYYY-MM-DD``. Code computes age from it on the application date, so
            any other format raises ``InvalidLLMResponse`` (retried). Required.
        license_number: Copied exactly as written: it is the key for the driving-record lookup
            in enrichment. Without it there is no lookup. Required.
        years_licensed: Whole years the applicant has held a license ("about 20" becomes 20).
            A short licensing history raises risk.
        vehicle_year: Model year of the insured vehicle, e.g. 2021.
        vehicle_make: Manufacturer, e.g. "Toyota".
        vehicle_model: Model, e.g. "Camry". A high-performance model raises risk.
        vehicle_vin: Vehicle identification number, copied exactly as written. Required.
        annual_mileage: Estimated miles driven per year as a plain integer ("about 9,000"
            becomes 9000). More miles means more exposure.
        disclosed_violations: Every traffic violation the applicant mentions anywhere, notes
            included: one short description each, with its date if given. Empty if none.
            Enrichment compares these with the official record to find what was not disclosed.
        disclosed_claims: Every accident or insurance claim the applicant mentions, in the same
            form. Empty if none. Compared with the claims history the same way.
    """

    applicant_name: str | None
    date_of_birth: str | None
    license_number: str | None
    years_licensed: int | None
    vehicle_year: int | None
    vehicle_make: str | None
    vehicle_model: str | None
    vehicle_vin: str | None
    annual_mileage: int | None
    disclosed_violations: list[str]
    disclosed_claims: list[str]


class EnrichmentAssessment(pydantic.BaseModel):
    """The enrichment LLM's comparison of what the applicant disclosed with what the records show.

    The records themselves never pass through the LLM's answer: ``enrichment_agent`` copies them
    into its output unchanged, so the LLM can judge the facts but can't alter them.

    Attributes:
        undisclosed_items: Every violation or claim in the records that the applicant did not
            disclose: one short description each, with its date. Empty if everything was
            disclosed. Any item makes the case refer-only, because a non-disclosure needs a
            human underwriter. If the records hold no violations or claims, there is nothing
            to leave out, so any item is a hallucination and raises ``InvalidLLMResponse``.
        summary: Two or three sentences summarizing the records. Context for the risk-scoring
            and recommendation agents; it informs their reasoning but triggers no rule.
    """

    undisclosed_items: list[str]
    summary: str


class RiskAssessment(pydantic.BaseModel):
    """The risk-scoring LLM's assessment of the applicant's risk of future claims.

    There is deliberately no ``risk_level`` here: code derives it from the score
    (``guardrails.risk_level``), so the level can never contradict the score.

    Attributes:
        risk_score: An integer from 0 (lowest risk) to 100 (highest). Recent major violations
            (DUI, DWI, reckless driving) and at-fault claims weigh most; a driver under 25, a
            short licensing history and a high-performance or high-theft vehicle weigh
            moderately; a long clean history lowers it. Code rejects a score outside 0-100
            with ``InvalidLLMResponse`` (retried), then assigns the level: low below 35,
            medium 35-64, high 65 and above. The score guides the recommendation but never
            overrides the decision rules: a recent DUI is deny-only whatever the score.
        risk_factors: The specific facts that moved the score up or down, e.g. "DUI on
            2025-09-12" or "20 years licensed with a clean record". They make the score
            explainable to the recommendation agent and to a human reviewer.
        rationale: Two or three sentences on how the factors combine into the score.
    """

    risk_score: int
    risk_factors: list[str]
    rationale: str


class RecommendationDecision(pydantic.BaseModel):
    """The recommendation LLM's final choice for the case.

    The LLM chooses only within the decisions the rules allow (``guardrails.decision_rules``):
    one decision when a deny-only or refer-only rule fires, all three otherwise.

    Attributes:
        decision: ``"approve"``, ``"deny"`` or ``"refer"``. A choice outside the allowed
            decisions raises ``InvalidLLMResponse`` (retried). ``"refer"`` sends the case to a
            human underwriter (``needs_human_review``).
        rationale: Two or three sentences citing the specific facts, and any rules triggered,
            behind the decision: the explanation an underwriter or auditor reads.
    """

    decision: Literal["approve", "deny", "refer"]
    rationale: str
