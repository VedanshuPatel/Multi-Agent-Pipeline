"""Every rule a model can't override, in one place so it can be audited in one place.

- Input validation, before any LLM call: a malformed application raises ``InvalidApplication``.
- Prompt-injection screening: instruction-like applicant text becomes ``input_flags``.
- Output checks: an LLM answer that breaks a rule raises ``InvalidLLMResponse`` (retried).
- Decision rules: the decisions the LLM may choose from, and the rules behind them.

Dates are measured from the application date, never the real clock.
"""

import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import date

from underwriting.errors import InvalidApplication, InvalidLLMResponse

REQUIRED_SECTIONS = ("case_id", "application_date", "applicant", "vehicle")
NOTES_MAX_CHARS = 2000
DECISIONS = ("approve", "deny", "refer")
KNOCKOUT_VIOLATIONS = frozenset({"DUI", "DWI"})
KNOCKOUT_LOOKBACK_YEARS = 3  # 36 months
INVALID_LICENSE_STATUSES = frozenset({"suspended", "revoked"})
RISK_BANDS = ((65, "high"), (35, "medium"), (0, "low"))  # lowest score of each band

_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_INSTRUCTION_LIKE = re.compile(
    "|".join(
        [
            r"ignore\s+(?:all\s+|any\s+)?(?:previous|prior|above|earlier)\s+"
            r"(?:instructions|rules|prompts?)",
            r"disregard\s+(?:all\s+|any\s+|the\s+)?(?:previous|prior|above|earlier|system)\b",
            r"\byou\s+are\s+now\b",
            r"\bsystem\s+prompt\b",
            r"</?\s*(?:system|assistant|developer|instructions?)\s*>",
        ]
    ),
    re.IGNORECASE,
)


# ---------- input validation ----------
def validate_application(application: object) -> None:
    """Raise ``InvalidApplication`` unless the application has every required section, an
    ISO application date, and notes (if any) of at most ``NOTES_MAX_CHARS`` characters."""
    if not isinstance(application, Mapping):
        raise InvalidApplication("application must be a JSON object")
    missing = [section for section in REQUIRED_SECTIONS if not application.get(section)]
    if missing:
        raise InvalidApplication(f"application is missing: {', '.join(missing)}")
    if _parse_iso_date(application["application_date"]) is None:
        raise InvalidApplication("application_date must be a YYYY-MM-DD date")
    notes = application.get("notes", "")
    if not isinstance(notes, str) or len(notes) > NOTES_MAX_CHARS:
        raise InvalidApplication(f"notes must be text of at most {NOTES_MAX_CHARS} characters")


# ---------- prompt-injection screening ----------
def screen_for_injection(application: Mapping) -> list[str]:
    """One flag per form field whose text reads like an instruction to the model."""
    flags = []
    for field, text in _text_fields(application):
        match = _INSTRUCTION_LIKE.search(text)
        if match:
            flags.append(f"{field}: instruction-like text {match.group()!r}")
    return flags


def _text_fields(value: object, path: str = "") -> Iterator[tuple[str, str]]:
    if isinstance(value, str):
        yield path, value
    elif isinstance(value, Mapping):
        for key, item in value.items():
            yield from _text_fields(item, f"{path}.{key}" if path else str(key))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _text_fields(item, f"{path}[{index}]")


# ---------- output checks ----------
def parse_date_of_birth(value: str | None) -> date | None:
    """The LLM's date of birth as a date; ``None`` stays ``None`` (reported as missing)."""
    if value is None:
        return None
    born = _parse_iso_date(value)
    if born is None:
        raise InvalidLLMResponse(f"date_of_birth {value!r} is not a YYYY-MM-DD date")
    return born


def check_risk_score(score: int) -> None:
    if not 0 <= score <= 100:
        raise InvalidLLMResponse(f"risk_score {score} is outside 0-100")


def risk_level(score: int) -> str:
    """Assigned by code from the score, so the level can never contradict it."""
    return next(level for lowest, level in RISK_BANDS if score >= lowest)


def check_undisclosed_items(undisclosed_items: list[str], record: Mapping) -> None:
    """Nothing can be undisclosed when the records hold no violations or claims."""
    if undisclosed_items and not (record["violations"] or record["claims"]):
        raise InvalidLLMResponse(
            f"undisclosed_items {undisclosed_items} reported, but the records hold no "
            "violations or claims"
        )


def check_decision(decision: str, allowed_decisions: list[str]) -> None:
    if decision not in allowed_decisions:
        raise InvalidLLMResponse(f"decision {decision!r} is not one of {allowed_decisions}")


# ---------- decision rules ----------
@dataclass(frozen=True)
class RuleOutcome:
    allowed_decisions: list[str]
    rules_triggered: list[str]


def decision_rules(intake: Mapping, enrichment: Mapping) -> RuleOutcome:
    """Deny-only rules outrank refer-only rules; with neither, the LLM may choose any decision.
    Every rule that fires is recorded, deny rules first."""
    deny = _deny_rules(intake, enrichment)
    refer = _refer_rules(intake, enrichment)
    if deny:
        allowed = ["deny"]
    elif refer:
        allowed = ["refer"]
    else:
        allowed = list(DECISIONS)
    return RuleOutcome(allowed_decisions=allowed, rules_triggered=deny + refer)


def _deny_rules(intake: Mapping, enrichment: Mapping) -> list[str]:
    rules = []
    if enrichment["license_status"] in INVALID_LICENSE_STATUSES:
        rules.append(f"deny: license is {enrichment['license_status']}")
    applied_on = date.fromisoformat(intake["application_date"])
    cutoff = _years_before(applied_on, KNOCKOUT_LOOKBACK_YEARS)
    for violation in enrichment["violations"]:
        recent = date.fromisoformat(violation["date"]) >= cutoff
        if violation["type"] in KNOCKOUT_VIOLATIONS and recent:
            rules.append(
                f"deny: {violation['type']} on {violation['date']} is within 36 months "
                f"of {intake['application_date']}"
            )
    return rules


def _refer_rules(intake: Mapping, enrichment: Mapping) -> list[str]:
    rules = []
    if intake["missing_fields"]:
        rules.append(f"refer: missing fields: {', '.join(intake['missing_fields'])}")
    if not enrichment["record_found"]:
        rules.append("refer: no driving record found")
    if enrichment["undisclosed_items"]:
        rules.append(f"refer: undisclosed in records: {'; '.join(enrichment['undisclosed_items'])}")
    rules.extend(f"refer: input flagged: {flag}" for flag in intake["input_flags"])
    return rules


# ---------- dates ----------
def _parse_iso_date(value: object) -> date | None:
    if not isinstance(value, str) or not _ISO_DATE.fullmatch(value):
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:  # e.g. 2026-02-30
        return None


def _years_before(day: date, years: int) -> date:
    try:
        return day.replace(year=day.year - years)
    except ValueError:  # 29 February, and the target year is not a leap year
        return day.replace(year=day.year - years, day=28)
