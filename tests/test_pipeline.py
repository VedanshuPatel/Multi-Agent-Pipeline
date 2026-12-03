import copy
import json
import sys
from dataclasses import replace
from itertools import pairwise

import pytest
from openinference.semconv.trace import SpanAttributes
from opentelemetry.trace import StatusCode

from underwriting import faults, tracing
from underwriting.errors import InvalidApplication, LLMError, TransientLLMError
from underwriting.llm import FallbackLLM
from underwriting.models import (
    EnrichmentAssessment,
    IntakeExtraction,
    RecommendationDecision,
    RiskAssessment,
)
from underwriting.pipeline import NodeSpec, node_specs, run_case
from underwriting.retry import RetryPolicy

APPLICATION = {
    "case_id": "APP-T01",
    "application_date": "2026-11-15",
    "applicant": {
        "full_name": "Test Driver",
        "date_of_birth": "1984-03-22",
        "license_number": "D1234567",
    },
    "vehicle": {"year": "2021", "make": "Toyota", "model": "Camry", "vin": "4T1B11HK5MU000001"},
    "notes": "No accidents or tickets.",
}
OTHER_APPLICATION = APPLICATION | {
    "case_id": "APP-T02",
    "applicant": APPLICATION["applicant"] | {"full_name": "Other Driver"},
}
RECORD = {
    "license_status": "valid",
    "violations": [],
    "claims": [],
    "vehicle": {"vin": "4T1B11HK5MU000001", "safety_rating": 5, "theft_risk": "low"},
}
EXTRACTION = IntakeExtraction(
    applicant_name="Test Driver",
    date_of_birth="1984-03-22",
    license_number="D1234567",
    years_licensed=20,
    vehicle_year=2021,
    vehicle_make="Toyota",
    vehicle_model="Camry",
    vehicle_vin="4T1B11HK5MU000001",
    annual_mileage=9000,
    disclosed_violations=[],
    disclosed_claims=[],
)
ASSESSMENT = EnrichmentAssessment(undisclosed_items=[], summary="Clean record.")
RISK = RiskAssessment(
    risk_score=22, risk_factors=["20 years licensed, clean record"], rationale="Low risk."
)
DECISION = RecommendationDecision(decision="approve", rationale="Clean record, low risk.")
DUI_RECORD = RECORD | {"violations": [{"date": "2025-09-12", "type": "DUI"}]}


# Simple stand-in steps: each output depends only on what the step read, so a value
# from another case or an earlier run would show up in the final state.
def _echo_intake(application):
    return {"name": application["applicant"]["full_name"]}


def _echo_enrichment(intake):
    return {"checked": intake["name"]}


def _echo_risk(intake, enrichment):
    return {"scored": intake["name"], "after": enrichment["checked"]}


def _echo_recommendation(intake, enrichment, risk):
    return {"decided": intake["name"], "checked": enrichment["checked"], "scored": risk["scored"]}


ECHO_SPECS = [
    NodeSpec("intake_agent", reads=("application",), writes="intake", run=_echo_intake),
    NodeSpec("enrichment_agent", reads=("intake",), writes="enrichment", run=_echo_enrichment),
    NodeSpec("risk_scoring_agent", reads=("intake", "enrichment"), writes="risk", run=_echo_risk),
    NodeSpec(
        "recommendation_agent",
        reads=("intake", "enrichment", "risk"),
        writes="recommendation",
        run=_echo_recommendation,
    ),
]
STEP_NAMES = ["intake_agent", "enrichment_agent", "risk_scoring_agent", "recommendation_agent"]


# A misbehaving step that edits the section it was given.
def _changing_intake(application):
    application["applicant"]["full_name"] = "CHANGED"
    return {}


CHANGING_SPECS = [
    NodeSpec("intake_agent", reads=("application",), writes="intake", run=_changing_intake)
]


def _failing_intake(application):
    raise ValueError("bad step")


FAILING_SPECS = [
    NodeSpec("intake_agent", reads=("application",), writes="intake", run=_failing_intake)
]


def _no_wait(seconds):
    pass


NO_WAIT = RetryPolicy(max_attempts=3, base_delay_s=1.0, sleep=_no_wait)


class _FailsFirst:
    """A stand-in agent whose first `failures` calls raise `error_type`; later calls run `run`."""

    def __init__(self, run, failures, error_type=TransientLLMError):
        self._run = run
        self._failures = failures
        self._error_type = error_type

    def __call__(self, *sections):
        if self._failures > 0:
            self._failures -= 1
            raise self._error_type("simulated failure")
        return self._run(*sections)


class _ChangesInputThenFailsOnce:
    """A stand-in intake agent whose first attempt edits its input, then fails."""

    def __init__(self):
        self._failed = False

    def __call__(self, application):
        if not self._failed:
            self._failed = True
            application["applicant"]["full_name"] = "CHANGED"
            raise TransientLLMError("simulated failure")
        return _echo_intake(application)


def _with_step(name, run):
    """ECHO_SPECS with one step's agent replaced."""
    return [replace(spec, run=run) if spec.name == name else spec for spec in ECHO_SPECS]


def _failing_at(name, error_type=TransientLLMError):
    """ECHO_SPECS with one step that fails on every attempt."""
    return _with_step(name, _FailsFirst(None, failures=sys.maxsize, error_type=error_type))


def _run(application=APPLICATION, specs=ECHO_SPECS, run_id="run-1", retry=NO_WAIT):
    return run_case(application, specs, run_id=run_id, retry=retry)


def _case_span(spans):
    (case,) = [span for span in spans() if span.parent is None]
    return case


def _agent_spans(spans):
    kind = SpanAttributes.OPENINFERENCE_SPAN_KIND
    agents = [span for span in spans() if span.attributes.get(kind) == "AGENT"]
    return sorted(agents, key=lambda span: span.start_time)


@pytest.fixture
def records(fake_driver_records):
    return fake_driver_records({"D1234567": RECORD})


@pytest.fixture
def llm(fake_llm):
    return fake_llm(EXTRACTION, ASSESSMENT, RISK, DECISION)


@pytest.fixture
def specs(llm, records):
    return node_specs(llm, records)


# ---------- node_specs: what each agent reads and writes ----------
def test_node_specs_declare_reads_and_writes_in_pipeline_order(specs):
    table = [(spec.name, spec.reads, spec.writes) for spec in specs]

    assert table == [
        ("intake_agent", ("application",), "intake"),
        ("enrichment_agent", ("intake",), "enrichment"),
        ("risk_scoring_agent", ("intake", "enrichment"), "risk"),
        ("recommendation_agent", ("intake", "enrichment", "risk"), "recommendation"),
    ]


def test_node_specs_have_one_writer_per_section(specs):
    assert len({spec.writes for spec in specs}) == len(specs)


def test_node_specs_step_llms_give_one_step_its_own_llm(llm, records, fake_llm):
    risk_llm = fake_llm(RISK)
    specs = node_specs(llm, records, step_llms={"risk_scoring_agent": risk_llm})

    run_case(APPLICATION, specs, run_id="run-1")

    assert (len(llm.calls), len(risk_llm.calls)) == (3, 1)


def test_node_specs_step_llms_for_unknown_step_raises_value_error(llm, records):
    # A typo would otherwise leave the step on the default LLM without any warning.
    with pytest.raises(ValueError, match="risk_agent"):
        node_specs(llm, records, step_llms={"risk_agent": llm})


# ---------- run_case: the handoff between real agents ----------
def test_run_case_enrichment_receives_license_number_written_by_intake(specs, records):
    run_case(APPLICATION, specs, run_id="run-1")

    assert records.looked_up == ["D1234567"]


def test_run_case_final_state_holds_enrichment_from_driver_records(specs):
    state = run_case(APPLICATION, specs, run_id="run-1").state

    assert state["enrichment"]["license_status"] == RECORD["license_status"]


def test_run_case_risk_scoring_receives_what_intake_and_enrichment_wrote(specs, llm):
    state = run_case(APPLICATION, specs, run_id="run-1").state

    sent = json.loads(llm.calls[2]["prompt"])

    assert sent == {"intake": state["intake"], "enrichment": state["enrichment"]}


def test_run_case_final_state_holds_risk_level_from_score(specs):
    # A score of 22 is in the low band (below 35), assigned by code, not the LLM.
    assert run_case(APPLICATION, specs, run_id="run-1").state["risk"]["risk_level"] == "low"


def test_run_case_recommendation_receives_what_earlier_steps_wrote(specs, llm):
    state = run_case(APPLICATION, specs, run_id="run-1").state

    sent = json.loads(llm.calls[3]["prompt"])

    sections = ("intake", "enrichment", "risk")
    assert {key: sent[key] for key in sections} == {key: state[key] for key in sections}


def test_run_case_final_state_holds_recommended_decision(specs):
    assert run_case(APPLICATION, specs, run_id="run-1").state["recommendation"]["decision"] == (
        "approve"
    )


def test_run_case_dui_in_driving_record_limits_recommendation_to_deny(
    fake_llm, fake_driver_records
):
    # The DUI comes from enrichment's record and the 36-month window from intake's date.
    deny = RecommendationDecision(decision="deny", rationale="Recent DUI.")
    llm = fake_llm(EXTRACTION, ASSESSMENT, RISK, deny)
    specs = node_specs(llm, fake_driver_records({"D1234567": DUI_RECORD}))

    state = run_case(APPLICATION, specs, run_id="run-1").state

    assert state["recommendation"]["allowed_decisions"] == ["deny"]


# ---------- run_case: single writer ----------
@pytest.mark.parametrize("step", [1, 2, 3, 4], ids=STEP_NAMES)
def test_run_case_step_adds_only_its_own_section(specs, step):
    snapshots = run_case(APPLICATION, specs, run_id="run-1").snapshots

    added = set(snapshots[step]) - set(snapshots[step - 1])

    assert added == {specs[step - 1].writes}


@pytest.mark.parametrize("step", [1, 2, 3, 4], ids=STEP_NAMES)
def test_run_case_step_leaves_earlier_sections_unchanged(specs, step):
    snapshots = run_case(APPLICATION, specs, run_id="run-1").snapshots
    before, after = snapshots[step - 1], snapshots[step]

    assert {key: after[key] for key in before} == before


def test_run_case_agent_changing_its_input_leaves_case_record_unchanged():
    state = _run(application=copy.deepcopy(APPLICATION), specs=CHANGING_SPECS).state

    assert state["application"] == APPLICATION


def test_run_case_agent_changing_its_input_leaves_callers_application_unchanged():
    application = copy.deepcopy(APPLICATION)

    _run(application=application, specs=CHANGING_SPECS)

    assert application == APPLICATION


# ---------- run_case: order (no stale data) ----------
def test_run_case_first_snapshot_is_initial_case_record():
    assert _run().snapshots[0] == {"case_id": "APP-T01", "application": APPLICATION}


def test_run_case_snapshots_add_one_section_per_step_in_order():
    snapshots = _run().snapshots

    added = [set(after) - set(before) for before, after in pairwise(snapshots)]

    assert added == [{"intake"}, {"enrichment"}, {"risk"}, {"recommendation"}]


def test_run_case_step_reading_unwritten_section_raises_value_error():
    misordered = list(reversed(ECHO_SPECS))

    with pytest.raises(ValueError, match="intake"):
        _run(specs=misordered)


def test_run_case_step_reading_one_unwritten_section_names_only_that_section():
    skipped_enrichment = [ECHO_SPECS[0], ECHO_SPECS[2]]

    with pytest.raises(ValueError, match="reads enrichment before"):
        _run(specs=skipped_enrichment)


def test_run_case_step_writing_undeclared_section_raises_value_error():
    # LangGraph silently drops a write to a key CaseState doesn't declare.
    undeclared = [NodeSpec("notes_agent", reads=("application",), writes="notes", run=_echo_intake)]

    with pytest.raises(ValueError, match="notes"):
        _run(specs=undeclared)


def test_run_case_two_steps_writing_one_section_raises_value_error():
    duplicate = ECHO_SPECS + [ECHO_SPECS[1]]

    with pytest.raises(ValueError, match="enrichment"):
        _run(specs=duplicate)


# ---------- run_case: retry, then escalate ----------
def test_run_case_step_failing_once_recovers_on_retry():
    specs = _with_step("risk_scoring_agent", _FailsFirst(_echo_risk, failures=1))

    state = _run(specs=specs).state

    assert state["risk"] == {"scored": "Test Driver", "after": "Test Driver"}


def test_run_case_recovered_step_records_two_attempts(spans):
    _run(specs=_with_step("risk_scoring_agent", _FailsFirst(_echo_risk, failures=1)))

    assert _agent_spans(spans)[2].attributes[tracing.ATTEMPTS] == 2


def test_run_case_waits_between_attempts_as_the_policy_says():
    delays = []
    policy = RetryPolicy(max_attempts=3, base_delay_s=1.0, sleep=delays.append)

    _run(specs=_failing_at("risk_scoring_agent"), retry=policy)

    assert delays == [1.0, 2.0]


def test_run_case_each_attempt_gets_fresh_copies_of_its_inputs():
    # The first attempt edits its input and fails; the retry must see the original.
    state = _run(specs=_with_step("intake_agent", _ChangesInputThenFailsOnce())).state

    assert state["intake"] == {"name": "Test Driver"}


def test_run_case_step_failing_every_attempt_refers_case_to_a_human():
    recommendation = _run(specs=_failing_at("risk_scoring_agent")).state["recommendation"]

    outcome = {key: recommendation[key] for key in ("decision", "needs_human_review", "decided_by")}

    assert outcome == {"decision": "refer", "needs_human_review": True, "decided_by": "escalation"}


def test_run_case_escalated_recommendation_names_the_rule_behind_it():
    recommendation = _run(specs=_failing_at("risk_scoring_agent")).state["recommendation"]

    assert recommendation["rules_triggered"] == [
        "refer: risk_scoring_agent failed after 3 attempts"
    ]


def test_run_case_escalation_records_failed_step_reason_attempts_and_errors():
    state = _run(specs=_failing_at("risk_scoring_agent")).state

    assert state["escalation"] == {
        "needs_human_review": True,
        "failed_step": "risk_scoring_agent",
        "reason": "retries exhausted",
        "attempts": 3,
        "errors": ["TransientLLMError: simulated failure"] * 3,
    }


def test_run_case_escalation_skips_every_later_step():
    state = _run(specs=_failing_at("enrichment_agent")).state

    assert set(state) == {"case_id", "application", "intake", "escalation", "recommendation"}


def test_run_case_escalation_snapshots_add_escalation_then_recommendation():
    snapshots = _run(specs=_failing_at("risk_scoring_agent")).snapshots

    added = [set(after) - set(before) for before, after in pairwise(snapshots)]

    assert added == [{"intake"}, {"enrichment"}, {"escalation"}, {"recommendation"}]


@pytest.mark.parametrize("name", STEP_NAMES)
def test_run_case_case_with_a_failed_step_is_never_approved_or_denied(name):
    assert _run(specs=_failing_at(name)).state["recommendation"]["decision"] == "refer"


ANY_ERROR = [
    pytest.param(TransientLLMError, id="transient"),
    pytest.param(LLMError, id="llm-error"),
    pytest.param(InvalidApplication, id="invalid-application"),
    pytest.param(KeyError, id="bug"),
]


@pytest.mark.parametrize("error_type", ANY_ERROR)
def test_run_case_any_error_in_a_step_escalates_instead_of_crashing(error_type):
    state = _run(specs=_failing_at("intake_agent", error_type)).state

    assert state["recommendation"]["decided_by"] == "escalation"


def test_run_case_non_retryable_error_escalates_after_one_attempt():
    assert _run(specs=_failing_at("intake_agent", LLMError)).state["escalation"]["attempts"] == 1


def test_run_case_failed_step_span_is_error_with_each_attempt_as_an_event(spans):
    _run(specs=_failing_at("risk_scoring_agent"))

    failed = _agent_spans(spans)[2]

    assert (failed.status.status_code, [event.name for event in failed.events]) == (
        StatusCode.ERROR,
        ["attempt_failed", "attempt_failed", "attempt_failed", "exception"],
    )


def test_run_case_traces_escalation_as_its_own_step(spans):
    _run(specs=_failing_at("risk_scoring_agent"))

    assert [span.name for span in _agent_spans(spans)] == [
        "intake_agent",
        "enrichment_agent",
        "risk_scoring_agent",
        "escalation",
    ]


def test_run_case_escalation_step_event_gives_the_reason(spans):
    _run(specs=_failing_at("risk_scoring_agent"))

    (event,) = _agent_spans(spans)[-1].events

    assert event.attributes[tracing.EVENT_MESSAGE] == (
        "refer, needs_human_review = true (risk_scoring_agent failed after 3 attempts)"
    )


# ---------- run_case: no context bleed ----------
def test_run_case_back_to_back_second_case_starts_from_its_own_record():
    _run(application=APPLICATION, run_id="run-1")

    second = _run(application=OTHER_APPLICATION, run_id="run-2")

    assert second.snapshots[0] == {"case_id": "APP-T02", "application": OTHER_APPLICATION}


def test_run_case_rerun_of_same_case_repeats_history_exactly():
    # A shared checkpointer would carry the first run's checkpoints into the rerun.
    first = _run(run_id="run-1")

    rerun = _run(run_id="run-2")

    assert rerun.snapshots == first.snapshots


def test_run_case_thread_id_combines_case_id_and_run_id():
    assert _run(run_id="run-7").thread_id == "APP-T01:run-7"


# ---------- run_case: tracing ----------
def test_run_case_traces_case_as_single_root_span(spans):
    _run()

    assert [span.name for span in spans() if span.parent is None] == ["underwriting_case"]


def test_run_case_case_span_records_run_id(spans):
    _run(run_id="run-7")

    assert _case_span(spans).attributes[tracing.RUN_ID] == "run-7"


def test_run_case_traces_one_agent_span_per_step_in_order(spans):
    _run()

    assert [span.name for span in _agent_spans(spans)] == STEP_NAMES


def test_run_case_agent_spans_are_children_of_case_span(spans):
    _run()

    parents = {span.parent.span_id for span in _agent_spans(spans)}

    assert parents == {_case_span(spans).context.span_id}


def test_run_case_agent_spans_record_case_id(spans):
    _run()

    assert {span.attributes[tracing.CASE_ID] for span in _agent_spans(spans)} == {"APP-T01"}


STEP_INPUTS = [
    pytest.param(0, {"application": APPLICATION}, id="intake_agent"),
    pytest.param(1, {"intake": {"name": "Test Driver"}}, id="enrichment_agent"),
    pytest.param(
        2,
        {"intake": {"name": "Test Driver"}, "enrichment": {"checked": "Test Driver"}},
        id="risk_scoring_agent",
    ),
    pytest.param(
        3,
        {
            "intake": {"name": "Test Driver"},
            "enrichment": {"checked": "Test Driver"},
            "risk": {"scored": "Test Driver", "after": "Test Driver"},
        },
        id="recommendation_agent",
    ),
]


@pytest.mark.parametrize(("step", "expected"), STEP_INPUTS)
def test_run_case_agent_span_input_is_exactly_the_sections_read(spans, step, expected):
    _run()

    span = _agent_spans(spans)[step]

    assert json.loads(span.attributes[SpanAttributes.INPUT_VALUE]) == expected


STEP_OUTPUTS = [
    pytest.param(0, {"intake": {"name": "Test Driver"}}, id="intake_agent"),
    pytest.param(1, {"enrichment": {"checked": "Test Driver"}}, id="enrichment_agent"),
    pytest.param(
        2, {"risk": {"scored": "Test Driver", "after": "Test Driver"}}, id="risk_scoring_agent"
    ),
    pytest.param(
        3,
        {
            "recommendation": {
                "decided": "Test Driver",
                "checked": "Test Driver",
                "scored": "Test Driver",
            }
        },
        id="recommendation_agent",
    ),
]


@pytest.mark.parametrize(("step", "expected"), STEP_OUTPUTS)
def test_run_case_agent_span_output_is_the_section_written(spans, step, expected):
    _run()

    span = _agent_spans(spans)[step]

    assert json.loads(span.attributes[SpanAttributes.OUTPUT_VALUE]) == expected


def test_run_case_failing_step_marks_its_agent_span_error(spans):
    _run(specs=FAILING_SPECS)

    assert _agent_spans(spans)[0].status.status_code is StatusCode.ERROR


def test_run_case_trace_prints_a_block_per_step(spans):
    _run()

    printout = tracing.format_case_trace(spans())

    agents = [line.split()[3] for line in printout.splitlines() if line.startswith("step ")]
    assert agents == STEP_NAMES


# ---------- failure simulation (SCOPE Part 5): the demo-failure modes ----------
def _demo(mode, fake_llm, records):
    llm = FallbackLLM(
        fake_llm(EXTRACTION, ASSESSMENT, RISK, DECISION),
        fake_llm(EXTRACTION, ASSESSMENT, RISK, DECISION),
    )
    specs = node_specs(llm, records, step_llms={"risk_scoring_agent": faults.faulty_llm(mode, llm)})
    return run_case(APPLICATION, specs, run_id="demo", retry=NO_WAIT)


DEMO_DECISIONS = [
    pytest.param("recover", "approve", id="recover"),
    pytest.param("fallback", "approve", id="fallback"),
    pytest.param("exhaust", "refer", id="exhaust"),
]
DEMO_ATTEMPTS = [
    pytest.param("recover", 2, id="recover"),
    pytest.param("fallback", 1, id="fallback"),
    pytest.param("exhaust", 3, id="exhaust"),
]


@pytest.mark.parametrize(("mode", "decision"), DEMO_DECISIONS)
def test_failure_demo_mode_ends_in_expected_decision(fake_llm, records, mode, decision):
    assert _demo(mode, fake_llm, records).state["recommendation"]["decision"] == decision


@pytest.mark.parametrize(("mode", "attempts"), DEMO_ATTEMPTS)
def test_failure_demo_mode_risk_step_takes_expected_attempts(
    spans, fake_llm, records, mode, attempts
):
    _demo(mode, fake_llm, records)

    assert _agent_spans(spans)[2].attributes[tracing.ATTEMPTS] == attempts


def test_failure_demo_fallback_mode_shows_fallback_on_risk_step(spans, fake_llm, records):
    _demo("fallback", fake_llm, records)

    assert [event.name for event in _agent_spans(spans)[2].events] == ["fallback"]


# ---------- real LLM (slow, live) ----------
@pytest.mark.slow
@pytest.mark.eval
def test_real_run_case_intake_hands_license_to_enrichment(real_llm, driver_records, applications):
    specs = node_specs(real_llm, driver_records)

    state = run_case(applications["APP-1003"], specs, run_id="live").state

    assert state["enrichment"]["record_found"] is True


@pytest.mark.slow
@pytest.mark.eval
def test_real_run_case_risk_factors_cite_dui_from_driving_record(
    real_llm, driver_records, applications
):
    specs = node_specs(real_llm, driver_records)

    state = run_case(applications["APP-1002"], specs, run_id="live").state

    factors = " ".join(state["risk"]["risk_factors"]).lower()
    assert "dui" in factors or "under the influence" in factors
