import copy
import json
from itertools import pairwise

import pytest
from openinference.semconv.trace import SpanAttributes
from opentelemetry.trace import StatusCode

from underwriting import tracing
from underwriting.models import (
    EnrichmentAssessment,
    IntakeExtraction,
    RecommendationDecision,
    RiskAssessment,
)
from underwriting.pipeline import NodeSpec, node_specs, run_case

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


def _run(application=APPLICATION, specs=ECHO_SPECS, run_id="run-1"):
    return run_case(application, specs, run_id=run_id)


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
    with pytest.raises(ValueError):
        _run(specs=FAILING_SPECS)

    assert _agent_spans(spans)[0].status.status_code is StatusCode.ERROR


def test_run_case_trace_prints_a_block_per_step(spans):
    _run()

    printout = tracing.format_case_trace(spans())

    agents = [line.split()[3] for line in printout.splitlines() if line.startswith("step ")]
    assert agents == STEP_NAMES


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
