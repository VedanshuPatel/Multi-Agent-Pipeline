import copy
from itertools import pairwise

import pytest

from underwriting.models import EnrichmentAssessment, IntakeExtraction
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


# Simple stand-in steps: each output depends only on what the step read, so a value
# from another case or an earlier run would show up in the final state.
def _echo_intake(application):
    return {"name": application["applicant"]["full_name"]}


def _echo_enrichment(intake):
    return {"checked": intake["name"]}


ECHO_SPECS = [
    NodeSpec("intake_agent", reads=("application",), writes="intake", run=_echo_intake),
    NodeSpec("enrichment_agent", reads=("intake",), writes="enrichment", run=_echo_enrichment),
]


# A misbehaving step that edits the section it was given.
def _changing_intake(application):
    application["applicant"]["full_name"] = "CHANGED"
    return {}


CHANGING_SPECS = [
    NodeSpec("intake_agent", reads=("application",), writes="intake", run=_changing_intake)
]


def _run(application=APPLICATION, specs=ECHO_SPECS, run_id="run-1"):
    return run_case(application, specs, run_id=run_id)


@pytest.fixture
def records(fake_driver_records):
    return fake_driver_records({"D1234567": RECORD})


@pytest.fixture
def specs(fake_llm, records):
    return node_specs(fake_llm(EXTRACTION, ASSESSMENT), records)


# ---------- node_specs: what each agent reads and writes ----------
def test_node_specs_declare_reads_and_writes_in_pipeline_order(specs):
    table = [(spec.name, spec.reads, spec.writes) for spec in specs]

    assert table == [
        ("intake_agent", ("application",), "intake"),
        ("enrichment_agent", ("intake",), "enrichment"),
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


# ---------- run_case: single writer ----------
@pytest.mark.parametrize("step", [1, 2], ids=["intake_agent", "enrichment_agent"])
def test_run_case_step_adds_only_its_own_section(specs, step):
    snapshots = run_case(APPLICATION, specs, run_id="run-1").snapshots

    added = set(snapshots[step]) - set(snapshots[step - 1])

    assert added == {specs[step - 1].writes}


@pytest.mark.parametrize("step", [1, 2], ids=["intake_agent", "enrichment_agent"])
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

    assert added == [{"intake"}, {"enrichment"}]


def test_run_case_step_reading_unwritten_section_raises_value_error():
    misordered = list(reversed(ECHO_SPECS))

    with pytest.raises(ValueError, match="intake"):
        _run(specs=misordered)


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


# ---------- real LLM (slow, live) ----------
@pytest.mark.slow
@pytest.mark.eval
def test_real_run_case_intake_hands_license_to_enrichment(real_llm, driver_records, applications):
    specs = node_specs(real_llm, driver_records)

    state = run_case(applications["APP-1003"], specs, run_id="live").state

    assert state["enrichment"]["record_found"] is True
