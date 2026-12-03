import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

from underwriting import tracing
from underwriting.cli import main, result_line, underwrite_all
from underwriting.pipeline import NodeSpec

REPO = Path(__file__).resolve().parents[1]
APPLICATIONS = [{"case_id": "APP-T01"}, {"case_id": "APP-T02"}]
RISK = {"risk_score": 22, "risk_level": "low"}
RECOMMENDATION = {"decision": "approve", "needs_human_review": False, "rules_triggered": []}


# Stand-in steps: the command is under test here, not the agents.
def _score(application):
    return RISK


def _recommend(risk):
    return RECOMMENDATION


STAND_IN_SPECS = [
    NodeSpec("risk_scoring_agent", reads=("application",), writes="risk", run=_score),
    NodeSpec("recommendation_agent", reads=("risk",), writes="recommendation", run=_recommend),
]


def _underwrite():
    stream = io.StringIO()
    underwrite_all(APPLICATIONS, STAND_IN_SPECS, run_id="run-1", stream=stream)
    return stream.getvalue()


# ---------- underwrite_all ----------
def test_underwrite_all_prints_a_result_line_for_every_application():
    cases = [line.split()[1] for line in _underwrite().splitlines() if line.startswith("result ")]

    assert cases == ["APP-T01", "APP-T02"]


def test_underwrite_all_traces_every_case_under_the_given_run_id(spans):
    _underwrite()

    roots = [span for span in spans() if span.parent is None]

    assert [
        (root.attributes[tracing.CASE_ID], root.attributes[tracing.RUN_ID]) for root in roots
    ] == [
        ("APP-T01", "run-1"),
        ("APP-T02", "run-1"),
    ]


# ---------- result_line ----------
DENIED = {
    "case_id": "APP-T03",
    "risk": {"risk_score": 80, "risk_level": "high"},
    "recommendation": {
        "decision": "deny",
        "needs_human_review": False,
        "rules_triggered": [
            "deny: DUI on 2025-09-12 is within 36 months of 2026-11-15",
            "refer: missing fields: vehicle_vin",
        ],
    },
}


def test_result_line_shows_case_decision_risk_review_and_rules():
    assert result_line(DENIED) == (
        "result APP-T03  decision deny  risk_score 80 (high)  needs_human_review false  "
        "rules_triggered deny: DUI on 2025-09-12 is within 36 months of 2026-11-15; "
        "refer: missing fields: vehicle_vin"
    )


def test_result_line_without_rules_triggered_says_none():
    state = DENIED | {"recommendation": DENIED["recommendation"] | {"rules_triggered": []}}

    assert result_line(state).endswith("rules_triggered none")


# ---------- main ----------
def test_main_without_command_exits_with_usage_error(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main([])

    assert exit_info.value.code == 2


# ---------- the real command (slow, live) ----------
EXPECTED_DECISIONS = {
    item["application"]["case_id"]: item["expected_decision"]
    for item in json.loads((REPO / "data" / "applications.json").read_text())
}


@pytest.mark.slow
@pytest.mark.eval
def test_real_cli_run_reaches_each_expected_decision():
    # A separate process: the command installs its own global tracer provider, which must not
    # replace the test session's.
    completed = subprocess.run(
        [sys.executable, "-m", "underwriting", "run"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    )

    results = [line.split() for line in completed.stdout.splitlines() if line.startswith("result ")]

    assert {cells[1]: cells[3] for cells in results} == EXPECTED_DECISIONS
