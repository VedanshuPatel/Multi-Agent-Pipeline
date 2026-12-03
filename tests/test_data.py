import json
from pathlib import Path

import pytest

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
APPLICATIONS = json.loads((DATA_DIR / "applications.json").read_text())
DRIVER_RECORDS = json.loads((DATA_DIR / "driver_records.json").read_text())


def _case_id(item):
    return item["application"]["case_id"]


# ---------- guards on the mock data the pipeline and slow tests depend on ----------
def test_mock_applications_contain_three_profiles():
    assert len(APPLICATIONS) == 3


def test_mock_applications_expected_decisions_cover_all_outcomes():
    assert {item["expected_decision"] for item in APPLICATIONS} == {"approve", "deny", "refer"}


@pytest.mark.parametrize("item", APPLICATIONS, ids=_case_id)
def test_mock_application_license_resolves_in_driver_records(item):
    assert item["application"]["applicant"]["license_number"] in DRIVER_RECORDS


@pytest.mark.parametrize("item", APPLICATIONS, ids=_case_id)
def test_mock_application_keeps_expected_decision_outside_application(item):
    # Agents receive only `application`, so they can never see the expected answer.
    assert "expected_decision" not in item["application"]
