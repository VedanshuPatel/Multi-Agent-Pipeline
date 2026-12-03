import json

import pytest

from underwriting.repositories import JsonApplications, JsonDriverRecords

RECORD = {
    "license_status": "valid",
    "violations": [{"date": "2025-07-19", "type": "speeding"}],
    "claims": [],
    "vehicle": {"vin": "1FA6P8CF5R5000003", "safety_rating": 4, "theft_risk": "high"},
}
APPLICATION_1 = {"case_id": "APP-T01", "application_date": "2026-11-15"}
APPLICATION_2 = {"case_id": "APP-T02", "application_date": "2026-11-16"}
APPLICATIONS_FILE = [
    {"expected_decision": "approve", "application": APPLICATION_1},
    {"expected_decision": "refer", "application": APPLICATION_2},
]


def _write(tmp_path, name, content):
    path = tmp_path / name
    path.write_text(json.dumps(content))
    return path


def _records(tmp_path):
    return JsonDriverRecords(_write(tmp_path, "driver_records.json", {"D5550199": RECORD}))


def _applications(tmp_path):
    return JsonApplications(_write(tmp_path, "applications.json", APPLICATIONS_FILE))


# ---------- JsonDriverRecords ----------
def test_json_driver_records_known_license_returns_record(tmp_path):
    assert _records(tmp_path).find("D5550199") == RECORD


def test_json_driver_records_unknown_license_returns_none(tmp_path):
    assert _records(tmp_path).find("D0000000") is None


def test_json_driver_records_changes_to_found_record_do_not_leak_into_next_find(tmp_path):
    records = _records(tmp_path)
    records.find("D5550199")["violations"].append({"date": "2026-01-01", "type": "DUI"})

    assert records.find("D5550199") == RECORD


def test_json_driver_records_missing_file_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError, match="nowhere.json"):
        JsonDriverRecords(tmp_path / "nowhere.json")


# ---------- JsonApplications ----------
def test_json_applications_list_returns_applications_in_file_order(tmp_path):
    assert _applications(tmp_path).list() == [APPLICATION_1, APPLICATION_2]


def test_json_applications_list_never_exposes_expected_decision(tmp_path):
    listed = _applications(tmp_path).list()

    assert not any("expected_decision" in application for application in listed)


def test_json_applications_changes_to_listed_application_do_not_leak_into_next_list(tmp_path):
    applications = _applications(tmp_path)
    applications.list()[0]["case_id"] = "CHANGED"

    assert applications.list()[0] == APPLICATION_1


def test_json_applications_missing_file_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError, match="nowhere.json"):
        JsonApplications(tmp_path / "nowhere.json")
