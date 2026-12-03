"""Data access behind small interfaces, so a new data source never touches the agents.

Today both sources are local JSON files. A real MVR or claims API, or a database, would be one
new class with the same method, mapping its own format into the same record shape, plus one
line in ``bootstrap``.

Every read returns a fresh copy, so a caller changing a record can't change what the next
case sees.
"""

import copy
import json
from pathlib import Path
from typing import Protocol


class DriverRecordRepository(Protocol):
    def find(self, license_number: str) -> dict | None:
        """The driving record, claims and vehicle data for a license, or ``None``."""
        ...


class ApplicationRepository(Protocol):
    def list(self) -> list[dict]:
        """The applications to underwrite, exactly as submitted."""
        ...


class JsonDriverRecords:
    """Driver records from a JSON object keyed by license number."""

    def __init__(self, path: Path) -> None:
        self._records = json.loads(Path(path).read_text())

    def find(self, license_number: str) -> dict | None:
        return copy.deepcopy(self._records.get(license_number))


class JsonApplications:
    """Applications from a JSON list of ``{"expected_decision", "application"}`` items. The
    expected decision is for tests only and never leaves this class."""

    def __init__(self, path: Path) -> None:
        self._items = json.loads(Path(path).read_text())

    def list(self) -> list[dict]:
        return [copy.deepcopy(item["application"]) for item in self._items]
