"""Run reports give the deployed release."""

from pathlib import Path

import pytest

from t2_3po import cli


def test_reports_carry_the_released_version(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("T2_VERSION", "9.8.7")
    assert cli._version() == "9.8.7"
    monkeypatch.delenv("T2_VERSION")
    series = Path(__file__).resolve().parents[1] / "VERSION"
    assert cli._version() == series.read_text("utf-8").strip()
