"""A change of strategy that a daily review proposes, recorded for t2-hq. Made-up stocks."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
import yaml

from t2_3po import cli
from t2_3po.advise import SuggestionStore, suggestion_id
from t2_3po.market import MarketData
from t2_3po.models import Status
from test_advise import droids
from test_holdings import Analysts
from test_review import _profile
from test_source import folder, settings

__all__ = ["droids", "folder"]  # fixtures

RIO_MODERATE = suggestion_id("change_mode", "t2-d2", "RIO", "moderate")


@pytest.fixture
def review(droids: Path, folder: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Review RIO, which is on ``mild``. Returns the exit code and the run report's result."""
    app = droids / "t2-3po"
    app.mkdir(exist_ok=True)
    monkeypatch.chdir(app)
    values: dict[str, Any] = {"t2_config_dir": str(folder)}
    info = {"currentPrice": 10.0, "currency": "GBp", "trailingEps": 1.0, "sector": "Energy"}
    monkeypatch.setattr(cli, "Settings", lambda: settings(droids, **values))
    monkeypatch.setattr(cli, "MarketData", lambda: MarketData(fetcher=lambda _: info))

    def go(
        suggested: str | None, *args: str, status: str = "VALIDATED", **changed: Any
    ) -> tuple[int, dict[str, Any]]:
        values.update(changed)
        analysts = Analysts()
        analysts.profiles = {
            "RIO": _profile("RIO", status, "STABILITY", ["Suppliers"], 0.05, suggested)
        }
        monkeypatch.setattr(cli, "build_model", lambda _: analysts.model)
        report = droids / "report.json"
        code = cli.main(
            ["review", "--only", "RIO", "--no-portfolio", *args, "--report", str(report)]
        )
        return code, json.loads(report.read_text())["result"]

    return go


def _store(droids: Path) -> SuggestionStore:
    return SuggestionStore(droids / "t2-3po/var/suggestions")


def _answer(droids: Path, status: Status, days_ago: int = 0) -> None:
    when = datetime.now(UTC) - timedelta(days=days_ago)
    _store(droids).decide(RIO_MODERATE, status, "", when)


def test_a_suggested_strategy_is_recorded_like_any_other_advice(review: Any, droids: Path) -> None:
    code, result = review("moderate")
    assert code == 0
    [run] = _store(droids).runs()
    assert Path(result["suggestions_file"]).name.endswith("_advice.json")  # where t2-hq looks
    assert run.source == "review"
    [made] = run.suggestions
    # The weekly advice gives the same change the same id
    assert (made.id, made.kind, made.droid) == (RIO_MODERATE, "change_mode", "t2-d2")
    assert (made.file, made.target, made.current, made.proposed) == (
        "stocks.yaml", "RIO", "mild", "moderate")
    assert made.rationale == "Because." and made.risk == "RIO risk."
    assert made.confidence == "MEDIUM"
    review("moderate", status="VALIDATED_WITH_RISKS")
    assert _store(droids).runs()[-1].suggestions[0].confidence == "LOW"


def test_it_says_when_selling_changes_too(review: Any, droids: Path, folder: Path) -> None:
    path = folder / "strategy.yaml"
    rules = yaml.safe_load(path.read_text())
    rules["sell"]["harvest"] = {"gain_fraction": 0.5, "max_position_sell_pct": 25}
    less = {"gain_fraction": 0.35, "max_position_sell_pct": 15}
    rules["sell"]["by_strategy"] = {"moderate": less}
    path.write_text(yaml.safe_dump(rules))
    review("moderate")
    effect = _store(droids).runs()[0].suggestions[0].expected_effect
    assert "t2-k2 would sell 35% of the gain, at most 15% of the holding" in effect


@pytest.mark.parametrize(
    ("suggested", "args"),
    [(None, []), ("mild", []), ("moderate", ["--dry-run"]),
     ("moderate", ["--thesis", "../t2-config/thesis.md"]),
     ("moderate", ["--stocks", "../t2-config/stocks.yaml"])],
)
def test_nothing_is_recorded_without_a_change_or_for_a_trial(
    review: Any, droids: Path, suggested: str | None, args: list[str]
) -> None:
    code, result = review(suggested, *args)
    assert code == 0 and result["suggestions_file"] is None
    assert _store(droids).runs() == []


def test_nothing_is_recorded_without_a_private_folder(review: Any, droids: Path) -> None:
    thesis = droids / "t2-3po/theses/macro/core.md"
    thesis.parent.mkdir(parents=True)
    thesis.write_text("A thesis.")
    code, result = review("moderate", t2_config_dir=None)
    assert code == 0 and result["suggestions_file"] is None


def test_an_answer_is_remembered(review: Any, droids: Path) -> None:
    review("moderate")
    # Still open: recorded again. t2-hq knows whether its pull request is still there.
    review("moderate")
    assert [r.suggestions[0].repeat for r in _store(droids).runs()] == [False, True]

    _answer(droids, "rejected")
    assert review("moderate")[1]["suggestions_file"] is None
    _answer(droids, "rejected", days_ago=91)
    assert review("moderate")[1]["suggestions_file"] is not None
    _answer(droids, "accepted")
    assert review("moderate")[1]["suggestions_file"] is None


def test_unreadable_selling_rules_fail_the_run_but_keep_the_review(
    review: Any, droids: Path, folder: Path
) -> None:
    path = folder / "strategy.yaml"
    rules = yaml.safe_load(path.read_text())
    del rules["sell"]
    path.write_text(yaml.safe_dump(rules))
    code, result = review("moderate")
    assert code == 1 and result["stocks"][0]["symbol"] == "RIO"
    assert result["suggestions_file"] is None
