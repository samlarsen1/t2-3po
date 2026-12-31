"""The monthly holdings check, on made-up holdings."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.profiles import ModelProfile

from t2_3po import cli
from t2_3po.advise import SuggestionStore
from t2_3po.agents import HOLDING_PROMPT, VEHICLE_PROMPT
from t2_3po.market import MarketData
from t2_3po.portfolio import Holding, PortfolioSnapshot
from t2_3po.prices import PriceHistory
from t2_3po.strategies import PLACEHOLDER
from test_advise import INSTRUMENTS, NOW, FixedClock, closes, droids
from test_review import OVERVIEW, _profile
from test_source import folder, settings

__all__ = ["droids", "folder"]  # fixtures

EXTRA = [
    ("VUSAl_EQ", "VUSA", "Index Fund", "ETF"),
    ("ODDl_EQ", "ODD", "Oddments", "STOCK"),
    ("SPYl_EQ", "SPY", "Watched", "STOCK"),
]
# Code, name and weight. RIO and NVDA are traded; the rest aren't, and SPY is on the watchlist.
HELD = [
    ("RIOl_EQ", "Rio Tinto", 0.2),
    ("NVDA_US_EQ", "Nvidia", 0.1),
    ("SHELl_EQ", "Shell", 0.08),
    ("SAPd_EQ", "SAP", 0.06),
    ("ODDl_EQ", "Oddments", 0.05),
    ("VUSAl_EQ", "Index Fund", 0.04),
    ("SPYl_EQ", "Watched", 0.03),
]
PROFILES = {
    "RIO": _profile("RIO", "VALIDATED", "STABILITY", ["Suppliers"], 0.2, None),
    "NVDA": _profile("NVDA", "REJECTED", "NEITHER", [], 0.1, None),
    "SHEL": _profile("SHEL", "VALIDATED", "STABILITY", ["Suppliers"], 0.08, "moderate"),
    # The analyst says HOLD at 6%, but its status is what decides.
    "SAP": _profile("SAP", "REJECTED", "NEITHER", [], 0.06, "mild"),
    "ODD": _profile("ODD", "NEEDS_REVISION", "NEITHER", [], 0.5, "mild"),
    "SPY": _profile("SPY", "VALIDATED_WITH_RISKS", "GROWTH", ["Space"], 0.03, "mild"),
}


class Analysts:
    """Scripted agents that record which stocks were reviewed."""

    def __init__(self) -> None:
        self.profiles: dict[str, dict[str, Any]] = PROFILES
        self.reviewed: list[str] = []
        self.prompts: dict[str, str] = {}
        self.overviews: list[str] = []
        self.instructions = ""
        self.broken: set[str] = set()
        self.model = FunctionModel(
            self._respond, profile=ModelProfile(supports_json_schema_output=True)
        )

    def _respond(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        prompt = str(messages[-1].parts[0].content)  # type: ignore[union-attr]
        if "You are the Portfolio Reviewer" in (info.instructions or ""):
            self.overviews.append(prompt)
            text = "not json" if "overview" in self.broken else json.dumps(OVERVIEW)
            return ModelResponse(parts=[TextPart(text)])
        self.instructions = info.instructions or ""
        # A second try at the same answer has no thesis in it.
        found = prompt.split('<thesis ticker="')
        symbol = found[1].split('"')[0] if len(found) > 1 else ""
        if not symbol or symbol in self.broken:
            return ModelResponse(parts=[TextPart("not json")])
        self.reviewed.append(symbol)
        self.prompts[symbol] = prompt
        return ModelResponse(parts=[TextPart(json.dumps(self.profiles[symbol]))])


@pytest.fixture
def run(droids: Path, folder: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Run ``t2-3po holdings`` on HELD. Returns the exit code and the run report's result."""
    listed = [
        {
            "ticker": code,
            "shortName": symbol,
            "name": name,
            "type": kind,
            "currencyCode": "GBX",
            "exchangeName": "London Stock Exchange",
        }
        for code, symbol, name, kind in EXTRA
    ]
    (droids / "t2-bb8/data/instruments.json").write_text(json.dumps([*INSTRUMENTS, *listed]))
    app = droids / "t2-3po"
    app.mkdir(exist_ok=True)
    monkeypatch.chdir(app)
    fetched: list[str] = []

    async def portfolio(*_: object) -> PortfolioSnapshot:
        fetched.append("portfolio")
        holdings = [
            Holding(
                t212_ticker=code, yahoo_symbol=None, name=name, value=1.0, weight=w, sector="Energy"
            )
            for code, name, w in HELD
        ]
        return PortfolioSnapshot(
            currency="GBP",
            total_value=1.0,
            cash_available=0.0,
            cash_weight=0.0,
            holdings=holdings,
            sector_weights={"Energy": 0.2},
        )

    def info(symbol: str) -> dict[str, Any]:
        price = {"currentPrice": 10.0, "currency": "GBp"}
        return price if symbol == "VUSA.L" else price | {"trailingEps": 1.0, "sector": "Energy"}

    values: dict[str, Any] = {"bb8_dir": droids / "t2-bb8", "t2_config_dir": str(folder)}
    monkeypatch.setattr(cli, "Settings", lambda: settings(droids, **values))
    monkeypatch.setattr(cli, "_load_portfolio", portfolio)
    monkeypatch.setattr(cli, "datetime", FixedClock)
    monkeypatch.setattr(cli, "MarketData", lambda: MarketData(fetcher=info))
    monkeypatch.setattr(cli, "PriceHistory", lambda: PriceHistory(fetcher=lambda _: closes()))

    def go(analysts: Analysts, *args: str, **changed: Any) -> tuple[int, dict[str, Any]]:
        values.update(changed)
        monkeypatch.setattr(cli, "build_model", lambda _: analysts.model)
        report = droids / "report.json"
        code = cli.main(["holdings", *args, "--report", str(report)])
        return code, json.loads(report.read_text()) | {"fetched": len(fetched)}

    return go


def test_every_holding_is_sorted_by_its_verdict(run: Any, droids: Path) -> None:
    analysts = Analysts()
    code, report = run(analysts)
    result, app = report["result"], droids / "t2-3po"

    assert code == 0 and result["finished"] and report["dry_run"] is False
    assert sorted(analysts.reviewed) == sorted(PROFILES)
    before, _, after = HOLDING_PROMPT.partition(PLACEHOLDER)
    assert analysts.instructions.startswith(before) and analysts.instructions.endswith(after)
    assert PLACEHOLDER not in analysts.instructions
    assert (
        "Shell (SHEL), which the investor holds. t2-d2 doesn't trade it."
        in (analysts.prompts["SHEL"])
    )
    assert "currently on the `mild` strategy in t2-d2." in analysts.prompts["RIO"]
    # One overview, across all of them.
    [overview] = analysts.overviews
    assert all(f'"symbol": "{symbol}"' in overview for symbol in PROFILES)

    stocks = {s["symbol"]: s for s in result["stocks"]}
    assert (stocks["SAP"]["action"], stocks["SAP"]["target_weight"]) == ("SELL", 0.0)
    assert (stocks["ODD"]["action"], stocks["ODD"]["target_weight"]) == ("HOLD", 0.05)
    # One that t2-d2 trades keeps the analyst's own proposal.
    assert (stocks["NVDA"]["action"], stocks["NVDA"]["target_weight"]) == ("HOLD", 0.1)
    # The same fields as a daily review.
    assert set(stocks["SHEL"]) == {
        *("symbol", "name", "status", "role", "action", "target_weight", "summary", "proposal")
    }
    assert "Strategy: not traded → moderate suggested" in stocks["SHEL"]["summary"]
    # With a portfolio, the summary gives the share held now.
    assert "opinion HOLD, aim for 5% of portfolio (now 5%)" in stocks["ODD"]["summary"]
    # A fund has no company figures: no verdict, and no model call.
    [fund] = result["not_assessed"]
    assert fund["symbol"] == "VUSA" and "fund" in fund["reason"]
    assert result["message"].splitlines()[:8] == [
        "2026-11: 6 of 7 holdings assessed.",
        "✅ In line: 1",
        "➕ Add: SHEL (moderate)",
        "👀 Fits, but not suggested (see the report): SPY",
        "🔴 Sell, if you agree: SAP",
        "⚠️ Traded, but not in line: NVDA",
        "🤔 Unclear: ODD",
        "➖ Not assessed: VUSA",
    ]
    assert result["config"]["folder"] == "t2-config"

    text = Path(app / result["report"]).read_text()
    assert text.startswith("# Holdings review against `thesis.md`")
    assert "| Strategy now | Suggested | In stocks.yaml |" in text
    assert "| 8.0% | not traded | moderate | No |" in text
    assert "| 20.0% | mild | mild | Traded |" in text
    assert "Watched (SPY): it's on your watchlist" in text
    assert text.index("## Findings") < text.index("## Overview") < text.index("## Stocks")


def test_only_what_fits_becomes_a_suggestion_with_the_usual_buttons(run: Any, droids: Path) -> None:
    code, report = run(Analysts())
    store = SuggestionStore(droids / "t2-3po/var/suggestions")
    [saved] = store.runs()
    [suggestion] = saved.suggestions

    assert code == 0 and saved.source == "holdings"
    assert report["result"]["suggestions_file"].endswith("_advice.json")  # where t2-hq looks
    assert (suggestion.kind, suggestion.file) == ("add_holding", "stocks.yaml")
    assert (suggestion.target, suggestion.proposed) == ("SHELl_EQ", "moderate")
    assert suggestion.details["market"] == "uk" and suggestion.details["name"] == "Shell"

    # Rejected once, it isn't suggested again, and the report says why.
    store.decide(suggestion.id, "rejected", "", NOW)
    code, report = run(Analysts(), "--again")
    assert code == 0 and len(store.runs()) == 1
    assert "suggestions_file" not in report["result"]
    text = (droids / "t2-3po" / report["result"]["report"]).read_text()
    assert "Shell (SHEL): rejected on 2026-11-16" in text


def test_a_check_is_spread_over_several_runs_then_reported_once(run: Any, droids: Path) -> None:
    analysts = Analysts()
    analysts.broken = {"SAP"}
    reports = droids / "t2-3po/reports"

    code, report = run(analysts, "--batch", "4")
    # The three that worked are kept. No verdicts, message or report until the end.
    assert code == 0 and report["result"]["remaining"] == 4
    assert not report["result"]["finished"] and "message" not in report["result"]
    assert "stocks" not in report["result"] and not reports.exists()
    # Named, so that t2-hq keeps them out of public issues.
    assert {"symbol": "SAP", "name": "SAP"} in report["result"]["reviewed"]

    analysts.broken = set()
    code, report = run(analysts, "--batch", "3")
    # The one that failed waits behind those not tried yet.
    assert code == 0 and report["result"]["remaining"] == 1 and "SAP" not in analysts.reviewed

    code, report = run(analysts, "--batch", "3")
    assert code == 0 and report["result"]["finished"]
    assert len(report["result"]["stocks"]) == 6 and len(analysts.reviewed) == 6
    assert len(analysts.overviews) == 1 and len(list(reports.iterdir())) == 1

    # Finished for the month: it ends without asking Trading212 or a model for anything.
    fetched = report["fetched"]
    code, report = run(analysts, "--batch", "3")
    assert code == 0 and "already done" in report["summary"] and report["fetched"] == fetched
    assert len(analysts.reviewed) == 6


def test_a_holding_that_keeps_failing_is_not_assessed_never_sold(run: Any) -> None:
    analysts = Analysts()
    analysts.broken = {"SAP"}
    assert run(analysts)[0] == 0
    # Now nothing else is due, so a day with no progress is a failure.
    code, report = run(analysts)
    assert code == 1 and report["errors"] == ["every holding's review failed"]
    code, report = run(analysts)
    assert code == 0 and report["result"]["finished"]
    assert "SAP" not in {s["symbol"] for s in report["result"]["stocks"]}
    assert "Sell" not in report["result"]["message"]
    assert "Not assessed: SAP, VUSA" in report["result"]["message"]


def test_a_failed_overview_is_tried_again_without_new_reviews(run: Any) -> None:
    analysts = Analysts()
    analysts.broken = {"overview"}
    code, report = run(analysts)
    assert code == 1 and not report["result"]["finished"]
    analysts.broken = set()
    code, report = run(analysts)
    assert code == 0 and report["result"]["overview"] and len(analysts.reviewed) == 6


def test_a_changed_thesis_starts_an_unfinished_month_again(run: Any, folder: Path) -> None:
    analysts = Analysts()
    run(analysts, "--batch", "2")
    (folder / "thesis.md").write_text("A new view.")
    _, report = run(analysts, "--batch", "2")
    assert report["result"]["remaining"] == 5
    assert analysts.reviewed.count("SHEL") == 2


def test_a_dry_run_records_nothing(
    run: Any, droids: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, report = run(Analysts(), "--dry-run", "--batch", "3")
    assert code == 0 and report["dry_run"] is True and len(report["result"]["stocks"]) == 3
    assert "# Holdings review against" in capsys.readouterr().out
    assert list((droids / "t2-3po").iterdir()) == []


def test_real_holdings_are_not_judged_by_the_example_thesis(
    run: Any, droids: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    analysts = Analysts()
    nowhere = {"d2_dir": droids / "none", "k2_dir": droids / "none", "t2_config_dir": None}
    code, report = run(analysts, **nowhere)
    assert code == 2 and "made-up examples" in report["summary"]
    assert report["fetched"] == 0 and analysts.reviewed == []


def test_nothing_is_suggested_for_a_file_outside_the_private_folder(run: Any, droids: Path) -> None:
    (droids / "theses/macro").mkdir(parents=True, exist_ok=True)
    thesis = droids / "theses/macro/core.md"
    thesis.write_text("Mine.")
    code, report = run(Analysts(), t2_config_dir=None, macro_thesis_file=thesis)
    assert code == 0 and report["result"]["config"]["folder"] == "config"
    assert "suggestions_file" not in report["result"]


def test_only_the_monthly_check_may_sell_for_serving_no_pillar() -> None:
    assert "Serving no pillar is enough here" in HOLDING_PROMPT
    assert "Serving no pillar is enough" not in VEHICLE_PROMPT
    assert "not by itself a reason to sell" not in HOLDING_PROMPT
