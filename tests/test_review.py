"""The macro review: every stock in t2-d2's stocks file profiled as a vehicle for one thesis."""

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, get_args

import pytest
import yaml
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.profiles import ModelProfile

from t2_3po import cli
from t2_3po.agents import (
    ADVISOR_PROMPT,
    HOLDING_PROMPT,
    ORCHESTRATOR_PROMPT,
    VEHICLE_PROMPT,
)
from t2_3po.market import MarketData
from t2_3po.models import Proposal, StrategyName
from t2_3po.runlog import last_attempted, last_reviewed
from t2_3po.stocks import Stock, StocksError, due_stocks, load_stocks, select_stocks

EXAMPLES = Path(__file__).parents[1] / "examples"

STOCKS_YAML = """
markets:
  uk:
    currency: GBP
    tickers:
      - {symbol: NG., t212_ticker: NGl_EQ, name: National Grid, strategy: mild}
  us:
    currency: USD
    tickers:
      - {symbol: RKLB, t212_ticker: VACQ_US_EQ, name: RocketLab, strategy: moderate}
      - {symbol: HOOD, t212_ticker: HOOD_US_EQ, name: Robinhood, strategy: mild}
watchlist:
  - {symbol: SPY, name: S&P 500 ETF}
"""


def _profile(
    ticker: str, status: str, role: str, pillars: list[str], weight: float, strategy: str | None
) -> dict[str, Any]:
    return {
        "thesis_status": status,
        "thesis_pillars": pillars,
        "pillar_link": f"{ticker} link.",
        "role": role,
        "role_case": f"{ticker} role case.",
        "key_metrics": [{"name": "Revenue CAGR", "value": "12%", "reading": "Steady growth."}],
        "outlook": f"{ticker} outlook.",
        "key_risks": [f"{ticker} risk."],
        # Without the trailing dot, to check the allocation is pinned to the stock's own symbol.
        "proposed_allocation": {
            "ticker": ticker.rstrip("."),
            "target_weight": weight,
            "action": "HOLD",
            "reasoning": "Why.",
        },
        "suggested_strategy": strategy,
        "strategy_reasoning": "Because." if strategy else None,
    }


PROFILES = {
    "NG.": _profile("NG.", "VALIDATED", "STABILITY", ["Suppliers"], 0.06, None),
    "RKLB": _profile("RKLB", "VALIDATED", "GROWTH", ["Space"], 0.05, "aggressive"),
    # Robinhood is already on mild, so suggesting mild isn't a change.
    "HOOD": _profile("HOOD", "REJECTED", "NEITHER", [], 0.0, "mild"),
}

OVERVIEW = {
    "summary": "Space and suppliers are covered.",
    "pillar_coverage": [
        {"pillar": "Space", "stocks": ["RKLB"], "assessment": "One growth vehicle."},
        {"pillar": "Fintech", "stocks": [], "assessment": "Not covered."},
    ],
    "growth_stability_balance": "Balanced.",
    "overlaps": ["None found."],
    "gaps": ["No fintech vehicle."],
}


class Recorder:
    """Scripted review agents that record every agent's instructions and prompt."""

    def __init__(self, overview_fails: bool = False, unavailable: str | None = None) -> None:
        self.overview_fails = overview_fails
        self.unavailable = unavailable
        self.instructions: dict[str, str] = {}
        self.prompts: dict[str, list[str]] = {"vehicle": [], "overview": [], "council": []}
        self.model = FunctionModel(
            self._respond, profile=ModelProfile(supports_json_schema_output=True)
        )

    def _respond(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        prompt = str(messages[-1].parts[0].content)  # type: ignore[union-attr]
        text = info.instructions or ""
        if "You are the Vehicle Analyst" in text:
            name, ticker = "vehicle", prompt.split('<thesis ticker="')[1].split('"')[0]
            if ticker == self.unavailable:
                raise ModelHTTPError(503, "gemini-3.6-flash", {"status": "UNAVAILABLE"})
            output: Any = PROFILES[ticker]
        elif "You are the Portfolio Reviewer" in text:
            name, output = "overview", ("not json" if self.overview_fails else OVERVIEW)
        else:
            name, output = "council", COUNCIL[text.split("You are the ")[1].split(" ")[0]]
        self.instructions[name] = text
        self.prompts[name].append(prompt)
        return ModelResponse(
            parts=[TextPart(output if isinstance(output, str) else json.dumps(output))]
        )


ANALYST = {"summary": "A case.", "key_points": ["Point"], "conviction": "MEDIUM"}
COUNCIL: dict[str, Any] = {
    "Bull": ANALYST,
    "Bear": ANALYST,
    "Quantitative": {
        "summary": "Mixed.",
        "valuation_assessment": "Fair.",
        "balance_sheet_assessment": "Strong.",
        "claim_checks": [],
    },
    "Lead": {
        "thesis_status": "VALIDATED",
        "executive_summary": "Summary.",
        "critique": "Critique.",
        "key_risks": [],
        "portfolio_warnings": [],
        "proposed_allocations": [],
        "suggested_config_updates": [],
    },
}


INFO = {"sector": "Utilities", "currentPrice": 100.0, "currency": "USD"}


def _run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    recorder: Recorder,
    *flags: str,
    fetched: list[str] | None = None,
    failing: str | None = None,
) -> int:
    (tmp_path / "core.md").write_text("Bullish on space and suppliers. Five years plus.")
    (tmp_path / "stocks.yaml").write_text(STOCKS_YAML)

    def fetch(symbol: str) -> dict[str, Any]:
        if fetched is not None:
            fetched.append(symbol)
        if symbol == failing:
            raise RuntimeError("boom")
        return INFO

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "build_model", lambda _: recorder.model)
    monkeypatch.setattr(cli, "MarketData", lambda: MarketData(fetcher=fetch))
    return cli.main(
        ["review", "--thesis", "core.md", "--stocks", "stocks.yaml", "--no-portfolio", *flags]
    )


def _stock(symbol: str, t212_ticker: str) -> Stock:
    return Stock(symbol=symbol, t212_ticker=t212_ticker, name=symbol, strategy="mild")


def test_load_stocks_reads_every_market_and_skips_the_watchlist(tmp_path: Path) -> None:
    path = tmp_path / "stocks.yaml"
    path.write_text(STOCKS_YAML)

    assert [stock.symbol for stock in load_stocks(path)] == ["NG.", "RKLB", "HOOD"]


@pytest.mark.parametrize("content", ["markets: {}", "not: [valid", "markets: {uk: {tickers: [1]}}"])
def test_load_stocks_rejects_unusable_files(tmp_path: Path, content: str) -> None:
    path = tmp_path / "stocks.yaml"
    path.write_text(content)

    with pytest.raises(StocksError):
        load_stocks(path)


@pytest.mark.parametrize(
    ("symbol", "t212_ticker", "yahoo"),
    [
        ("RKLB", "VACQ_US_EQ", "RKLB"),
        ("NVDA", "NVDA_US_EQ", "NVDA"),
        ("NG.", "NGl_EQ", "NG.L"),
        ("ASML", "ASMLa_EQ", "ASML.AS"),
    ],
)
def test_yahoo_symbol(symbol: str, t212_ticker: str, yahoo: str) -> None:
    assert _stock(symbol, t212_ticker).yahoo_symbol == yahoo


def test_select_ignores_case_and_trailing_dot() -> None:
    stocks = [_stock("NG.", "NGl_EQ"), _stock("HOOD", "HOOD_US_EQ")]

    assert select_stocks(stocks, []) == stocks
    assert select_stocks(stocks, ["ng"]) == stocks[:1]


def test_select_rejects_a_typo() -> None:
    with pytest.raises(StocksError, match="HOOOD"):
        select_stocks([_stock("HOOD", "HOOD_US_EQ")], ["HOOOD"])


def test_every_stock_is_profiled_then_reviewed_together(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    recorder = Recorder()
    fetched: list[str] = []

    assert _run(tmp_path, monkeypatch, recorder, "--dry-run", fetched=fetched) == 0

    assert sorted(fetched) == ["HOOD", "NG.L", "RKLB"]
    assert len(recorder.prompts["vehicle"]) == 3
    assert all("Bullish on space and suppliers." in p for p in recorder.prompts["vehicle"])
    assert any(
        "RocketLab (RKLB), currently on the `moderate` strategy" in p
        for p in recorder.prompts["vehicle"]
    )
    assert recorder.prompts["council"] == []

    [overview_prompt] = recorder.prompts["overview"]
    assert "Bullish on space and suppliers." in overview_prompt
    assert all(f'"symbol": "{s}"' in overview_prompt for s in ("NG.", "RKLB", "HOOD"))

    output = capsys.readouterr().out
    assert "No fintech vehicle." in output
    assert "| Fintech | None | Not covered. |" in output
    table = output[output.index("| Stock | Fit |") :]
    # Same status, so growth comes before stability; the rejected stock comes last.
    assert table.index("RocketLab") < table.index("National Grid") < table.index("Robinhood")
    assert (
        "| RocketLab (RKLB) | VALIDATED | Space | GROWTH | HOLD | 5.0% | moderate | aggressive |"
        in table
    )
    assert "| Robinhood (HOOD) | REJECTED | None | NEITHER | HOLD | 0.0% | mild | mild |" in table
    assert "## National Grid (NG.): VALIDATED, STABILITY" in output
    assert "Target weights add up to 11.0% of the ISA" in output
    assert sorted(p.name for p in tmp_path.iterdir()) == ["core.md", "stocks.yaml"]


def test_vehicle_analyst_is_told_not_to_sell_only_for_serving_no_pillar() -> None:
    assert "Serving no pillar is not by itself a reason to sell" in VEHICLE_PROMPT


@pytest.mark.parametrize(
    "prompt", [VEHICLE_PROMPT, HOLDING_PROMPT, ORCHESTRATOR_PROMPT, ADVISOR_PROMPT]
)
def test_every_adviser_is_told_what_each_strategy_does(prompt: str) -> None:
    assert all(f"- {name}: " in prompt for name in get_args(StrategyName))
    assert "from deep_value to mild stops it being bought" in prompt


def test_the_strategies_are_those_of_the_example_configuration() -> None:
    modes = yaml.safe_load((EXAMPLES / "strategy.example.yaml").read_text("utf-8"))["buy"]["modes"]
    assert set(get_args(StrategyName)) == set(modes)


def test_deep_value_can_be_suggested_and_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(
        PROFILES, "NG.", _profile("NG.", "VALIDATED", "STABILITY", [], 0.06, "deep_value")
    )
    monkeypatch.setitem(
        PROFILES, "HOOD", _profile("HOOD", "VALIDATED", "GROWTH", [], 0.02, "deep_value")
    )
    on_deep_value = STOCKS_YAML.replace(
        "name: Robinhood, strategy: mild", "name: Robinhood, strategy: deep_value"
    )
    monkeypatch.setattr(f"{__name__}.STOCKS_YAML", on_deep_value)
    assert _run(tmp_path, monkeypatch, Recorder()) == 0

    proposals = [
        Proposal.model_validate_json(p.read_text())
        for p in (tmp_path / "proposals").glob("proposal_*.json")
    ]
    updates = {p.ticker: [u.strategy for u in p.suggested_config_updates] for p in proposals}
    assert updates["NG."] == ["deep_value"]
    assert updates["HOOD"] == []


def test_a_real_run_writes_one_report_and_a_proposal_per_stock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _run(tmp_path, monkeypatch, Recorder()) == 0

    reports = [p.name.split("_", 1)[1] for p in (tmp_path / "reports").iterdir()]
    assert reports == ["macro_review.md"]
    proposals = [
        Proposal.model_validate_json(p.read_text())
        for p in (tmp_path / "proposals").glob("proposal_*.json")
    ]
    by_ticker = {p.ticker: p for p in proposals}
    assert sorted(by_ticker) == ["HOOD", "NG.", "RKLB"]
    assert by_ticker["NG."].proposed_allocations[0].ticker == "NG."
    assert [u.strategy for u in by_ticker["RKLB"].suggested_config_updates] == ["aggressive"]
    assert by_ticker["HOOD"].suggested_config_updates == []
    assert by_ticker["NG."].thesis_file == "core.md"


def test_the_run_report_carries_a_short_summary_of_each_recommendation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _run(tmp_path, monkeypatch, Recorder()) == 0

    [run] = Path(os.environ["T2_RUNS_DIR"]).glob("*-review.json")
    stocks = {e["symbol"]: e for e in json.loads(run.read_text())["result"]["stocks"]}
    rklb = stocks["RKLB"]
    assert (rklb["name"], rklb["action"], rklb["target_weight"]) == ("RocketLab", "HOLD", 0.05)
    assert rklb["summary"].splitlines() == [
        "RKLB RocketLab: HOLD at 5.0% (VALIDATED, GROWTH)",
        "Pillars: Space",
        "Strategy: moderate -> aggressive suggested",
        "Why: Why.",
        "Risk: RKLB risk.",
    ]
    assert stocks["HOOD"]["summary"].splitlines()[2] == "Strategy: mild, no change"
    assert all(len(e["summary"].splitlines()) <= 5 for e in stocks.values())


def test_summary_lines_are_short() -> None:
    from t2_3po.review import SUMMARY_LINE_CHARS, _clip, _first_sentence

    assert _first_sentence("One.  Two. Three") == "One."
    assert _first_sentence("No full stop") == "No full stop"
    clipped = _clip("x" * 500)
    assert len(clipped) == SUMMARY_LINE_CHARS and clipped.endswith("…")


def test_only_limits_the_review(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fetched: list[str] = []

    assert (
        _run(tmp_path, monkeypatch, Recorder(), "--dry-run", "--only", "HOOD", fetched=fetched) == 0
    )

    assert fetched == ["HOOD"]


def test_due_stocks_takes_the_never_reviewed_then_the_oldest_in_file_order() -> None:
    stocks = [_stock(s, f"{s}_US_EQ") for s in ["A", "B", "C", "D", "E"]]
    last = {
        "a": datetime(2026, 11, 20, tzinfo=UTC),
        "B": datetime(2026, 11, 18, tzinfo=UTC),
        "D": datetime(2026, 11, 18, tzinfo=UTC),
        "GONE": datetime(2026, 11, 1, tzinfo=UTC),
    }

    assert [s.symbol for s in due_stocks(stocks, last, 2)] == ["C", "E"]
    # File order is kept in the batch; B and D tie, so B, the earlier in the file, is due first.
    assert [s.symbol for s in due_stocks(stocks, last, 3)] == ["B", "C", "E"]
    assert len(due_stocks(stocks, last, 10)) == 5


def test_last_reviewed_skips_dry_runs_other_commands_and_unreadable_reports() -> None:
    def report(command: str, started: str, symbols: list[str], dry_run: bool = False) -> Any:
        return {
            "command": command,
            "started_at": started,
            "dry_run": dry_run,
            "result": {"stocks": [{"symbol": s} for s in symbols]},
        }

    reports = [
        report("review", "2026-11-20T07:00:00+00:00", ["NG.", "HOOD"]),
        report("review", "2026-11-21T07:00:00+00:00", ["HOOD"]),
        report("review", "2026-11-22T07:00:00+00:00", ["RKLB"], dry_run=True),
        report("evaluate", "2026-11-22T07:00:00+00:00", ["RKLB"]),
        {"command": "review", "started_at": "2026-11-22T07:00:00+00:00", "result": {}},
    ]

    assert last_reviewed(reports) == {
        "NG.": datetime(2026, 11, 20, 7, tzinfo=UTC),
        "HOOD": datetime(2026, 11, 21, 7, tzinfo=UTC),
    }


def test_batch_reviews_the_stocks_due_and_records_them_for_the_next_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs = Path(os.environ["T2_RUNS_DIR"])
    runs.mkdir(parents=True, exist_ok=True)
    earlier = {
        "schema": "t2.run-report/1",
        "droid": "t2-3po",
        "command": "review",
        "started_at": "2026-11-20T07:00:00+00:00",
        "dry_run": None,
        "result": {"stocks": [{"symbol": "RKLB"}]},
    }
    (runs / "20261120T070000Z-review.json").write_text(json.dumps(earlier))
    fetched: list[str] = []

    assert _run(tmp_path, monkeypatch, Recorder(), "--batch", "2", fetched=fetched) == 0

    # RKLB was reviewed two days ago; the other two never have been.
    assert sorted(fetched) == ["HOOD", "NG.L"]
    [latest] = [p for p in runs.glob("*-review.json") if not p.name.startswith("20261120")]
    reviewed = [entry["symbol"] for entry in json.loads(latest.read_text())["result"]["stocks"]]
    assert sorted(reviewed) == ["HOOD", "NG."]


def _review_report(day: int, reviewed: list[str] | None, failed: list[str]) -> dict[str, Any]:
    """A review's run report. With ``reviewed`` None, every review failed: no ``stocks``."""
    result: dict[str, Any] = {"failed": failed}
    if reviewed is not None:
        result["stocks"] = [{"symbol": symbol} for symbol in reviewed]
    return {
        "command": "review",
        "started_at": datetime(2026, 11, day, 7, tzinfo=UTC).isoformat(),
        "dry_run": None,
        "result": result,
    }


def test_last_attempted_takes_the_later_of_a_review_and_a_failure() -> None:
    reports = [
        _review_report(1, ["A", "B"], ["C"]),
        _review_report(2, None, ["A"]),
        _review_report(3, ["C"], []),
        _review_report(4, None, ["D"]) | {"dry_run": True},
    ]

    assert last_attempted(reports) == {
        "A": datetime(2026, 11, 2, 7, tzinfo=UTC),
        "B": datetime(2026, 11, 1, 7, tzinfo=UTC),
        "C": datetime(2026, 11, 3, 7, tzinfo=UTC),
    }
    # A's failure on the 2nd isn't a completed review.
    assert last_reviewed(reports)["A"] == datetime(2026, 11, 1, 7, tzinfo=UTC)


def test_stocks_that_always_fail_take_turns_with_the_others() -> None:
    stocks = [_stock(s, f"{s}_US_EQ") for s in ["A", "B", "C", "D", "E", "F"]]
    always_fail = {"A", "B"}
    reports: list[dict[str, Any]] = []
    batches: list[list[str]] = []
    for day in range(1, 7):
        batch = [s.symbol for s in due_stocks(stocks, last_attempted(reports), 2)]
        batches.append(batch)
        reviewed = [s for s in batch if s not in always_fail]
        failed = [s for s in batch if s in always_fail]
        reports.append(_review_report(day, reviewed or None, failed))

    assert batches == [["A", "B"], ["C", "D"], ["E", "F"]] * 2
    assert sorted(last_reviewed(reports)) == ["C", "D", "E", "F"]


def test_batch_moves_on_from_a_stock_that_failed_in_the_last_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fetched: list[str] = []

    for expected in (1, 0):
        code = _run(
            tmp_path, monkeypatch, Recorder(), "--batch", "1", fetched=fetched, failing="NG.L"
        )
        assert code == expected

    assert fetched == ["NG.L", "RKLB"]


def test_batch_must_be_positive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(SystemExit):
        _run(tmp_path, monkeypatch, Recorder(), "--batch", "0")


def test_one_failed_stock_keeps_the_others_and_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder = Recorder()

    assert _run(tmp_path, monkeypatch, recorder, failing="RKLB") == 1

    [report] = (tmp_path / "reports").iterdir()
    assert "Review failed, so this stock isn't included: RKLB." in report.read_text()
    assert '"symbol": "RKLB"' not in recorder.prompts["overview"][0]
    assert len(list((tmp_path / "proposals").iterdir())) == 2


def test_a_stock_that_fails_on_every_fallback_model_keeps_the_others(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder = Recorder(unavailable="RKLB")
    # Every model in the list is overloaded for RKLB, so FallbackModel raises an exception group.
    recorder.model = FallbackModel(recorder.model, recorder.model)  # type: ignore[assignment]

    assert _run(tmp_path, monkeypatch, recorder) == 1

    [report] = (tmp_path / "reports").iterdir()
    assert "Review failed, so this stock isn't included: RKLB." in report.read_text()
    assert len(list((tmp_path / "proposals").iterdir())) == 2
    [run] = Path(os.environ["T2_RUNS_DIR"]).glob("*-review.json")
    result = json.loads(run.read_text())["result"]
    assert result["failed"] == ["RKLB"]
    assert sorted(entry["symbol"] for entry in result["stocks"]) == ["HOOD", "NG."]


def test_a_failed_overview_still_writes_the_profiles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _run(tmp_path, monkeypatch, Recorder(overview_fails=True)) == 1

    [report] = (tmp_path / "reports").iterdir()
    text = report.read_text()
    assert "The overview failed" in text
    assert "## RocketLab (RKLB): VALIDATED, GROWTH" in text
    assert len(list((tmp_path / "proposals").iterdir())) == 3


def test_a_typo_in_only_fails_before_any_spend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    recorder = Recorder()

    assert _run(tmp_path, monkeypatch, recorder, "--only", "HOOOD") == 2

    assert "HOOOD" in capsys.readouterr().err
    assert recorder.prompts == {"vehicle": [], "overview": [], "council": []}


def test_evaluate_still_runs_the_full_council(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder = Recorder()
    thesis = tmp_path / "NG.md"
    thesis.write_text("---\nticker: NG.\n---\nBody")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "build_model", lambda _: recorder.model)
    monkeypatch.setattr(cli, "MarketData", lambda: MarketData(fetcher=lambda _: INFO))

    assert cli.main(["evaluate", str(thesis), "--no-portfolio", "--dry-run"]) == 0

    assert len(recorder.prompts["council"]) == 4
    assert recorder.prompts["vehicle"] == []
