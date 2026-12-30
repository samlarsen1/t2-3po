"""The strategies the models know and may suggest come from the strategy file."""

import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError
from pydantic_ai.models.test import TestModel

from t2_3po import cli
from t2_3po.agents import (
    ADVISOR_PROMPT,
    HOLDING_PROMPT,
    ORCHESTRATOR_PROMPT,
    REVIEWER_PROMPT,
    VEHICLE_PROMPT,
    build_advise_agents,
    build_council,
    build_review_agents,
)
from t2_3po.configs import ConfigReadError, load_modes
from t2_3po.source import APP_DIR
from t2_3po.strategies import (
    NOT_UNDER_REVIEW,
    PLACEHOLDER,
    decision_output,
    describe,
    instructions,
    vehicle_output,
)
from t2_3po.t2config import ConfigFolder
from test_review import PROFILES, STOCKS_YAML, Recorder, _profile, _run

# Made-up names, to show that none is built in.
MODES: dict[str, dict[str, Any]] = {
    "patient": {
        "description": "Buys long\n  slumps {slowly}.",
        "require_rising_trend_sma": False,
        "max_portfolio_weight_pct": 4.0,
    },
    "steady": {"description": "Buys dips."},
    "bare": {},
}


def test_each_strategy_is_described_from_its_settings() -> None:
    text = describe(MODES)
    assert "- patient: Buys long slumps {slowly}. Buying stops at 4% of the portfolio." in text
    assert "- steady: Buys dips." in text
    assert "- bare: No description." in text
    assert "while the long-term average price is falling: patient." in text


@pytest.mark.parametrize("falls", [True, False])
def test_no_contrast_is_drawn_when_every_strategy_is_alike(falls: bool) -> None:
    modes = {name: {"require_rising_trend_sma": not falls} for name in ("a", "b")}
    assert "long-term average" not in describe(modes)


@pytest.mark.parametrize(
    "prompt",
    [VEHICLE_PROMPT, HOLDING_PROMPT, ORCHESTRATOR_PROMPT, ADVISOR_PROMPT, REVIEWER_PROMPT],
)
def test_every_adviser_is_told_the_strategies(prompt: str) -> None:
    assert prompt.count(PLACEHOLDER) == 1
    assert describe(MODES) in instructions(prompt, MODES)
    assert NOT_UNDER_REVIEW in instructions(prompt, None)


def test_only_the_listed_strategies_can_be_suggested() -> None:
    profile = vehicle_output(MODES)
    good = _profile("NG.", "VALIDATED", "STABILITY", [], 0.06, "patient")
    assert profile.model_validate(good).suggested_strategy == "patient"
    assert profile.model_validate(good | {"suggested_strategy": None}).suggested_strategy is None
    with pytest.raises(ValidationError):
        profile.model_validate(good | {"suggested_strategy": "mild"})
    schema = json.dumps(profile.model_json_schema())
    assert '["patient", "steady", "bare"]' in schema and "only if the verdict justifies" in schema

    decision = decision_output(MODES)
    update = {"ticker": "NG.", "strategy": "steady", "reasoning": "Why."}
    values = {
        "thesis_status": "VALIDATED",
        "executive_summary": "",
        "critique": "",
        "key_risks": [],
        "portfolio_warnings": [],
        "proposed_allocations": [],
    }
    made = decision.model_validate(values | {"suggested_config_updates": [update]})
    assert made.suggested_config_updates[0].strategy == "steady"
    with pytest.raises(ValidationError):
        bad = [update | {"strategy": "mild"}]
        decision.model_validate(values | {"suggested_config_updates": bad})


def test_no_agent_is_left_with_the_placeholder() -> None:
    model = TestModel()
    council, review = build_council(model, MODES), build_review_agents(model, MODES)
    advise = build_advise_agents(model, None)
    agents = [council.orchestrator, review.vehicle, review.overview, advise.advisor]
    assert all(PLACEHOLDER not in str(agent._instructions) for agent in agents)


def test_a_review_suggests_a_strategy_from_the_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "t2-config"
    folder.mkdir()
    (folder / "stocks.yaml").write_text(STOCKS_YAML)
    (folder / "strategy.yaml").write_text(
        yaml.safe_dump({"buy": {"modes": MODES}, "sell": {}}, sort_keys=False)
    )
    (folder / "thesis.md").write_text("A thesis.")
    monkeypatch.setenv("T2_CONFIG_DIR", str(folder))
    for symbol, suggested in (("NG.", "patient"), ("RKLB", None), ("HOOD", None)):
        profile = _profile(symbol, "VALIDATED", "GROWTH", [], 0.02, suggested)
        monkeypatch.setitem(PROFILES, symbol, profile)
    recorder = Recorder()

    assert _run(tmp_path, monkeypatch, recorder) == 0

    assert describe(MODES) in recorder.instructions["vehicle"]
    proposals = [json.loads(p.read_text()) for p in (tmp_path / "proposals").iterdir()]
    updates = [u["strategy"] for p in proposals for u in p["suggested_config_updates"]]
    assert updates == ["patient"]


def test_without_t2d2_the_example_strategies_are_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Naming only a stocks file worked before the strategies were read, and still does."""
    monkeypatch.setenv("STOCKS_FILE", "stocks.yaml")
    recorder = Recorder()

    assert _run(tmp_path, monkeypatch, recorder, "--dry-run") == 0

    examples = load_modes(ConfigFolder(APP_DIR / "examples", is_example=True))
    assert describe(examples) in recorder.instructions["vehicle"]


def test_evaluate_stops_on_a_wrong_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("T2_CONFIG_DIR", str(tmp_path / "nowhere"))
    assert cli.main(["evaluate", "x.md", "--no-portfolio"]) == 2
    assert "no configuration folder" in capsys.readouterr().err


@pytest.mark.parametrize("modes", [{}, {"mild": None}, {1: {}}])
def test_malformed_strategies_are_refused(tmp_path: Path, modes: Any) -> None:
    (tmp_path / "strategy.yaml").write_text(yaml.safe_dump({"buy": {"modes": modes}}))
    with pytest.raises(ConfigReadError, match="strategy mode"):
        load_modes(ConfigFolder(tmp_path, is_example=False))
