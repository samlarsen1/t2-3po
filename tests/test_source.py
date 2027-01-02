"""Where the stocks, strategy and thesis come from, and what a suggestion then names."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import yaml

from t2_3po import cli
from t2_3po.advise import check_draft, suggestion_id
from t2_3po.config import Settings
from t2_3po.configs import ConfigReadError, load_d2, load_k2
from t2_3po.source import APP_DIR, find_source
from t2_3po.stocks import load_stocks
from t2_3po.t2config import ConfigFolder
from test_advise import (
    K2_YAML,
    NOW,
    STOCKS_YAML,
    STRATEGY_YAML,
    Agents,
    context,
    draft,
    droids,
    run_cli,
)

__all__ = ["droids"]  # a fixture


@pytest.fixture
def folder(droids: Path) -> Path:
    """The droids' own settings, moved to a t2-config folder beside them."""
    path = droids / "t2-config"
    path.mkdir()
    (path / "stocks.yaml").write_text(STOCKS_YAML)
    both = {"buy": yaml.safe_load(STRATEGY_YAML), "sell": yaml.safe_load(K2_YAML)}
    (path / "strategy.yaml").write_text(yaml.safe_dump(both))
    (path / "thesis.md").write_text("My private thesis.")
    return path


def settings(root: Path, **values: object) -> Settings:
    given = {"d2_dir": root / "t2-d2", "k2_dir": root / "t2-k2", **values}
    return Settings(_env_file=None, **given)  # type: ignore[call-arg, arg-type]


def test_the_folder_gives_the_same_settings_as_the_droids_own_files(
    droids: Path, folder: Path
) -> None:
    app = droids / "t2-3po"
    own = find_source(settings(droids), app)
    assert own.folder is None and own.stocks == droids / "t2-d2/config/stocks.yaml"
    assert own.summary() == {"folder": "config", "example": False, "commit": None}

    # A relative path starts at the app's folder, wherever the command is run from.
    mine = find_source(settings(droids, t2_config_dir="../t2-config"), app)
    assert mine.thesis == folder / "thesis.md" and mine.notes == []
    assert mine.summary()["folder"] == "t2-config"
    assert load_d2(mine.d2) == load_d2(own.d2)
    assert load_k2(mine.k2) == load_k2(own.k2)
    assert load_stocks(mine.stocks) == load_stocks(own.stocks)


def test_a_wrong_setting_never_falls_back(droids: Path, folder: Path) -> None:
    app = droids / "t2-3po"
    with pytest.raises(ConfigReadError, match="no configuration folder"):
        find_source(settings(droids, t2_config_dir="../t2-confg"), app)
    (folder / "thesis.md").unlink()
    with pytest.raises(ConfigReadError, match="missing configuration"):
        find_source(settings(droids, t2_config_dir="../t2-config"), app)
    with pytest.raises(ConfigReadError, match="T2_CONFIG_DIR or STOCKS_FILE, not both"):
        find_source(settings(droids, t2_config_dir="../t2-config", stocks_file="x.yaml"), app)


def test_alone_it_uses_the_examples_and_says_so(tmp_path: Path) -> None:
    alone = find_source(settings(tmp_path))
    assert alone.folder is not None and alone.folder.is_example
    assert "made-up" in alone.notes[0]
    assert load_stocks(alone.stocks)
    assert load_d2(alone.d2).tunables() and load_k2(alone.k2).tunables()
    assert alone.thesis.read_text()


def test_the_portfolio_gets_the_traded_stocks_if_they_can_be_read(
    droids: Path, folder: Path
) -> None:
    chosen = settings(droids, t2_config_dir=str(folder))
    assert [stock.symbol for stock in cli._traded_stocks(chosen)] == ["RIO", "NVDA", "ASML"]
    (folder / "stocks.yaml").write_text("markets: {}")
    assert cli._traded_stocks(chosen) == []
    assert cli._traded_stocks(settings(droids, t2_config_dir=str(droids / "nowhere"))) == []


def test_a_folder_next_door_is_only_mentioned(tmp_path: Path) -> None:
    shutil.copytree(APP_DIR / "examples", tmp_path / "t2-3po/examples")
    (tmp_path / "t2-config").mkdir()
    found = find_source(settings(tmp_path), tmp_path / "t2-3po")
    assert found.folder is not None and found.folder.is_example
    assert "t2-config folder exists but isn't used" in found.notes[1]


def test_a_folder_without_a_droids_section_is_refused(folder: Path) -> None:
    (folder / "strategy.yaml").write_text(STRATEGY_YAML)
    source = ConfigFolder(folder, is_example=False)
    with pytest.raises(ConfigReadError, match="no buy section"):
        load_d2(source)
    with pytest.raises(ConfigReadError, match="no sell section"):
        load_k2(source)


def test_suggestions_name_the_folders_files_and_keep_their_ids(droids: Path, folder: Path) -> None:
    mode = draft(kind="change_mode", symbol="RIO", proposed="moderate")
    dip = draft(kind="change_threshold", key="modes.mild.min_daily_dip_pct", proposed="-2.5")
    rsi = draft(kind="change_threshold", droid="t2-k2", key="overbought.rsi_min", proposed="75")
    expected = [
        (mode, "stocks.yaml", "RIO", "RIO"),
        (dip, "strategy.yaml", "buy.modes.mild.min_daily_dip_pct", dip.key),
        (rsi, "strategy.yaml", "sell.overbought.rsi_min", rsi.key),
    ]
    before = context(droids)
    after = context(droids)
    after.folder = ConfigFolder(folder, is_example=False)
    for item, file, target, name in expected:
        old, new = check_draft(item, before, NOW), check_draft(item, after, NOW)
        assert not isinstance(old, str) and not isinstance(new, str)
        assert (new.suggestion.file, new.suggestion.target) == (file, target)
        # The same id as before, so an answer already given still counts.
        assert new.suggestion.id == old.suggestion.id
        assert new.suggestion.id == suggestion_id(item.kind, item.droid, str(name), item.proposed)


def test_advise_reads_the_folder(
    droids: Path, folder: Path, monkeypatch: pytest.MonkeyPatch, t2_contract_dirs: Path
) -> None:
    for name in ("t2-d2", "t2-k2"):
        shutil.rmtree(droids / name / "config")
    monkeypatch.setenv("T2_CONFIG_DIR", str(folder))
    agents = Agents()
    # run_cli names a thesis file of its own, and two answers to one question are refused.
    assert run_cli(droids, monkeypatch, agents, "advise", "--no-portfolio") == 2
    chosen = settings(Path(".."), t2_config_dir=str(folder), macro_thesis_file=None)
    monkeypatch.setattr(cli, "Settings", lambda: chosen)
    assert run_cli(droids, monkeypatch, agents, "advise", "--no-portfolio") == 0
    assert "My private thesis." in agents.prompts["advisor"]
    [saved] = (droids / "t2-3po/var/suggestions").glob("*_advice.json")
    assert {s["file"] for s in json.loads(saved.read_text())["suggestions"]} == {"stocks.yaml"}
    runs = [json.loads(p.read_text()) for p in (t2_contract_dirs / "runs").glob("*-advise*.json")]
    [good] = [run for run in runs if run["status"] == "ok"]
    assert good["result"]["config"]["folder"] == "t2-config"


def test_review_stops_on_a_wrong_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("T2_CONFIG_DIR", str(tmp_path / "nowhere"))
    assert cli.main(["review", "--no-portfolio", "--dry-run"]) == 2
    assert "no configuration folder" in capsys.readouterr().err
