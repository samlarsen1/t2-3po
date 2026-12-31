"""The macro review: profile every stock as a vehicle for one thesis, then look across them all."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from .agents import ReviewAgents, describe_error, review_overview
from .market import Fundamentals
from .models import (
    Action,
    Confidence,
    ConfigUpdate,
    DraftVerdict,
    Proposal,
    ReviewOverview,
    SuggestionDraft,
    ThesisStatus,
    VehicleProfile,
    VehicleRole,
)
from .output import bullets, cell, metric, write_new
from .pipeline import PORTFOLIO_SKIPPED_WARNING, EvaluationContext
from .portfolio import decision_warnings
from .stocks import Stock
from .thesis import Thesis, ThesisMeta

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class StockReview:
    """One stock's finished profile and the proposal built from it."""

    stock: Stock
    context: EvaluationContext
    profile: VehicleProfile
    proposal: Proposal


SUMMARY_LINE_CHARS = 200


def _first_sentence(text: str) -> str:
    text = " ".join(text.split())
    end = text.find(". ")
    return text if end == -1 else text[: end + 1]


def _clip(line: str) -> str:
    return line if len(line) <= SUMMARY_LINE_CHARS else line[: SUMMARY_LINE_CHARS - 1] + "…"


# The operator reads these on a phone, so they say what the codes mean.
_LIGHT = {Action.BUY: "🟢", Action.HOLD: "🟡", Action.TRIM: "🟠", Action.SELL: "🔴"}
_FIT = {
    ThesisStatus.VALIDATED: ("🎯", "strong"),
    ThesisStatus.VALIDATED_WITH_RISKS: ("✅", "good, with risks"),
    ThesisStatus.NEEDS_REVISION: ("🤔", "unclear"),
    ThesisStatus.REJECTED: ("❌", "poor"),
}
_ROLE = {
    VehicleRole.GROWTH: ("🚀", "growth"),
    VehicleRole.STABILITY: ("🏦", "steady income"),
    VehicleRole.NEITHER: ("🧩", "no clear role"),
}


def _percent(weight: float) -> str:
    """A share to one decimal place, without a trailing ``.0``."""
    if 0 < weight < 0.0005:
        return "under 0.1%"
    return f"{weight * 100:.1f}".removesuffix(".0") + "%"


def _weight_now(review: StockReview) -> str:
    """The stock's current share, or nothing if the portfolio wasn't read."""
    portfolio = review.context.portfolio
    if portfolio is None:
        return ""
    holding = portfolio.holding_for(*review.context.reviewed_tickers())
    return f" (now {_percent(holding.weight if holding else 0.0)})"


def stock_summary(review: StockReview) -> str:
    """The review's recommendation in at most five short lines, for the operator's notifications.

    Built by code from the profile's fields: the opinion and target weight, the thesis fit and
    pillars, the role and strategy, the first sentence of the allocation reasoning and the first
    key risk.
    """
    stock, profile = review.stock, review.profile
    allocation = profile.proposed_allocation
    suggested = profile.suggested_strategy
    strategy = (
        f"{stock.strategy} → {suggested} suggested"
        if suggested and suggested != stock.strategy
        else f"{stock.strategy}, no change"
    )
    fit_icon, fit = _FIT[profile.thesis_status]
    role_icon, role = _ROLE[profile.role]
    lines = [
        f"{_LIGHT[allocation.action]} {stock.name} ({stock.symbol}): opinion {allocation.action}, "
        f"aim for {_percent(allocation.target_weight)} of portfolio{_weight_now(review)}",
        f"{fit_icon} Thesis fit: {fit} – {', '.join(profile.thesis_pillars) or 'serves no pillar'}",
        f"{role_icon} Role: {role} · Strategy: {strategy}",
        f"💡 Why: {_first_sentence(allocation.reasoning)}",
    ]
    if profile.key_risks:
        lines.append(f"⚠️ Risk: {_first_sentence(profile.key_risks[0])}")
    return "\n".join(_clip(line) for line in lines)


def stock_thesis(
    path: Path, macro_thesis: str, stock: Stock, standing: str | None = None
) -> Thesis:
    """Pair the macro thesis with one stock, so the normal data stage can gather its context.

    ``standing`` replaces the words after the stock's name, which give its t2-d2 strategy.
    """
    standing = standing or f"currently on the `{stock.strategy}` strategy in t2-d2."
    return Thesis(
        path=path,
        meta=ThesisMeta(
            ticker=stock.symbol,
            t212_ticker=stock.t212_ticker,
            yahoo_ticker=stock.yahoo_symbol,
        ),
        body=(
            f"{macro_thesis.strip()}\n\n## Stock under review\n\n{stock.name} ({stock.symbol}), "
            f"{standing}"
        ),
    )


def build_vehicle_proposal(
    stock: Stock, context: EvaluationContext, profile: VehicleProfile, now: datetime | None = None
) -> Proposal:
    """Turn a profile into a proposal, checking its allocation against the limits."""
    # The model is asked about one stock, so its allocation is pinned to that stock's symbol.
    allocation = profile.proposed_allocation.model_copy(update={"ticker": stock.symbol})
    computed = decision_warnings(
        [allocation],
        context.portfolio,
        context.limits,
        context.reviewed_tickers(),
        context.fundamentals.sector,
    )
    updates = []
    if profile.suggested_strategy and profile.suggested_strategy != stock.strategy:
        reasoning = profile.strategy_reasoning or "No reasoning given."
        updates.append(
            ConfigUpdate(
                ticker=stock.symbol, strategy=profile.suggested_strategy, reasoning=reasoning
            )
        )
    return Proposal(
        timestamp=(now or datetime.now(UTC)).replace(microsecond=0),
        thesis_status=profile.thesis_status,
        portfolio_warnings=list(dict.fromkeys([*context.warnings, *computed])),
        proposed_allocations=[allocation],
        suggested_config_updates=updates,
        ticker=stock.symbol,
        thesis_file=context.thesis.path.name,
    )


def strategy_drafts(
    reviews: list[StockReview],
) -> tuple[list[SuggestionDraft], list[DraftVerdict]]:
    """A draft suggestion for each stock whose review proposes another strategy.

    They then go through ``finalize``, like the weekly advice. Nobody has argued against them, so
    none has high confidence.
    """
    drafts: list[SuggestionDraft] = []
    verdicts: list[DraftVerdict] = []
    for review in reviews:
        stock, profile = review.stock, review.profile
        for update in review.proposal.suggested_config_updates:
            confidence: Confidence = (
                "MEDIUM" if profile.thesis_status is ThesisStatus.VALIDATED else "LOW"
            )
            drafts.append(
                SuggestionDraft(
                    kind="change_mode",
                    droid="t2-d2",
                    symbol=stock.symbol,
                    proposed=update.strategy,
                    rationale=update.reasoning,
                    evidence=[f"{m.name}: {m.value}. {m.reading}" for m in profile.key_metrics],
                    expected_effect=(
                        f"t2-d2 buys it on the {update.strategy} strategy instead of "
                        f"{stock.strategy}."
                    ),
                    risk=profile.key_risks[0] if profile.key_risks else "None given.",
                    confidence=confidence,
                )
            )
            verdicts.append(
                DraftVerdict(
                    index=len(drafts),
                    keep=True,
                    confidence=confidence,
                    note="From a daily review. No second analyst has challenged it.",
                )
            )
    return drafts, verdicts


def overview_prompt(macro_thesis: str, reviews: list[StockReview]) -> str:
    """Render the thesis and every profile for the Portfolio Reviewer."""
    profiles = [
        {
            "symbol": r.stock.symbol,
            "name": r.stock.name,
            "sector": r.context.fundamentals.sector,
            "industry": r.context.fundamentals.industry,
            "t2d2_strategy": r.stock.strategy,
            **r.profile.model_dump(
                mode="json", exclude={"suggested_strategy", "strategy_reasoning"}
            ),
        }
        for r in reviews
    ]
    return (
        f"<thesis>\n{macro_thesis.strip()}\n</thesis>\n\n"
        f"<profiles>\n{json.dumps(profiles, indent=2)}\n</profiles>"
    )


async def overview_or_none(
    agents: ReviewAgents,
    macro_thesis: str,
    reviews: list[StockReview],
    errors: tuple[type[Exception], ...],
) -> ReviewOverview | None:
    """Run the Portfolio Reviewer. A failure is logged, as the profiles are still worth writing."""
    try:
        return await review_overview(agents, overview_prompt(macro_thesis, reviews))
    except errors as exc:
        logger.error("overview_failed error=%s", exc)
        return None


_ROLE_ORDER = list(VehicleRole)
_STATUS_ORDER = list(ThesisStatus)


def _order(reviews: list[StockReview]) -> list[StockReview]:
    """Best fit first, then growth before stability before neither."""
    return sorted(
        reviews,
        key=lambda r: (
            _STATUS_ORDER.index(r.profile.thesis_status),
            _ROLE_ORDER.index(r.profile.role),
        ),
    )


def _money(value: float | None) -> str:
    if value is None:
        return "n/a"
    for size, suffix in ((1e9, "bn"), (1e6, "m")):
        if abs(value) >= size:
            return f"{value / size:,.2f}{suffix}"
    return f"{value:,.0f}"


def _history(data: Fundamentals) -> str:
    if not data.annual:
        return "No annual history was available.\n"
    rows = "\n".join(
        f"| {a.year_end} | {_money(a.revenue)} | {_money(a.net_income)} "
        f"| {_money(a.free_cash_flow)} |"
        for a in data.annual
    )
    return (
        f"| Year end | Revenue | Net income | Free cash flow |\n|---|---|---|---|\n{rows}\n\n"
        f"Revenue CAGR {metric(data.revenue_cagr, percent=True)}, profitable "
        f"{data.profitable_years or 'n/a'} years, free cash flow positive "
        f"{data.positive_fcf_years or 'n/a'} years. Figures in "
        f"{data.financial_currency or 'currency n/a'}.\n"
    )


def _stock_section(review: StockReview) -> str:
    profile, stock, data = review.profile, review.stock, review.context.fundamentals
    allocation = review.proposal.proposed_allocations[0]
    metrics = "\n".join(
        f"| {cell(m.name)} | {cell(m.value)} | {cell(m.reading)} |" for m in profile.key_metrics
    )
    pillars = ", ".join(profile.thesis_pillars) or "None"
    strategy = (
        f"Suggest `strategy: {update.strategy}` (now `{stock.strategy}`). {update.reasoning}"
        if (update := next(iter(review.proposal.suggested_config_updates), None))
        else f"No change from `{stock.strategy}`."
    )
    warnings = [w for w in review.proposal.portfolio_warnings if w != PORTFOLIO_SKIPPED_WARNING]
    return f"""## {stock.name} ({stock.symbol}): {profile.thesis_status}, {profile.role}

**Pillars:** {pillars}. {profile.pillar_link}

**Role:** {profile.role_case}

| Metric | Value | Reading |
|---|---|---|
{metrics}

**Outlook:** {profile.outlook}

**Key risks:**

{bullets(profile.key_risks)}

**Proposal:** {allocation.action} at {allocation.target_weight:.1%}. {allocation.reasoning}

**t2-d2 strategy:** {strategy}

**Portfolio warnings:**

{bullets(warnings)}

**History ({data.symbol}):**

{_history(data)}"""


def _overview_section(overview: ReviewOverview | None) -> str:
    if overview is None:
        return "## Overview\n\nThe overview failed, so only the stock profiles are below.\n"
    coverage = "\n".join(
        f"| {cell(c.pillar)} | {', '.join(c.stocks) or 'None'} | {cell(c.assessment)} |"
        for c in overview.pillar_coverage
    )
    return f"""## Overview

{overview.summary}

| Pillar | Stocks | Coverage |
|---|---|---|
{coverage}

**Growth and stability:** {overview.growth_stability_balance}

**Overlaps:**

{bullets(overview.overlaps)}

**Gaps:**

{bullets(overview.gaps)}
"""


def render_review(
    thesis_name: str,
    reviews: list[StockReview],
    overview: ReviewOverview | None,
    failed: list[str],
    portfolio_evaluated: bool,
    title: str = "Macro review",
    findings: str = "",
    listed: Mapping[str, str] | None = None,
) -> str:
    """Render the whole review as one markdown report.

    Args:
        thesis_name: The thesis's file name.
        reviews: Every finished review.
        overview: The view across them, or ``None`` if it failed.
        failed: Symbols whose review failed.
        portfolio_evaluated: Whether the portfolio was read.
        title: The report's title.
        findings: A section to put before the overview.
        listed: How ``stocks.yaml`` lists each stock, by Trading212 code. Adds a column.
    """
    ordered = _order(reviews)
    rows = []
    for r in ordered:
        allocation = r.proposal.proposed_allocations[0]
        suggested = next(
            (u.strategy for u in r.proposal.suggested_config_updates), r.stock.strategy
        )
        rows.append(
            f"| {r.stock.name} ({r.stock.symbol}) | {r.profile.thesis_status} "
            f"| {', '.join(r.profile.thesis_pillars) or 'None'} | {r.profile.role} "
            f"| {allocation.action} | {allocation.target_weight:.1%} "
            f"| {r.stock.strategy} | {suggested} |"
            + (f" {listed[r.stock.t212_ticker]} |" if listed is not None else "")
        )
    total = sum(r.proposal.proposed_allocations[0].target_weight for r in reviews)
    # Each stock is sized alone, so nothing else stops the targets adding up to too much.
    warnings = [f"Target weights add up to {total:.1%} of the ISA. Each stock was sized alone."]
    if not portfolio_evaluated:
        warnings.append(PORTFOLIO_SKIPPED_WARNING)
    warnings += [f"Review failed, so this stock isn't included: {symbol}." for symbol in failed]
    timestamp = reviews[0].proposal.timestamp if reviews else datetime.now(UTC)
    table = "\n".join(rows)
    sections = "\n".join(_stock_section(r) for r in ordered)
    extra, rule = (" In stocks.yaml |", "---|") if listed is not None else ("", "")
    return f"""# {title} against `{thesis_name}`

{timestamp:%Y-%m-%d %H:%M} UTC. {len(reviews)} stocks reviewed. Advisory output for human \
review; nothing has been executed.

{bullets(warnings)}

{findings}{_overview_section(overview)}
## Stocks

| Stock | Fit | Pillars | Role | Action | Target weight | Strategy now | Suggested |{extra}
|---|---|---|---|---|---|---|---|{rule}
{table}

{sections}"""


def write_review(report: str, timestamp: datetime, reports_dir: Path) -> Path:
    """Write ``YYYY-MM-DD_macro_review.md``."""
    return write_new(reports_dir, f"{timestamp:%Y-%m-%d}_macro_review", ".md", report)


async def gather_profiles(
    stocks: list[Stock],
    profile: Callable[[Stock], Awaitable[StockReview]],
    errors: tuple[type[Exception], ...],
    concurrency: int,
) -> tuple[list[StockReview], list[str]]:
    """Profile every stock a few at a time. One failure doesn't lose the others."""
    semaphore = asyncio.Semaphore(concurrency)

    async def one(stock: Stock) -> StockReview | None:
        async with semaphore:
            try:
                return await profile(stock)
            except errors as exc:
                logger.error("review_failed stock=%s error=%s", stock.symbol, describe_error(exc))
                return None

    outcomes = await asyncio.gather(*(one(stock) for stock in stocks))
    reviews = [outcome for outcome in outcomes if outcome is not None]
    failed = [s.symbol for s, outcome in zip(stocks, outcomes, strict=True) if outcome is None]
    return reviews, failed
