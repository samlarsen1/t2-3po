"""The monthly check of everything held, against the macro thesis.

The Vehicle Analyst profiles each holding, as in the daily review but with its own
instruction. What follows from its verdict is decided here, by code:

- a holding t2-d2 already trades is reported, with any change of strategy;
- one it doesn't trade is proposed for ``stocks.yaml`` if it fits the thesis, or for sale if not;
- one whose fit is unclear, or that has no company figures, is only reported.

Nothing here can sell. There are more holdings than one day's free model quota allows, so a check is
spread over several runs, and ``Month`` keeps what they have done.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError

from .advise import AdviceRun
from .agents import describe_error
from .configs import MARKET_CURRENCIES, D2Config
from .instruments import Instruments
from .market import Fundamentals
from .models import (
    Action,
    Confidence,
    DraftVerdict,
    Market,
    ReviewOverview,
    SuggestionDraft,
    ThesisStatus,
    VehicleProfile,
)
from .output import bullets
from .pipeline import EvaluationContext
from .portfolio import Limits, PortfolioSnapshot, concentration_warnings
from .review import StockReview, build_vehicle_proposal, render_review, stock_thesis
from .stocks import Stock

logger = logging.getLogger(__name__)

# A holding whose review keeps failing is reported as not assessed after this many days' tries.
MAX_ATTEMPTS = 3
NOT_TRADED = "not traded"
_MARKETS: tuple[Market, ...] = ("uk", "us", "europe")


class Listing(StrEnum):
    """How ``stocks.yaml`` lists a holding."""

    TRADED = "Traded"
    WATCHLIST = "Watchlist"
    NO = "No"


@dataclass(frozen=True)
class HeldStock:
    stock: Stock
    listing: Listing
    weight: float
    market: Market | None

    @property
    def standing(self) -> str | None:
        """What the analyst is told about the stock, or ``None`` for the usual words."""
        if self.listing is Listing.TRADED:
            return None
        return "which the investor holds. t2-d2 doesn't trade it."


def held_stocks(
    portfolio: PortfolioSnapshot, d2: D2Config, instruments: Instruments | None
) -> list[HeldStock]:
    """Every holding, largest first, with how ``stocks.yaml`` lists it."""
    watchlist = {symbol.rstrip(".").upper() for symbol in d2.watchlist}
    held = []
    for holding in portfolio.holdings:
        code = holding.t212_ticker
        instrument = instruments.get(code) if instruments else None
        currency = instrument.currencyCode if instrument else None
        market = next((m for m in _MARKETS if currency in MARKET_CURRENCIES[m]), None)
        traded = d2.find(code)
        if traded is not None:
            held.append(HeldStock(traded.stock, Listing.TRADED, holding.weight, market))
            continue
        short = instrument.shortName if instrument else None
        symbol = (short or code.removesuffix("_EQ").removesuffix("_US")).upper()
        listing = Listing.WATCHLIST if symbol.rstrip(".") in watchlist else Listing.NO
        stock = Stock(
            symbol=symbol, t212_ticker=code, name=holding.name or symbol, strategy=NOT_TRADED
        )
        held.append(HeldStock(stock, listing, holding.weight, market))
    return held


def unassessed_reason(data: Fundamentals) -> str | None:
    """Why the figures can't support a verdict, or ``None`` if they can.

    A fund has a price but none of these. Judged on that, it would look like a company that fails
    every test.
    """
    figures = (
        data.trailing_eps,
        data.revenue_growth,
        data.net_income,
        data.operating_cash_flow,
        data.free_cash_flow,
    )
    if data.annual or any(figure is not None for figure in figures):
        return None
    return "Yahoo has no company figures for it, as for a fund"


# --- What the verdict means -------------------------------------------------------------------


class Outcome(StrEnum):
    IN_LINE = "in line"
    OUT_OF_LINE = "traded, but not in line"
    ADD = "add"
    SELL = "sell"
    UNCLEAR = "unclear"


_ALIGNED = (ThesisStatus.VALIDATED, ThesisStatus.VALIDATED_WITH_RISKS)


def settle(profile: VehicleProfile, held: HeldStock) -> VehicleProfile:
    """Make the allocation of a stock t2-d2 doesn't trade follow from its status.

    The status decides what is proposed, so the report can't say one thing and propose another.
    """
    if held.listing is Listing.TRADED or profile.thesis_status in _ALIGNED:
        return profile
    sell = profile.thesis_status is ThesisStatus.REJECTED
    allocation = profile.proposed_allocation.model_copy(
        update={
            "action": Action.SELL if sell else Action.HOLD,
            "target_weight": 0.0 if sell else held.weight,
        }
    )
    return profile.model_copy(
        update={
            "proposed_allocation": allocation,
            "suggested_strategy": None,
            "strategy_reasoning": None,
        }
    )


@dataclass(frozen=True)
class CheckedHolding:
    held: HeldStock
    review: StockReview

    @property
    def outcome(self) -> Outcome:
        profile = self.review.profile
        if profile.thesis_status is ThesisStatus.NEEDS_REVISION:
            return Outcome.UNCLEAR
        traded = self.held.listing is Listing.TRADED
        if profile.thesis_status is ThesisStatus.REJECTED:
            return Outcome.OUT_OF_LINE if traded else Outcome.SELL
        if traded:
            return Outcome.IN_LINE
        # It fits, but the analyst would still sell it: not something to start buying.
        selling = profile.proposed_allocation.action is Action.SELL
        return Outcome.UNCLEAR if selling else Outcome.ADD


# --- The month so far -------------------------------------------------------------------------


class Assessment(BaseModel):
    attempts: int = 0
    profile: VehicleProfile | None = None
    fundamentals: Fundamentals | None = None
    reason: str | None = None

    @property
    def settled(self) -> bool:
        return self.profile is not None or self.reason is not None


class Month(BaseModel):
    """One month's check: each holding's profile, by Trading212 code."""

    month: str
    thesis: str
    holdings: dict[str, Assessment] = Field(default_factory=dict)
    overview_attempts: int = 0
    finished_at: datetime | None = None

    def due(self, held: list[HeldStock], count: int | None) -> list[HeldStock]:
        """The holdings still to review: those that failed last, those t2-d2 doesn't trade first.

        The latter are the ones that need a decision.
        """

        def order(item: HeldStock) -> tuple[int, bool]:
            entry = self.holdings.get(item.stock.t212_ticker, Assessment())
            return entry.attempts, item.listing is Listing.TRADED

        waiting = [
            item
            for item in held
            if not self.holdings.get(item.stock.t212_ticker, Assessment()).settled
        ]
        return sorted(waiting, key=order)[:count]

    def record(
        self,
        item: HeldStock,
        fundamentals: Fundamentals,
        profile: VehicleProfile | None,
        reason: str | None,
    ) -> None:
        self.holdings[item.stock.t212_ticker] = Assessment(
            fundamentals=fundamentals, profile=profile, reason=reason
        )

    def record_failure(self, item: HeldStock) -> None:
        entry = self.holdings.setdefault(item.stock.t212_ticker, Assessment())
        entry.attempts += 1
        if entry.attempts >= MAX_ATTEMPTS:
            entry.reason = f"its review failed {MAX_ATTEMPTS} times"

    def retry_overview(self) -> bool:
        """Count a failed overview. Whether to try it again on a later run."""
        self.overview_attempts += 1
        return self.overview_attempts < MAX_ATTEMPTS

    def checked(
        self,
        item: HeldStock,
        thesis_path: Path,
        macro_thesis: str,
        portfolio: PortfolioSnapshot,
        limits: Limits,
    ) -> CheckedHolding | None:
        """The finished review of a holding, checked against today's portfolio."""
        entry = self.holdings.get(item.stock.t212_ticker)
        if entry is None or entry.profile is None or entry.fundamentals is None:
            return None
        context = EvaluationContext(
            stock_thesis(thesis_path, macro_thesis, item.stock, item.standing),
            entry.fundamentals,
            portfolio,
            limits,
            concentration_warnings(portfolio, limits),
        )
        profile = settle(entry.profile, item)
        proposal = build_vehicle_proposal(item.stock, context, profile)
        return CheckedHolding(item, StockReview(item.stock, context, profile, proposal))

    def unassessed(self, held: list[HeldStock]) -> list[tuple[HeldStock, str]]:
        found = []
        for item in held:
            entry = self.holdings.get(item.stock.t212_ticker)
            if entry is not None and entry.profile is None:
                found.append((item, entry.reason or "its review failed"))
        return found


def thesis_key(macro_thesis: str) -> str:
    return hashlib.sha256(macro_thesis.strip().encode()).hexdigest()[:16]


class MonthStore:
    """Each month's check, under ``var/holdings``."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory

    def _path(self, month: str) -> Path:
        return self.directory / f"{month}.json"

    def load(self, month: str, thesis: str) -> Month:
        """The month so far. Reviews against an older thesis are dropped, unless it is finished."""
        try:
            saved = Month.model_validate_json(self._path(month).read_text(encoding="utf-8"))
        except (OSError, ValidationError):
            return Month(month=month, thesis=thesis)
        if saved.thesis != thesis and saved.finished_at is None:
            return Month(month=month, thesis=thesis)
        return saved

    def save(self, month: Month) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self._path(month.month)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(month.model_dump_json(indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)


async def assess(
    batch: list[HeldStock],
    profile: Callable[[HeldStock], Awaitable[None]],
    month: Month,
    save: Callable[[], None],
    errors: tuple[type[Exception], ...],
    concurrency: int,
) -> list[HeldStock]:
    """Review a few holdings at a time, saving after each. Returns those that failed."""
    semaphore = asyncio.Semaphore(concurrency)
    failed: list[HeldStock] = []

    async def one(item: HeldStock) -> None:
        async with semaphore:
            try:
                await profile(item)
            except errors as exc:
                logger.error(
                    "holding_review_failed stock=%s error=%s",
                    item.stock.symbol,
                    describe_error(exc),
                )
                month.record_failure(item)
                failed.append(item)
            save()

    await asyncio.gather(*(one(item) for item in batch))
    return failed


# --- Suggestions ------------------------------------------------------------------------------


def add_drafts(checked: list[CheckedHolding]) -> tuple[list[SuggestionDraft], list[DraftVerdict]]:
    """A draft suggestion for each holding that fits and isn't in ``stocks.yaml``.

    They then go through ``finalize``, like the weekly advice. Nobody has argued against them, so
    none has high confidence.
    """
    drafts: list[SuggestionDraft] = []
    verdicts: list[DraftVerdict] = []
    for item in checked:
        # One on the watchlist was put there on purpose, so it is only reported.
        if item.outcome is not Outcome.ADD or item.held.listing is Listing.WATCHLIST:
            continue
        stock, profile = item.held.stock, item.review.profile
        confidence: Confidence = (
            "MEDIUM" if profile.thesis_status is ThesisStatus.VALIDATED else "LOW"
        )
        mode = profile.suggested_strategy or "mild"
        why = profile.strategy_reasoning or "No strategy was suggested, so this is the mildest."
        drafts.append(
            SuggestionDraft(
                kind="add_holding",
                droid="t2-d2",
                symbol=stock.symbol,
                market=item.held.market,
                t212_ticker=stock.t212_ticker,
                proposed=mode,
                rationale=f"{profile.pillar_link} {why}",
                evidence=[f"{m.name}: {m.value}. {m.reading}" for m in profile.key_metrics],
                expected_effect=f"t2-d2 starts buying its dips on the {mode} strategy.",
                risk=profile.key_risks[0] if profile.key_risks else "None given.",
                confidence=confidence,
            )
        )
        verdicts.append(
            DraftVerdict(
                index=len(drafts),
                keep=True,
                confidence=confidence,
                note="From the monthly holdings check. No second analyst has challenged it.",
            )
        )
    return drafts, verdicts


# --- Report -----------------------------------------------------------------------------------


def _names(checked: list[CheckedHolding], outcome: Outcome) -> list[CheckedHolding]:
    return [item for item in checked if item.outcome is outcome]


def _why_not(item: CheckedHolding, additions: AdviceRun | None) -> str:
    """Why a holding that fits isn't among the suggestions."""
    if item.held.listing is Listing.WATCHLIST:
        return "it's on your watchlist; move it to its market's tickers if you want it bought"
    if additions is None:
        return "nothing was suggested in this run"
    if item.held.market is None:
        return "t2-d2 doesn't trade in its market, or t2-bb8's instrument list couldn't be read"
    code = item.held.stock.t212_ticker
    return next((d.reason for d in additions.dropped if d.draft.t212_ticker == code), "not checked")


def _additions(
    checked: list[CheckedHolding], additions: AdviceRun | None
) -> tuple[list[tuple[CheckedHolding, str, str]], list[tuple[CheckedHolding, str]]]:
    """The holdings that fit: those suggested, with mode and id, and the rest, with the reason."""
    made = {s.target: s for s in additions.suggestions} if additions else {}
    suggested, held_back = [], []
    for item in _names(checked, Outcome.ADD):
        suggestion = made.get(item.held.stock.t212_ticker)
        if suggestion is None:
            held_back.append((item, _why_not(item, additions)))
        else:
            suggested.append((item, suggestion.proposed, suggestion.id))
    return suggested, held_back


def _label(item: CheckedHolding | HeldStock) -> str:
    stock = item.stock if isinstance(item, HeldStock) else item.held.stock
    return f"{stock.name} ({stock.symbol})"


def render_holdings(
    thesis_name: str,
    checked: list[CheckedHolding],
    unassessed: list[tuple[HeldStock, str]],
    overview: ReviewOverview | None,
    additions: AdviceRun | None,
    notes: list[str],
) -> str:
    """The whole check in the daily review's layout, starting with what it proposes."""
    suggested, held_back = _additions(checked, additions)

    def reasons(outcome: Outcome) -> list[str]:
        return [
            f"{_label(i)}: {i.review.profile.proposed_allocation.reasoning}"
            for i in _names(checked, outcome)
        ]

    sections = [
        (
            "Add to `stocks.yaml`",
            [f"{_label(i)} as `{mode}`, id `{id_}`" for i, mode, id_ in suggested],
        ),
        ("Fits, but not suggested", [f"{_label(i)}: {why}" for i, why in held_back]),
        ("Sell, if you agree (nothing sells it for you)", reasons(Outcome.SELL)),
        ("Traded by t2-d2, but not in line", reasons(Outcome.OUT_OF_LINE)),
        ("Unclear, so nothing is proposed", reasons(Outcome.UNCLEAR)),
        ("Not assessed", [f"{_label(i)}: {why}" for i, why in unassessed]),
        ("Notes", notes),
    ]
    findings = "## Findings\n\n" + "".join(
        f"**{title}:**\n\n{bullets(lines)}\n\n" for title, lines in sections if lines
    )
    if not any(lines for _, lines in sections):
        findings += "Everything you hold is traded and in line.\n\n"
    return render_review(
        thesis_name,
        [item.review for item in checked],
        overview,
        [],
        portfolio_evaluated=True,
        title="Holdings review",
        findings=findings,
        listed={i.held.stock.t212_ticker: str(i.held.listing) for i in checked},
    )


def holdings_message(
    month: str,
    checked: list[CheckedHolding],
    unassessed: list[tuple[HeldStock, str]],
    overview: ReviewOverview | None,
    additions: AdviceRun | None,
) -> str:
    """The short overview t2-hq sends to the operator, before each holding's own summary."""
    suggested, held_back = _additions(checked, additions)

    def symbols(items: list[CheckedHolding]) -> str:
        return ", ".join(i.held.stock.symbol for i in items)

    groups = [
        ("✅ In line", str(len(_names(checked, Outcome.IN_LINE)) or "")),
        ("➕ Add", ", ".join(f"{i.held.stock.symbol} ({mode})" for i, mode, _ in suggested)),
        ("👀 Fits, but not suggested (see the report)", symbols([i for i, _ in held_back])),
        ("🔴 Sell, if you agree", symbols(_names(checked, Outcome.SELL))),
        ("⚠️ Traded, but not in line", symbols(_names(checked, Outcome.OUT_OF_LINE))),
        ("🤔 Unclear", symbols(_names(checked, Outcome.UNCLEAR))),
        ("➖ Not assessed", ", ".join(item.stock.symbol for item, _ in unassessed)),
    ]
    lines = [f"{month}: {len(checked)} of {len(checked) + len(unassessed)} holdings assessed."]
    lines += [f"{title}: {text}" for title, text in groups if text]
    if overview is not None:
        lines += ["", " ".join(overview.summary.split())]
    return "\n".join(lines)
