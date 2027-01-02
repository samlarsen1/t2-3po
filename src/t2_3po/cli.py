"""Command line entry point.

Exit codes follow the T2 droid contract: 0 success, 1 an evaluation or review failed (or the
portfolio couldn't be fetched), 2 configuration or usage error, 3 skipped (a lock is held). Every
run writes a JSON run report.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from pydantic_ai.exceptions import (
    AgentRunError,
    FallbackExceptionGroup,
    ModelAPIError,
    UnexpectedModelBehavior,
)
from pydantic_ai.models import Model

from .advise import (
    AdviceContext,
    AdviceRun,
    SuggestionStore,
    check_draft,
    finalize,
    render_advice,
    render_context,
    reviewer_prompt,
    since,
)
from .agents import (
    HOLDING_PROMPT,
    build_advise_agents,
    build_council,
    build_model,
    build_review_agents,
    draft_advice,
    profile_vehicle,
    review_advice,
)
from .config import Settings
from .configs import (
    D2_STRATEGY_FILE,
    ConfigReadError,
    D2Config,
    K2Config,
    load_d2,
    load_k2,
    load_modes,
)
from .holdings import (
    CheckedHolding,
    HeldStock,
    Month,
    MonthStore,
    add_drafts,
    assess,
    held_stocks,
    holdings_message,
    render_holdings,
    thesis_key,
    unassessed_reason,
)
from .instruments import Instruments, InstrumentsError
from .market import MarketData, MarketDataError
from .models import AdvisorOutput, Droid, ReviewerOutput, Status
from .output import export_approved, render_report, write_new, write_outputs, write_proposal
from .pipeline import build_proposal, evaluate, gather_context
from .portfolio import Limits, PortfolioSnapshot, fetch_snapshot
from .prices import MIN_CLOSES, PriceHistory, StockStats, dip_days
from .review import (
    StockReview,
    build_vehicle_proposal,
    gather_profiles,
    overview_or_none,
    render_review,
    stock_summary,
    stock_thesis,
    strategy_drafts,
    write_review,
)
from .runlog import D2Activity, d2_activity, k2_latest, last_attempted, load_reports
from .source import APP_DIR, Source, find_source
from .stocks import Stock, StocksError, due_stocks, load_stocks, select_stocks
from .strategies import Modes
from .t2config import STRATEGY, find_config
from .t2contract import Exit, RunReport, Skipped, run_lock, runs_dir, t212_lock
from .t212 import ReadOnlyTrading212Client, Trading212Error
from .thesis import ThesisError, discover_theses, parse_thesis, read_document

logger = logging.getLogger("t2_3po")

DROID = "t2-3po"

MAX_CONCURRENT_REVIEWS = 5

_EVALUATION_ERRORS = (
    ThesisError,
    MarketDataError,
    AgentRunError,
    ModelAPIError,
    # Raised instead of ModelAPIError when every model in GEMINI_MODEL fails.
    FallbackExceptionGroup,
    UnexpectedModelBehavior,
)


def _traded_stocks(settings: Settings) -> list[Stock]:
    """The traded stocks, for their current symbols, or none if they can't be read.

    They only improve the sector lookup here. A command that needs them reports the error itself.
    """
    try:
        return load_stocks(find_source(settings).stocks)
    except (ConfigReadError, StocksError) as exc:
        logger.warning("sector_symbols_unavailable error=%s", exc)
        return []


async def _load_portfolio(settings: Settings, market: MarketData) -> PortfolioSnapshot:
    if settings.t212_api_key is None or settings.t212_api_secret is None:
        raise Trading212Error(
            "T212_API_KEY and T212_API_SECRET must be set, or pass --no-portfolio"
        )
    async with ReadOnlyTrading212Client(
        settings.t212_api_key.get_secret_value(),
        settings.t212_api_secret.get_secret_value(),
        settings.t212_base_url,
    ) as client:
        return await fetch_snapshot(client, market, _traded_stocks(settings))


class SetupError(Exception):
    """Something every evaluation needs is missing. ``code`` is the exit code to use."""

    def __init__(self, code: Exit, message: str) -> None:
        self.code = code
        super().__init__(message)


async def _setup(
    args: argparse.Namespace, settings: Settings
) -> tuple[Model, MarketData, Limits, PortfolioSnapshot | None]:
    """Build what every evaluation needs.

    Raises:
        SetupError: With ``Exit.CONFIG`` for configuration, or ``Exit.FAILED`` if the portfolio
            couldn't be fetched.
        Skipped: If another droid held the Trading212 lock for too long.
    """
    try:
        model = build_model(settings)
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        raise SetupError(Exit.CONFIG, f"configuration error: {exc}") from exc

    market = MarketData()
    limits = Limits(
        max_sector_weight=settings.max_sector_weight,
        max_position_weight=settings.max_position_weight,
    )
    portfolio = None
    if not args.no_portfolio:
        missing_keys = settings.t212_api_key is None or settings.t212_api_secret is None
        try:
            if missing_keys:
                portfolio = await _load_portfolio(settings, market)
            else:
                # Trading212 rate limits are per account, so take turns with the other droids.
                with t212_lock():
                    portfolio = await _load_portfolio(settings, market)
        except Trading212Error as exc:
            print(f"Portfolio error: {exc}", file=sys.stderr)
            code = Exit.CONFIG if missing_keys else Exit.FAILED
            raise SetupError(code, f"portfolio error: {exc}") from exc
    return model, market, limits, portfolio


async def _evaluate(args: argparse.Namespace, settings: Settings, report: RunReport) -> Exit:
    paths = [Path(p) for p in args.theses] or discover_theses(settings.theses_dir)
    if not paths:
        print(f"No theses found in {settings.theses_dir}", file=sys.stderr)
        return report.finish(Exit.CONFIG, f"no theses found in {settings.theses_dir}")

    try:
        modes = _load_modes(_find_source(settings))
    except ConfigReadError as exc:
        print(f"Evaluation error: {exc}", file=sys.stderr)
        return report.finish(Exit.CONFIG, f"evaluation error: {exc}")
    model, market, limits, portfolio = await _setup(args, settings)
    council = build_council(model, modes)

    results: list[dict[str, Any]] = []
    failed: list[str] = []
    for path in paths:
        try:
            thesis = parse_thesis(path)
            context = await gather_context(thesis, market, portfolio, limits)
            result = await evaluate(context, council)
            proposal = build_proposal(context, result)
            if args.dry_run:
                print(render_report(context, result, proposal))
                results.append(
                    {
                        "thesis": str(path),
                        "ticker": proposal.ticker,
                        "status": str(proposal.thesis_status),
                    }
                )
                continue
            written, machine = write_outputs(
                context, result, proposal, settings.reports_dir, settings.proposals_dir
            )
        except _EVALUATION_ERRORS as exc:
            # No proposal is written for a failed evaluation.
            logger.error("evaluation_failed thesis=%s error=%s", path, exc)
            failed.append(str(path))
            continue
        print(f"{proposal.ticker}: {proposal.thesis_status}\n  {written}\n  {machine}")
        results.append(
            {
                "thesis": str(path),
                "ticker": proposal.ticker,
                "status": str(proposal.thesis_status),
                "report": str(written),
                "proposal": str(machine),
            }
        )
    summary = f"{len(results)} of {len(paths)} theses evaluated"
    return report.finish(
        Exit.FAILED if failed else Exit.OK,
        summary,
        {"evaluations": results, "failed": failed, "portfolio": portfolio is not None},
        errors=[f"evaluation failed: {path}" for path in failed],
    )


def _find_source(settings: Settings) -> Source:
    source = find_source(settings)
    for note in source.notes:
        logger.warning("%s", note)
    return source


def _load_modes(source: Source) -> Modes:
    """t2-d2's strategies, which the agents may suggest.

    The example ones, if the stocks or the thesis were named alone and t2-d2 isn't there.
    """
    if isinstance(source.d2, Path) and not (source.d2 / D2_STRATEGY_FILE).exists():
        logger.warning("No t2-d2 strategy file, so the agents were given the example strategies.")
        return load_modes(find_config(APP_DIR, None, (STRATEGY,)))
    return load_modes(source.d2)


def _stock_entry(review: StockReview) -> dict[str, Any]:
    """One stock in a run report's ``result.stocks``."""
    return {
        "symbol": review.stock.symbol,
        "name": review.stock.name,
        "status": str(review.profile.thesis_status),
        "role": str(review.profile.role),
        "action": str(review.profile.proposed_allocation.action),
        "target_weight": review.profile.proposed_allocation.target_weight,
        # At most five lines, which t2-hq sends to the operator on Telegram.
        "summary": stock_summary(review),
    }


def _checks_context(
    source: Source,
    thesis: str,
    d2: D2Config,
    k2: K2Config | None,
    instruments: Instruments | None,
    settings: Settings,
    now: datetime,
) -> AdviceContext:
    """What the checks on a suggestion need, without the figures the advice agents are shown."""
    return AdviceContext(
        droids=["t2-d2"],
        thesis=thesis,
        d2=d2,
        k2=k2,
        instruments=instruments,
        stats={},
        dip_days={},
        activity=D2Activity(),
        k2_decisions=[],
        weights=None,
        cash_weight=None,
        past=SuggestionStore(settings.suggestions_dir).past(
            since(now, settings.rejected_memory_days)
        ),
        lookback_days=settings.advise_lookback_days,
        folder=source.folder,
    )


def _suggest_strategies(
    reviews: list[StockReview], source: Source, thesis: str, settings: Settings
) -> str | None:
    """Record the changes of strategy that a daily review proposes, for t2-hq to open as pull
    requests. Returns the file, or ``None`` if nothing is left to suggest.

    Raises:
        ConfigReadError: If the stocks or the strategy can't be read.
    """
    drafts, verdicts = strategy_drafts(reviews)
    # Only a private folder: the suggestions become pull requests, and the examples aren't real.
    if not drafts or source.folder is None or source.folder.is_example:
        return None
    now = datetime.now(UTC)
    d2, k2 = load_d2(source.d2), load_k2(source.k2)
    run = finalize(
        AdvisorOutput.model_construct(suggestions=drafts, no_change=""),
        ReviewerOutput(verdicts=verdicts),
        _checks_context(source, thesis, d2, k2, None, settings, now),
        {},
        now,
        len(drafts),
        settings.rejected_memory_days,
    ).model_copy(update={"source": "review"})
    for dropped in run.dropped:
        logger.info("suggestion_dropped stock=%s reason=%s", dropped.draft.symbol, dropped.reason)
    if not run.suggestions:
        return None
    return str(SuggestionStore(settings.suggestions_dir).write_run(run))


async def _review(args: argparse.Namespace, settings: Settings, report: RunReport) -> Exit:
    try:
        source = _find_source(settings)
        modes = _load_modes(source)
        thesis_path = Path(args.thesis) if args.thesis else source.thesis
        stocks_path = Path(args.stocks) if args.stocks else source.stocks
        macro_thesis = read_document(thesis_path)
        stocks = select_stocks(load_stocks(stocks_path), args.only)
    except (ConfigReadError, ThesisError, StocksError) as exc:
        print(f"Review error: {exc}", file=sys.stderr)
        return report.finish(Exit.CONFIG, f"review error: {exc}")
    if args.batch is not None:
        # Spread the stocks over several days to stay inside a free tier's daily request quota.
        history = load_reports(runs_dir(), DROID, datetime.min.replace(tzinfo=UTC))
        stocks = due_stocks(stocks, last_attempted(history), args.batch)

    model, market, limits, portfolio = await _setup(args, settings)
    agents = build_review_agents(model, modes)
    print(
        f"Reviewing {len(stocks)} stocks against {thesis_path}: one model call each, "
        "then one across all of them."
    )

    async def profile(stock: Stock) -> StockReview:
        context = await gather_context(
            stock_thesis(thesis_path, macro_thesis, stock), market, portfolio, limits
        )
        vehicle = await profile_vehicle(agents, context.render())
        return StockReview(stock, context, vehicle, build_vehicle_proposal(stock, context, vehicle))

    reviews, failed = await gather_profiles(
        stocks, profile, _EVALUATION_ERRORS, MAX_CONCURRENT_REVIEWS
    )
    if not reviews:
        print("Every review failed, so there is nothing to report.", file=sys.stderr)
        return report.finish(
            Exit.FAILED, "every review failed", {"failed": failed}, errors=["every review failed"]
        )
    overview = await overview_or_none(agents, macro_thesis, reviews, _EVALUATION_ERRORS)
    rendered = render_review(thesis_path.name, reviews, overview, failed, portfolio is not None)
    stocks_result: list[dict[str, Any]] = []
    review_path: str | None = None
    if args.dry_run:
        print(rendered)
    else:
        review_path = str(
            write_review(rendered, reviews[0].proposal.timestamp, settings.reports_dir)
        )
        print(review_path)
    for review in reviews:
        entry = _stock_entry(review)
        if not args.dry_run:
            path = write_proposal(review.proposal, settings.proposals_dir)
            verdict = f"{review.profile.thesis_status}, {review.profile.role}"
            print(f"{review.stock.symbol}: {verdict}\n  {path}")
            entry["proposal"] = str(path)
        stocks_result.append(entry)
    errors = [f"review failed: {symbol}" for symbol in failed]
    if overview is None:
        errors.append("the portfolio overview failed")
    suggestions_file = None
    # Other stocks or another thesis were named by hand, so they aren't the ones t2-d2 trades by.
    if not (args.dry_run or args.stocks or args.thesis):
        try:
            suggestions_file = _suggest_strategies(reviews, source, macro_thesis, settings)
        except ConfigReadError as exc:
            logger.error("suggestions_failed error=%s", exc)
            errors.append("the changes of strategy couldn't be checked, so none are suggested")
    return report.finish(
        Exit.FAILED if errors else Exit.OK,
        f"{len(reviews)} of {len(stocks)} stocks reviewed against {thesis_path.name}",
        {
            "thesis": str(thesis_path),
            "stocks": stocks_result,
            "failed": failed,
            "overview": overview is not None,
            "report": review_path,
            "suggestions_file": suggestions_file,
            "config": source.summary(),
            "portfolio": portfolio is not None,
        },
        errors=errors,
    )


async def _suggest_additions(
    checked: list[CheckedHolding], ctx: AdviceContext, settings: Settings, now: datetime
) -> AdviceRun:
    """Put the holdings that fit through the same checks as any other suggestion."""
    drafts, verdicts = add_drafts(checked)
    # The limit of eight is for a model's answer; these come one from each holding.
    drafted = AdvisorOutput.model_construct(suggestions=drafts, no_change="")
    run = finalize(
        drafted,
        ReviewerOutput(verdicts=verdicts),
        ctx,
        await _new_holding_stats(drafted, ctx, PriceHistory(), now),
        now,
        max(len(drafts), 1),
        settings.rejected_memory_days,
    )
    return run.model_copy(update={"source": "holdings"})


async def _holdings(args: argparse.Namespace, settings: Settings, report: RunReport) -> Exit:
    now = datetime.now(UTC)
    report.dry_run = args.dry_run
    try:
        source = _find_source(settings)
        if source.folder is not None and source.folder.is_example and not args.dry_run:
            raise ConfigReadError(
                "these are the made-up examples, so your holdings weren't checked against them; "
                "set T2_CONFIG_DIR to your own configuration, or use --dry-run"
            )
        macro_thesis = read_document(source.thesis)
        d2 = load_d2(source.d2)
    except (ConfigReadError, ThesisError) as exc:
        print(f"Holdings error: {exc}", file=sys.stderr)
        return report.finish(Exit.CONFIG, f"holdings error: {exc}")

    store = MonthStore(settings.holdings_dir)
    month = store.load(f"{now:%Y-%m}", thesis_key(macro_thesis))
    if args.dry_run or args.again:
        month = Month(month=month.month, thesis=month.thesis)
    if month.finished_at is not None:
        print("This month's holdings check is done. Use --again to repeat it.")
        return report.finish(
            Exit.OK, "this month's holdings check is already done", {"month": month.month}
        )

    model, market, limits, portfolio = await _setup(args, settings)
    if portfolio is None:  # never: this command has no --no-portfolio
        raise SetupError(Exit.FAILED, "the portfolio is needed")
    notes = list(source.notes)
    instruments = None
    try:
        instruments = Instruments.load(settings.bb8_dir)
    except InstrumentsError as exc:
        notes.append(
            f"Holdings can't be checked against Trading212's list, so none are added: {exc}"
        )
    held = held_stocks(portfolio, d2, instruments)
    if not held:
        return report.finish(Exit.OK, "nothing is held", {"month": month.month, "stocks": []})

    agents = build_review_agents(model, d2.modes, HOLDING_PROMPT)
    batch = month.due(held, args.batch)

    async def profile(item: HeldStock) -> None:
        context = await gather_context(
            stock_thesis(source.thesis, macro_thesis, item.stock, item.standing),
            market,
            portfolio,
            limits,
        )
        reason = unassessed_reason(context.fundamentals)
        vehicle = None if reason else await profile_vehicle(agents, context.render())
        month.record(item, context.fundamentals, vehicle, reason)

    def save() -> None:
        # After each holding, so a run that is stopped keeps what it has done.
        if not args.dry_run:
            store.save(month)

    print(f"Reviewing {len(batch)} of {len(held)} holdings against {source.thesis}.")
    failed = await assess(batch, profile, month, save, _EVALUATION_ERRORS, MAX_CONCURRENT_REVIEWS)
    # Named even when unfinished, so that t2-hq knows what may not appear in a public issue.
    result: dict[str, Any] = {
        "month": month.month,
        "thesis": str(source.thesis),
        "reviewed": [{"symbol": i.stock.symbol, "name": i.stock.name} for i in batch],
        "failed": [item.stock.symbol for item in failed],
        "remaining": 0,
        "finished": False,
        "config": source.summary(),
    }
    covered = batch if args.dry_run else held
    remaining = [] if args.dry_run else month.due(held, None)
    if remaining:
        result["remaining"] = len(remaining)
        summary = (
            f"{len(batch) - len(failed)} of {len(batch)} holdings reviewed; "
            f"{len(remaining)} of {len(held)} still to do this month"
        )
        print(summary)
        # One that failed is tried again on a later day. A day on which all of them failed is worth
        # an alert.
        nothing = len(failed) == len(batch)
        errors = ["every holding's review failed"] if nothing else []
        return report.finish(Exit.FAILED if nothing else Exit.OK, summary, result, errors=errors)

    checked = [
        done
        for item in covered
        if (done := month.checked(item, source.thesis, macro_thesis, portfolio, limits))
    ]
    reviews = [item.review for item in checked]
    unassessed = month.unassessed(covered)
    overview = None
    if reviews:
        overview = await overview_or_none(agents, macro_thesis, reviews, _EVALUATION_ERRORS)
        if overview is None and not args.dry_run and month.retry_overview():
            save()
            summary = (
                "every holding is reviewed, but the overview failed; it is tried again next run"
            )
            return report.finish(
                Exit.FAILED, summary, result, errors=["the portfolio overview failed"]
            )

    suggestions = SuggestionStore(settings.suggestions_dir)
    additions = None
    if source.folder is None:
        notes.append("Nothing is suggested for stocks.yaml, as it isn't in a private folder.")
    else:
        ctx = _checks_context(source, macro_thesis, d2, None, instruments, settings, now)
        additions = await _suggest_additions(checked, ctx, settings, now)

    rendered = render_holdings(source.thesis.name, checked, unassessed, overview, additions, notes)
    if args.dry_run:
        print(rendered)
        result["report"] = None
    else:
        path = write_new(settings.reports_dir, f"{now:%Y-%m-%d}_holdings_review", ".md", rendered)
        print(path)
        result["report"] = str(path)
    stocks_result = []
    for review in reviews:
        entry = _stock_entry(review)
        if not args.dry_run:
            entry["proposal"] = str(write_proposal(review.proposal, settings.proposals_dir))
        stocks_result.append(entry)
    # An empty set of suggestions would reach the operator as a message with nothing in it.
    if additions is not None and additions.suggestions and not args.dry_run:
        result["suggestions_file"] = str(suggestions.write_run(additions))
    month.finished_at = now
    save()
    result |= {
        "finished": True,
        "stocks": stocks_result,
        "not_assessed": [
            {"symbol": item.stock.symbol, "name": item.stock.name, "reason": reason}
            for item, reason in unassessed
        ],
        "overview": overview is not None,
        "message": holdings_message(month.month, checked, unassessed, overview, additions),
        "portfolio": True,
    }
    errors = [] if overview is not None or not reviews else ["the portfolio overview failed"]
    return report.finish(
        Exit.FAILED if errors else Exit.OK,
        f"{len(reviews)} of {len(covered)} holdings assessed against {source.thesis.name}",
        result,
        errors=errors,
    )


def _export(args: argparse.Namespace, settings: Settings, report: RunReport) -> Exit:
    if not args.approve:
        print(
            "Refusing to export without --approve. Review the report, then pass --approve.",
            file=sys.stderr,
        )
        return report.finish(Exit.CONFIG, "refused to export without --approve")
    try:
        exported = export_approved(Path(args.proposal), settings.export_dir)
    except (OSError, ValidationError) as exc:
        print(f"Export failed: {exc}", file=sys.stderr)
        return report.finish(Exit.FAILED, "export failed", errors=[str(exc)])
    print(exported)
    return report.finish(Exit.OK, f"exported {args.proposal}", {"export": str(exported)})


_DROIDS: dict[str, Droid] = {"d2": "t2-d2", "k2": "t2-k2"}


async def _advice_context(
    args: argparse.Namespace,
    settings: Settings,
    source: Source,
    portfolio: PortfolioSnapshot | None,
    prices: PriceHistory,
    now: datetime,
) -> AdviceContext:
    """Gather the facts for the advice. Raises ConfigReadError or ThesisError on bad input."""
    droids: list[Droid] = [_DROIDS[args.only]] if args.only else ["t2-d2", "t2-k2"]
    notes = list(source.notes)
    d2 = load_d2(source.d2) if "t2-d2" in droids else None
    k2 = load_k2(source.k2) if "t2-k2" in droids else None
    thesis = read_document(source.thesis)

    instruments = None
    if d2 is not None:
        try:
            instruments = Instruments.load(settings.bb8_dir)
        except InstrumentsError as exc:
            notes.append(f"New holdings can't be checked, so none are suggested: {exc}")

    stats: dict[str, StockStats | None] = {}
    days: dict[str, dict[str, int | None]] = {}
    short: dict[str, int] = {}
    if d2 is not None:
        symbols = {t.stock.symbol: t.stock.yahoo_symbol for t in d2.stocks}
        closes = await prices.many(s for s in symbols.values() if s)
        for symbol, yahoo in symbols.items():
            series = closes.get(yahoo) if yahoo else None
            stats[symbol] = StockStats.from_closes(series) if series else None
            if series:
                days[symbol] = {mode: dip_days(series, cfg) for mode, cfg in d2.modes.items()}
                if len(series) < MIN_CLOSES:
                    short[symbol] = len(series)
        if short:
            listed = ", ".join(f"{symbol} ({n} days)" for symbol, n in sorted(short.items()))
            notes.append(f"Too new to judge, under {MIN_CLOSES} days of prices: {listed}")
        missing = sorted(s for s, value in stats.items() if value is None and s not in short)
        if missing:
            notes.append(f"No usable price history for: {', '.join(missing)}")

    start = since(now, settings.advise_lookback_days)
    activity = (
        d2_activity(load_reports(settings.d2_dir / "var" / "runs", "t2-d2", start))
        if d2 is not None
        else D2Activity()
    )
    if d2 is not None and activity.sessions == 0:
        notes.append(f"No t2-d2 run reports in the last {settings.advise_lookback_days} days.")
    k2_decisions = (
        k2_latest(load_reports(settings.k2_dir / "var" / "runs", "t2-k2", start))
        if k2 is not None
        else []
    )
    if k2 is not None and not k2_decisions:
        notes.append(f"No t2-k2 run reports in the last {settings.advise_lookback_days} days.")

    weights = None
    cash_weight = None
    if portfolio is not None:
        weights = {h.t212_ticker: h.weight for h in portfolio.holdings}
        cash_weight = portfolio.cash_weight
    else:
        notes.append("No portfolio: position weights were not considered.")

    store = SuggestionStore(settings.suggestions_dir)
    return AdviceContext(
        droids=droids,
        thesis=thesis,
        d2=d2,
        k2=k2,
        instruments=instruments,
        stats=stats,
        dip_days=days,
        activity=activity,
        k2_decisions=list(k2_decisions),
        weights=weights,
        cash_weight=cash_weight,
        past=store.past(since(now, settings.rejected_memory_days)),
        lookback_days=settings.advise_lookback_days,
        notes=notes,
        short_history=short,
        folder=source.folder,
    )


async def _new_holding_stats(
    drafts: AdvisorOutput, ctx: AdviceContext, prices: PriceHistory, now: datetime
) -> dict[str, StockStats | None]:
    """Price history for proposed new holdings, so code can check Yahoo knows them."""
    new_symbols = []
    for draft in drafts.suggestions:
        if draft.kind == "add_holding" and ctx.instruments is not None and draft.symbol:
            checked = check_draft(draft, ctx, now)
            if not isinstance(checked, str) and checked.yahoo_symbol:
                new_symbols.append(checked.yahoo_symbol)
    closes = await prices.many(new_symbols)
    return {s: StockStats.from_closes(c) if c else None for s, c in closes.items()}


async def _advise(args: argparse.Namespace, settings: Settings, report: RunReport) -> Exit:
    now = datetime.now(UTC)
    model, _market, _limits, portfolio = await _setup(args, settings)
    prices = PriceHistory()
    try:
        source = _find_source(settings)
        ctx = await _advice_context(args, settings, source, portfolio, prices, now)
    except (ConfigReadError, ThesisError) as exc:
        print(f"Advice error: {exc}", file=sys.stderr)
        return report.finish(Exit.CONFIG, f"advice error: {exc}")

    agents = build_advise_agents(model, ctx.d2.modes if ctx.d2 else None)
    context = render_context(ctx)
    try:
        drafts = await draft_advice(agents, context)
        verdicts = await review_advice(agents, reviewer_prompt(context, drafts))
    except _EVALUATION_ERRORS as exc:
        logger.error("advice_failed error=%s", exc)
        return report.finish(Exit.FAILED, "the advice agents failed", errors=[str(exc)])

    run = finalize(
        drafts,
        verdicts,
        ctx,
        await _new_holding_stats(drafts, ctx, prices, now),
        now,
        settings.max_suggestions,
        settings.rejected_memory_days,
    )
    rendered = render_advice(run, ctx)
    files: dict[str, str] = {}
    if args.dry_run:
        print(rendered)
    else:
        store = SuggestionStore(settings.suggestions_dir)
        files["suggestions_file"] = str(store.write_run(run))
        files["report_file"] = str(
            write_new(settings.reports_dir, f"{now:%Y-%m-%d}_advice", ".md", rendered)
        )
        print(f"{len(run.suggestions)} suggestions")
        print(f"  {files['report_file']}\n  {files['suggestions_file']}")
        for s in run.suggestions:
            print(f"  {s.id}  {s.confidence:<6}  {s.title}")
    return report.finish(
        Exit.OK,
        f"{len(run.suggestions)} suggestions for {', '.join(ctx.droids)}"
        f" ({len(run.dropped)} drafts dropped)",
        {
            "suggestions": [
                {
                    "id": s.id,
                    "kind": s.kind,
                    "droid": s.droid,
                    "target": s.target,
                    "current": s.current,
                    "proposed": s.proposed,
                    "confidence": s.confidence,
                    "repeat": s.repeat,
                }
                for s in run.suggestions
            ],
            "dropped": [{"kind": d.draft.kind, "reason": d.reason} for d in run.dropped],
            "notes": run.notes,
            "config": source.summary(),
            **files,
        },
    )


def _suggestions(args: argparse.Namespace, settings: Settings, report: RunReport) -> Exit:
    store = SuggestionStore(settings.suggestions_dir)
    if args.action in ("accept", "reject"):
        if not args.id:
            print(f"Give the id of the suggestion to {args.action}.", file=sys.stderr)
            return report.finish(Exit.CONFIG, f"no id to {args.action}")
        status: Status = "accepted" if args.action == "accept" else "rejected"
        try:
            suggestion = store.decide(args.id, status, args.note or "", datetime.now(UTC))
        except KeyError:
            print(f"No suggestion with id {args.id}.", file=sys.stderr)
            return report.finish(Exit.CONFIG, f"no suggestion {args.id}")
        print(f"{args.id} {status}: {suggestion.title}")
        return report.finish(Exit.OK, f"{args.id} {status}", {"id": args.id, "status": status})

    decisions = store.decisions()
    rows = []
    for suggestion in sorted(store.suggestions().values(), key=lambda s: s.created_at):
        decision = decisions.get(suggestion.id)
        status = decision.status if decision else "open"
        if status != "open" and not args.all:
            continue
        note = f" ({decision.note})" if decision and decision.note else ""
        rows.append(
            f"{suggestion.id}  {status:<8}  {suggestion.created_at:%Y-%m-%d}  "
            f"{suggestion.confidence:<6}  {suggestion.title}{note}"
        )
    print("\n".join(rows) if rows else "No open suggestions.")
    return report.finish(Exit.OK, f"{len(rows)} suggestions listed", {"count": len(rows)})


def list_gemini_models(api_key: str) -> list[str]:
    """Flash models the key can call with ``generateContent``, without the ``models/`` prefix."""
    from google import genai

    client = genai.Client(api_key=api_key)
    names = [
        model.name.removeprefix("models/")
        for model in client.models.list()
        if model.name
        and "flash" in model.name
        and "generateContent" in (model.supported_actions or [])
    ]
    return sorted(names)


def _models(settings: Settings, report: RunReport) -> Exit:
    if settings.google_api_key is None:
        print("Configuration error: GOOGLE_API_KEY is not set", file=sys.stderr)
        return report.finish(Exit.CONFIG, "GOOGLE_API_KEY is not set")
    try:
        names = list_gemini_models(settings.google_api_key.get_secret_value())
    except Exception as exc:  # the SDK raises several unrelated error types
        print(f"Could not list models: {type(exc).__name__}", file=sys.stderr)
        return report.finish(Exit.FAILED, "could not list models", errors=[type(exc).__name__])
    chosen = settings.gemini_models
    for name in names:
        marker = f"  (GEMINI_MODEL #{chosen.index(name) + 1})" if name in chosen else ""
        print(f"{name}{marker}")
    missing = [name for name in chosen if name not in names]
    if missing:
        print(f"In GEMINI_MODEL but not in this list: {', '.join(missing)}", file=sys.stderr)
    return report.finish(Exit.OK, f"{len(names)} Flash models available", {"models": names})


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="t2-3po", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("evaluate", help="Run the advisory council on investment theses")
    run.add_argument("theses", nargs="*", help="Thesis files (default: every file in THESES_DIR)")
    run.add_argument(
        "--no-portfolio",
        action="store_true",
        help="Skip Trading212; concentration is not checked and the proposal says so",
    )
    run.add_argument(
        "--dry-run",
        action="store_true",
        help="Run the full evaluation, with real model calls, but print the report, not write it",
    )

    review = commands.add_parser(
        "review", help="Review every stock in your stocks file against your macro thesis"
    )
    review.add_argument("--thesis", help="Macro thesis file (default: from your configuration)")
    review.add_argument("--stocks", help="Stocks file (default: from your configuration)")
    review.add_argument(
        "--only", nargs="+", default=[], metavar="SYMBOL", help="Review only these stocks"
    )
    review.add_argument(
        "--batch",
        type=_positive_int,
        metavar="N",
        help="Review only the N stocks tried least recently, by earlier run reports",
    )
    review.add_argument(
        "--no-portfolio",
        action="store_true",
        help="Skip Trading212; concentration is not checked and the proposals say so",
    )
    review.add_argument(
        "--dry-run",
        action="store_true",
        help="Run every review, with real model calls, but print the reports, not write them",
    )

    export = commands.add_parser("export", help="Export a human-approved proposal for t2-d2")
    export.add_argument("proposal", help="Path to a proposal JSON file")
    export.add_argument("--approve", action="store_true", help="Confirm you reviewed the proposal")
    models = commands.add_parser(
        "models", help="List the Gemini Flash models your GOOGLE_API_KEY can use"
    )

    advise = commands.add_parser(
        "advise", help="Suggest changes to t2-d2's and t2-k2's strategy and configuration"
    )
    advise.add_argument(
        "--only", choices=sorted(_DROIDS), help="Advise on one droid only: d2 or k2"
    )
    advise.add_argument(
        "--no-portfolio",
        action="store_true",
        help="Skip Trading212; position weights are not considered",
    )
    advise.add_argument(
        "--dry-run",
        action="store_true",
        help="Run the advice, with real model calls, but print it and record nothing",
    )

    holdings = commands.add_parser(
        "holdings", help="Check everything you hold against your macro thesis, once a month"
    )
    holdings.add_argument(
        "--batch",
        type=_positive_int,
        metavar="N",
        help="Review at most N holdings now; later runs this month carry on from there",
    )
    holdings.add_argument(
        "--again", action="store_true", help="Start this month's check again from the beginning"
    )
    holdings.add_argument(
        "--dry-run",
        action="store_true",
        help="Review the holdings, with real model calls, but print the report and record nothing",
    )
    # It is about what you hold, so it always reads the portfolio.
    holdings.set_defaults(no_portfolio=False)

    suggestions = commands.add_parser(
        "suggestions", help="List suggestions, or record that you accepted or rejected one"
    )
    suggestions.add_argument(
        "action", nargs="?", default="list", choices=["list", "accept", "reject"]
    )
    suggestions.add_argument("id", nargs="?", help="Suggestion id, for accept and reject")
    suggestions.add_argument("--note", help="Why, recorded with your answer")
    suggestions.add_argument(
        "--all", action="store_true", help="List accepted and rejected suggestions too"
    )
    for sub in (run, review, export, models, advise, holdings, suggestions):
        sub.add_argument(
            "--report",
            type=Path,
            help="Write the JSON run report here (default: $T2_RUNS_DIR or var/runs)",
        )
    return parser


def _version() -> str:
    """The deployed release, which ``t2-deploy`` names, or else what the installed package says."""
    if released := os.getenv("T2_VERSION"):
        return released
    try:
        return version("t2-3po")
    except PackageNotFoundError:
        return "unknown"


async def _locked(
    command: str, args: argparse.Namespace, settings: Settings, report: RunReport
) -> Exit:
    try:
        with run_lock(DROID):
            if command == "review":
                return await _review(args, settings, report)
            if command == "holdings":
                return await _holdings(args, settings, report)
            if command == "advise":
                return await _advise(args, settings, report)
            return await _evaluate(args, settings, report)
    except SetupError as exc:
        return report.finish(exc.code, str(exc), errors=[str(exc)])
    except Skipped as exc:
        print(f"Skipped: {exc.reason}", file=sys.stderr)
        return report.finish(Exit.SKIPPED, exc.reason, {"skipped": "lock_busy"})


def main(argv: list[str] | None = None) -> int:
    """Run the CLI, write the run report, and return the exit code."""
    os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
    args = _parser().parse_args(argv)
    settings = Settings()
    logging.basicConfig(level=settings.log_level, format="%(levelname)s %(name)s %(message)s")
    # HTTP clients log every request at INFO, and yfinance logs noisily on failed lookups.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpx2").setLevel(logging.WARNING)
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)

    report = RunReport(
        droid=DROID,
        version=_version(),
        command=args.command,
        argv=list(sys.argv[1:] if argv is None else argv),
    )
    if args.command == "export":
        code = _export(args, settings, report)
    elif args.command == "models":
        code = _models(settings, report)
    elif args.command == "suggestions":
        code = _suggestions(args, settings, report)
    else:
        code = asyncio.run(_locked(args.command, args, settings, report))
    try:
        path = report.write(args.report)
    except OSError as exc:
        logger.error("run_report_failed error=%s", exc)
    else:
        logger.info("run_report_written path=%s status=%s", path, report.to_dict()["status"])
    return int(code)


if __name__ == "__main__":
    sys.exit(main())
