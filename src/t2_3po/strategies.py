"""What the models are told about t2-d2's strategies, and which ones they may suggest.

Both come from the ``modes`` in the strategy file, so a strategy added there needs no change here.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from pydantic import create_model

from .models import ConfigUpdate, OrchestratorDecision, VehicleProfile

Modes = Mapping[str, Mapping[str, Any]]

# Where an agent's instructions have the text from ``describe``.
PLACEHOLDER = "{strategies}"

NOT_UNDER_REVIEW = "t2-d2's strategies aren't under review this time."


def describe(modes: Modes) -> str:
    """Say in words what each strategy does and how to choose between them."""
    lines = ["t2-d2 buys each stock by the fixed rules of its strategy:"]
    for name, settings in modes.items():
        text = " ".join(str(settings.get("description") or "No description.").split())
        limit = settings.get("max_portfolio_weight_pct")
        if isinstance(limit, int | float):
            text += f" Buying stops at {limit:g}% of the portfolio."
        lines.append(f"- {name}: {text}")
    # t2-d2 needs a rising average unless the strategy says otherwise.
    slump = [n for n, s in modes.items() if s.get("require_rising_trend_sma", True) is False]
    if slump and len(slump) < len(modes):
        lines.append(
            f"Only these can buy while the long-term average price is falling: {', '.join(slump)}. "
            "They can buy week after week as a slump goes on, so they don't suit a business whose "
            "long-term case is weakening. The others buy only while that average is rising: moving "
            "a stock in a slump from one of these to one of the others stops it being bought, and "
            "is not a way to buy it gently."
        )
    lines.append(
        "Where a description says which companies a strategy is for, check the supplied figures, "
        "such as profit, cash and cash burn, against it. Don't suggest a strategy whose conditions "
        "the company fails, or that the figures can't settle."
    )
    return "\n".join(lines)


def instructions(prompt: str, modes: Modes | None) -> str:
    """Fill in an agent's instructions. ``None`` when t2-d2 isn't under review."""
    # Not str.format: the descriptions and the prompts may contain braces.
    return prompt.replace(PLACEHOLDER, NOT_UNDER_REVIEW if modes is None else describe(modes))


def _names(modes: Modes) -> Any:
    """A type that accepts only these names, so the models' output schema lists them."""
    return Literal.__getitem__(tuple(modes))


def vehicle_output(modes: Modes) -> type[VehicleProfile]:
    """``VehicleProfile``, limited to suggesting one of these strategies."""
    field = VehicleProfile.model_fields["suggested_strategy"]
    return create_model(
        "VehicleProfile",
        __base__=VehicleProfile,
        __doc__=VehicleProfile.__doc__,
        suggested_strategy=(_names(modes) | None, field),
    )


def decision_output(modes: Modes) -> type[OrchestratorDecision]:
    """``OrchestratorDecision``, limited to suggesting one of these strategies."""
    update = create_model(
        "ConfigUpdate",
        __base__=ConfigUpdate,
        __doc__=ConfigUpdate.__doc__,
        strategy=(_names(modes), ...),
    )
    updates: Any = list[update]  # type: ignore[valid-type]
    return create_model(
        "OrchestratorDecision",
        __base__=OrchestratorDecision,
        __doc__=OrchestratorDecision.__doc__,
        suggested_config_updates=(updates, ...),
    )
