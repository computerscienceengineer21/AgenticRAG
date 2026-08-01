"""Deterministic operations over quantities.

The language model decides *which* values to combine and *how*; this module does the
combining. Splitting it that way keeps the part models are good at (reading a document
and identifying the relevant figures) separate from the part they are unreliable at
(arithmetic), and makes the second part testable.

Every operation normalises units before computing and refuses combinations that would
change meaning, so a wrong answer surfaces as an error rather than as a plausible
number.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, DivisionByZero, InvalidOperation
from typing import List, Optional, Sequence

from packages.numeric.quantity import (
    IncompatibleUnits,
    Quantity,
    format_quantity,
)

# Operations the synthesis step may request. Kept small and closed: an open-ended
# expression language would reintroduce the freedom this design exists to remove.
OPERATIONS = (
    "add",
    "subtract",
    "total",
    "average",
    "min",
    "max",
    "count",
    "difference",
    "multiply",
    "divide",
    "ratio",
    "percent_of",
    "percent_change",
)


class EvaluationError(ValueError):
    """Raised when a requested computation cannot be performed as stated."""


@dataclass
class Evaluation:
    """The outcome of one computation, with the working that produced it."""

    result: Optional[Quantity]
    operation: str
    working: str = ""
    error: Optional[str] = None
    inputs: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.error is None and self.result is not None

    def rendered(self) -> str:
        return format_quantity(self.result) if self.result is not None else ""


def _common_scale(quantities: Sequence[Quantity]) -> Quantity:
    """Pick the unit to express a result in: the one the inputs already share.

    Where inputs disagree (2 billion and 5 crore) the result is expressed unscaled, so
    the number is unambiguous even though it is longer.
    """
    units = {q.unit for q in quantities}
    currencies = {q.currency for q in quantities if q.currency}
    unit = units.pop() if len(units) == 1 else ""
    return Quantity(
        value=Decimal(0),
        unit=unit,
        currency=(currencies.pop() if len(currencies) == 1 else None),
        is_percent=all(q.is_percent for q in quantities) if quantities else False,
    )


def _as_result(base: Decimal, shape: Quantity) -> Quantity:
    """Express a base-scale number back in the shape the inputs shared."""
    scale = shape.scale
    value = base / scale if scale != 1 else base
    return Quantity(
        value=value, unit=shape.unit, currency=shape.currency, is_percent=shape.is_percent
    )


def evaluate(operation: str, quantities: Sequence[Quantity]) -> Evaluation:
    """Perform ``operation`` over ``quantities``.

    Args:
        operation: One of :data:`OPERATIONS`.
        quantities: Parsed operands, in the order the caller stated them.

    Returns:
        An :class:`Evaluation`. Failures are returned rather than raised so a caller
        can degrade to reporting what could not be computed.
    """
    op = (operation or "").strip().lower()
    inputs = [q.describe() for q in quantities]

    if op not in OPERATIONS:
        return Evaluation(None, op, error=f"unsupported operation '{operation}'", inputs=inputs)
    if not quantities:
        return Evaluation(None, op, error="no operands supplied", inputs=inputs)

    try:
        return _dispatch(op, list(quantities), inputs)
    except IncompatibleUnits as exc:
        return Evaluation(None, op, error=str(exc), inputs=inputs)
    except (DivisionByZero, ZeroDivisionError):
        return Evaluation(None, op, error="division by zero", inputs=inputs)
    except (InvalidOperation, ArithmeticError) as exc:  # pragma: no cover - defensive
        return Evaluation(None, op, error=f"arithmetic error: {exc}", inputs=inputs)


def _dispatch(op: str, qs: List[Quantity], inputs: List[str]) -> Evaluation:
    if op == "count":
        result = Quantity(value=Decimal(len(qs)))
        return Evaluation(result, op, working=f"count of {len(qs)} value(s)", inputs=inputs)

    # Every remaining operation combines values, so unit compatibility is required.
    first = qs[0]
    for other in qs[1:]:
        first.require_compatible(other)
    bases = [q.base_value() for q in qs]
    shape = _common_scale(qs)

    if op in ("add", "total"):
        total = sum(bases, Decimal(0))
        return Evaluation(
            _as_result(total, shape), op,
            working=" + ".join(inputs) + f" = {format_quantity(_as_result(total, shape))}",
            inputs=inputs,
        )

    if op in ("subtract", "difference"):
        if len(qs) < 2:
            return Evaluation(None, op, error="needs at least two operands", inputs=inputs)
        value = bases[0]
        for b in bases[1:]:
            value -= b
        if op == "difference":
            value = abs(value)
        return Evaluation(
            _as_result(value, shape), op,
            working=" - ".join(inputs) + f" = {format_quantity(_as_result(value, shape))}",
            inputs=inputs,
        )

    if op == "average":
        total = sum(bases, Decimal(0))
        value = total / Decimal(len(bases))
        return Evaluation(
            _as_result(value, shape), op,
            working=f"mean of {len(bases)} value(s) = {format_quantity(_as_result(value, shape))}",
            inputs=inputs,
        )

    if op in ("min", "max"):
        chosen = min(bases) if op == "min" else max(bases)
        return Evaluation(
            _as_result(chosen, shape), op,
            working=f"{op} of {len(bases)} value(s) = {format_quantity(_as_result(chosen, shape))}",
            inputs=inputs,
        )

    if op == "multiply":
        product = Decimal(1)
        for b in bases:
            product *= b
        return Evaluation(
            _as_result(product, shape), op,
            working=" × ".join(inputs), inputs=inputs,
        )

    if op in ("divide", "ratio"):
        if len(qs) != 2:
            return Evaluation(None, op, error="needs exactly two operands", inputs=inputs)
        if bases[1] == 0:
            return Evaluation(None, op, error="division by zero", inputs=inputs)
        # A ratio of two like quantities is dimensionless.
        value = bases[0] / bases[1]
        return Evaluation(
            Quantity(value=value), op,
            working=f"{inputs[0]} ÷ {inputs[1]} = {value}", inputs=inputs,
        )

    if op == "percent_of":
        if len(qs) != 2:
            return Evaluation(None, op, error="needs exactly two operands", inputs=inputs)
        if bases[1] == 0:
            return Evaluation(None, op, error="division by zero", inputs=inputs)
        value = bases[0] / bases[1] * Decimal(100)
        return Evaluation(
            Quantity(value=value, is_percent=True), op,
            working=f"{inputs[0]} as a share of {inputs[1]}", inputs=inputs,
        )

    if op == "percent_change":
        if len(qs) != 2:
            return Evaluation(None, op, error="needs exactly two operands", inputs=inputs)
        if bases[0] == 0:
            return Evaluation(None, op, error="cannot compute change from zero", inputs=inputs)
        value = (bases[1] - bases[0]) / bases[0] * Decimal(100)
        return Evaluation(
            Quantity(value=value, is_percent=True), op,
            working=f"change from {inputs[0]} to {inputs[1]}", inputs=inputs,
        )

    return Evaluation(None, op, error=f"unsupported operation '{op}'", inputs=inputs)
